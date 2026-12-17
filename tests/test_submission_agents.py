"""Per-user submission agents, fairshare routing, and scheduler handoff."""

from __future__ import annotations

import random
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nro.orchestration import scheduler_bus, scheduler_handoff, submission_agent
from nro.orchestration import submission_agents as agents


@pytest.fixture(autouse=True)
def _no_installed_broker():
    agents.install_broker(None)
    yield
    agents.install_broker(None)


def _broker(scores=None, **options) -> agents.SubmissionBroker:
    scores = scores or {}
    return agents.SubmissionBroker(
        score=lambda user: scores.get(user), rng=random.Random(0), owner="owner", **options
    )


def _serve(broker, user, results, *, token="t", stop=None):
    """Answer tasks for one agent the way the agent process does."""

    def loop():
        while not stop.is_set():
            for task in broker.poll(user=user, token=token, job_id="1")["tasks"]:
                broker.report(user=user, token=token, task_id=task["id"], result=results(task))
            stop.wait(0.01)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def test_tasks_run_on_a_live_agent_and_return_its_result() -> None:
    broker = _broker()
    stop = threading.Event()
    broker.poll(user="alice", token="t", job_id="1")
    _serve(broker, "alice", lambda task: {"job_id": "77"}, stop=stop)
    try:
        user, result = broker.run({"kind": "sbatch", "script": "/x.sbatch"})
    finally:
        stop.set()
    assert (user, result) == ("alice", {"job_id": "77"})


def test_unclaimed_task_moves_to_another_agent() -> None:
    broker = _broker(scores={"silent": 1.0, "bob": 1e-9})
    broker.poll(user="silent", token="t", job_id="1")
    broker.poll(user="bob", token="t", job_id="2")
    stop = threading.Event()
    _serve(broker, "bob", lambda task: {"job_id": "5"}, stop=stop)
    try:
        user, result = broker.run({"kind": "sbatch", "script": "/x"}, claim_timeout=0.2)
    finally:
        stop.set()
    assert user == "bob"
    assert result == {"job_id": "5"}


def test_routing_prefers_higher_fairshare_but_spreads_work() -> None:
    broker = _broker(scores={"alice": 0.9, "bob": 0.1})
    broker.poll(user="alice", token="t", job_id="1")
    broker.poll(user="bob", token="t", job_id="2")
    picks = [broker.choose() for _ in range(1000)]
    assert broker.ranked() == ["alice", "bob"]
    assert 800 < picks.count("alice") < 980
    assert picks.count("bob") > 20


def test_unknown_fairshare_counts_equally_and_zero_keeps_a_floor() -> None:
    broker = _broker(scores={"zero": 0.0})
    assert broker.score("unknown") == 1.0
    assert broker.score("zero") == agents.MINIMUM_SCORE


def test_drain_removes_agent_until_it_polls_again() -> None:
    saved = []
    joined = []
    broker = _broker(persist_drained=saved.append)
    broker.on_join = joined.append
    broker.poll(user="alice", token="t", job_id="1")
    broker.drain("alice")
    assert broker.live_users() == []
    assert broker.is_drained("alice")
    assert saved[-1] == ["alice"]

    broker.poll(user="alice", token="t2", job_id="3")
    assert broker.live_users() == ["alice"]
    assert saved[-1] == []
    assert joined == ["alice", "alice"]


def test_rejoin_clears_drain_without_an_agent() -> None:
    broker = _broker(drained=["alice"])
    broker.rejoin("alice")
    assert not broker.is_drained("alice")


def test_retiring_drains_every_worker() -> None:
    broker = _broker()
    broker.retiring = True
    assert broker.is_drained("anyone")
    assert broker.is_drained(None)


def _fake_sbatch(monkeypatch, calls, job_id="42"):
    def run(command, **_options):
        calls.append(command)
        return SimpleNamespace(stdout=f"{job_id};cluster\n", returncode=0)

    monkeypatch.setattr(agents.subprocess, "run", run)


def test_submit_runs_sbatch_directly_outside_a_scheduler(monkeypatch) -> None:
    calls = []
    _fake_sbatch(monkeypatch, calls)
    assert agents.submit("/w.sbatch", dependency="9") == "42"
    assert calls == [["sbatch", "--parsable", "--dependency=afterany:9", "/w.sbatch"]]


def test_submit_falls_back_to_the_scheduler_user_without_agents(monkeypatch) -> None:
    calls = []
    _fake_sbatch(monkeypatch, calls)
    agents.install_broker(_broker())
    assert agents.submit("/w.sbatch") == "42"
    assert calls == [["sbatch", "--parsable", "/w.sbatch"]]


def test_departed_scheduler_user_never_submits_workers(monkeypatch) -> None:
    monkeypatch.setattr(agents.subprocess, "run", lambda *a, **k: pytest.fail("no sbatch"))
    agents.install_broker(_broker(drained=["owner"]))
    with pytest.raises(agents.AwaitingAgent):
        agents.submit("/w.sbatch")


def test_retiring_scheduler_refuses_submissions(monkeypatch) -> None:
    broker = _broker()
    broker.retiring = True
    agents.install_broker(broker)
    with pytest.raises(agents.SubmissionRejected, match="retiring"):
        agents.submit("/w.sbatch")


def test_dependency_goes_to_its_owner_or_is_dropped(monkeypatch) -> None:
    broker = _broker(scores={"alice": 1.0, "bob": 1.0})
    agents.install_broker(broker)
    broker.poll(user="bob", token="t", job_id="2")
    seen = []
    stop = threading.Event()
    _serve(broker, "bob", lambda task: seen.append(task) or {"job_id": "8"}, stop=stop)
    try:
        assert agents.submit("/w.sbatch", dependency="3", dependency_owner="bob") == "8"
        assert agents.submit("/w.sbatch", dependency="4", dependency_owner="carol") == "8"
    finally:
        stop.set()
    assert seen[0]["dependency"] == "3"
    assert "dependency" not in seen[1]


def test_agent_reports_slurm_rejection(monkeypatch) -> None:
    broker = _broker()
    agents.install_broker(broker)
    broker.poll(user="bob", token="t", job_id="2")
    stop = threading.Event()
    _serve(broker, "bob", lambda task: {"error": "invalid partition"}, stop=stop)
    try:
        with pytest.raises(agents.SubmissionRejected, match="invalid partition"):
            agents.submit("/w.sbatch")
    finally:
        stop.set()


def test_cancel_routes_jobs_to_their_owners(monkeypatch) -> None:
    broker = _broker()
    agents.install_broker(broker)
    monkeypatch.setattr(agents.getpass, "getuser", lambda: "owner")
    monkeypatch.setattr(agents, "job_owners", lambda ids: {"1": "owner", "2": "bob", "3": "gone"})
    monkeypatch.setattr(agents, "run_scancel", lambda ids: {job: None for job in ids})
    broker.poll(user="bob", token="t", job_id="9")
    stop = threading.Event()
    _serve(
        broker, "bob", lambda task: {"errors": {job: None for job in task["job_ids"]}}, stop=stop
    )
    try:
        outcome = agents.cancel(["1", "2", "3"])
    finally:
        stop.set()
    assert outcome["1"] is None and outcome["2"] is None
    assert "gone" in outcome["3"]


def test_agent_only_submits_sbatch_scripts_inside_the_control_store(tmp_path, monkeypatch) -> None:
    calls = []
    _fake_sbatch(monkeypatch, calls)
    control = tmp_path / ".nro"
    script = control / "workers" / "worker.sbatch"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n")

    assert submission_agent.execute_task(
        control, {"kind": "sbatch", "script": str(script), "dependency": "5"}
    ) == {"job_id": "42"}
    outside = submission_agent.execute_task(
        control, {"kind": "sbatch", "script": str(tmp_path / "evil.sbatch")}
    )
    assert "outside the control store" in outside["error"]
    assert (
        "Invalid Slurm job ID"
        in submission_agent.execute_task(control, {"kind": "scancel", "job_ids": ["1; rm -rf /"]})[
            "error"
        ]
    )
    assert len(calls) == 1


def test_ensure_agent_starts_one_agent_per_user(tmp_path, monkeypatch) -> None:
    control = tmp_path / ".nro"
    scheduler_bus.prepare(control)
    calls = []
    _fake_sbatch(monkeypatch, calls, job_id="100")
    monkeypatch.delenv("NRO_SCHEDULER_LOCAL", raising=False)
    monkeypatch.setattr(submission_agent.slurm_jobs, "slurm_available", lambda: True)
    monkeypatch.setattr(submission_agent.slurm_jobs, "job_terminal", lambda job: False)
    source = SimpleNamespace(command=lambda command, site: list(command))
    values = {"partition": "sphinx", "account": "nlp", "scheduler_time": 24}

    first = submission_agent.ensure_agent(
        control, source=source, site=Path("site"), python=Path("python"), values=values
    )
    second = submission_agent.ensure_agent(
        control, source=source, site=Path("site"), python=Path("python"), values=values
    )

    assert first == second == "100"
    assert len(calls) == 1
    script = Path(calls[0][-1]).read_text()
    assert "#SBATCH --job-name=nro-agent" in script
    assert "#SBATCH --partition=sphinx" in script
    assert "nro.orchestration.submission_agent" in script


def test_ensure_agent_restarts_a_finished_agent(tmp_path, monkeypatch) -> None:
    control = tmp_path / ".nro"
    scheduler_bus.prepare(control)
    calls = []
    _fake_sbatch(monkeypatch, calls, job_id="101")
    monkeypatch.delenv("NRO_SCHEDULER_LOCAL", raising=False)
    monkeypatch.setattr(submission_agent.slurm_jobs, "slurm_available", lambda: True)
    monkeypatch.setattr(submission_agent.slurm_jobs, "job_terminal", lambda job: True)
    source = SimpleNamespace(command=lambda command, site: list(command))
    values = {"partition": "", "scheduler_time": 1}
    for _ in range(2):
        submission_agent.ensure_agent(
            control, source=source, site=Path("s"), python=Path("p"), values=values
        )
    assert len(calls) == 2


def test_local_scheduler_uses_no_agent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("NRO_SCHEDULER_LOCAL", "1")
    assert (
        submission_agent.ensure_agent(
            tmp_path, source=None, site=Path("s"), python=Path("p"), values={}
        )
        is None
    )


def test_launch_claim_transfers_to_the_replacement(tmp_path) -> None:
    control = tmp_path / ".nro"
    claim = scheduler_bus.claim_launch(control)
    assert claim is not None
    scheduler_bus.publish_active(
        control, token=claim.token, generation=1, job_id="1", host="h", port=5
    )
    phases = []
    scheduler_handoff._write_handoff(control, {"from": claim.token, "to": "new", "job_id": "2"})

    done = threading.Event()

    def replacement():
        scheduler_handoff.await_handoff(control, "new", progress=phases.append)
        done.set()

    thread = threading.Thread(target=replacement, daemon=True)
    thread.start()
    ready = scheduler_handoff._ready_path(control, "new")
    for _ in range(200):
        if ready.exists():
            break
        threading.Event().wait(0.01)
    assert ready.exists()
    assert not done.is_set()

    scheduler_handoff.transfer_launch(control, from_token=claim.token, to_token="new", job_id="2")
    thread.join(5)
    assert done.is_set()
    assert scheduler_bus.read_launch(control)["token"] == "new"
    assert scheduler_bus.read_launch(control)["job_id"] == "2"
    assert scheduler_bus.read_active(control) is None
    assert scheduler_handoff.read_handoff(control) is None
    assert phases == ["Waiting for the previous scheduler to hand off"]
    # The replacement now activates normally.
    scheduler_bus.activate(control, "new", 2, host="h", port=6)


def test_await_handoff_ignores_unrelated_controllers(tmp_path) -> None:
    control = tmp_path / ".nro"
    scheduler_bus.prepare(control)
    scheduler_handoff.await_handoff(control, "other", progress=pytest.fail)


class _Registry:
    def __init__(self):
        self.shutdowns = []

    def request_worker_shutdown(self, **options):
        self.shutdowns.append(options)
        return {"job_ids": ("11",)}

    def queued_worker_jobs(self):
        return ["12"]


def _handoff(broker, started):
    handoff = scheduler_handoff.Handoff(
        control=Path("/unused"),
        token="old",
        broker=broker,
        write_controller=lambda token: Path(f"/c-{token}.sbatch"),
        request_stop=lambda target: None,
    )
    handoff._start = lambda departing, now: (
        started.append((departing, now)) or (broker.ranked(exclude={departing}) or [None])[0]
    )
    return handoff


def test_stop_user_hands_the_scheduler_to_another_agent() -> None:
    broker = _broker(scores={"bob": 0.5})
    broker.poll(user="owner", token="t", job_id="1")
    broker.poll(user="bob", token="t", job_id="2")
    started = []
    registry = _Registry()
    handoff = _handoff(broker, started)
    result = scheduler_handoff.stop_user(
        registry,
        user="owner",
        now=False,
        handoff=handoff,
        scheduler_user="owner",
    )
    handoff_thread = handoff.starter
    handoff_thread.join(5)
    assert result["handoff_user"] == "bob"
    assert not result["retiring"]
    assert result["job_ids"] == []
    assert result["queued_job_ids"] == ["12"]
    assert started == [("owner", False)]
    assert registry.shutdowns == []
    assert broker.is_drained("owner")


def test_stop_user_now_stops_workers_and_retires_without_other_agents() -> None:
    broker = _broker()
    started = []
    registry = _Registry()
    handoff = _handoff(broker, started)
    result = scheduler_handoff.stop_user(
        registry, user="owner", now=True, handoff=handoff, scheduler_user="owner"
    )
    assert result["retiring"]
    assert result["job_ids"] == ["11"]
    assert registry.shutdowns == [{"user_name": "owner"}, {"all_users": True}]
    assert broker.retiring
    assert handoff.retire_deadline is not None


def test_stop_user_who_does_not_own_the_scheduler_only_leaves_the_pool() -> None:
    broker = _broker()
    started = []
    result = scheduler_handoff.stop_user(
        _Registry(),
        user="bob",
        now=False,
        handoff=_handoff(broker, started),
        scheduler_user="owner",
    )
    assert not result["retiring"] and result["handoff_user"] is None
    assert started == []
    assert broker.is_drained("bob") and not broker.retiring


def test_drained_users_workers_finish_but_claim_nothing(tmp_path) -> None:
    from nro.orchestration import scheduler_service
    from nro.orchestration.registry import Registry

    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    registry.initialize()
    registry.register_worker(
        "w1",
        resource_class="general",
        memory_gb=4,
        slurm_job_id=None,
        user_name="alice",
        hostname="h",
        pid=1,
    )
    broker = _broker()
    agents.install_broker(broker)
    assert not scheduler_service._worker_drained(registry, "w1")
    broker.drain("alice")
    assert scheduler_service._worker_drained(registry, "w1")
    message = {"action": "claim", "worker_id": "w1", "worker_protocol": 1, "resource_classes": []}
    assert scheduler_service._apply_worker_operation(registry, message) is None
    message = {"action": "shutdown_requested", "worker_id": "w1", "worker_protocol": 1}
    registry.heartbeat_worker("w1", state="running")
    assert scheduler_service._apply_worker_operation(registry, message) is False
    registry.heartbeat_worker("w1", state="idle")
    assert scheduler_service._apply_worker_operation(registry, message) is True


def test_drained_users_persist_across_schedulers(tmp_path) -> None:
    from nro.orchestration.registry import Registry

    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    registry.initialize()
    agents.save_drained_users(registry, ["bob", "alice"])
    assert agents.load_drained_users(registry) == ["alice", "bob"]


def test_stop_parser_accepts_user_and_now() -> None:
    from nro.bin.stop import build_parser

    args = build_parser().parse_args(["--user", "--now"])
    assert args.user and args.now


def test_sshare_output_is_parsed_per_user(monkeypatch) -> None:
    output = "  default|alice|0.9\n  nlp|alice|0.02\n  nlp|bob|0.5\n  nlp||0.3\n"
    calls = []
    monkeypatch.setattr(
        agents.subprocess,
        "run",
        lambda command, **k: calls.append(command) or SimpleNamespace(returncode=0, stdout=output),
    )
    assert agents.fairshare_score("alice", "nlp") == 0.02
    assert agents.fairshare_score("alice") == 0.9
    assert agents.fairshare_score("carol", "nlp") is None
    assert "--Users" in calls[0]

    def missing(*_a, **_k):
        raise subprocess.TimeoutExpired("sshare", 15)

    monkeypatch.setattr(agents.subprocess, "run", missing)
    assert agents.fairshare_score("alice") is None


def test_failed_handoff_retires_the_scheduler() -> None:
    broker = _broker()
    broker.poll(user="bob", token="t", job_id="2")
    handoff = scheduler_handoff.Handoff(
        control=Path("/unused"),
        token="old",
        broker=broker,
        write_controller=lambda token: Path(f"/c-{token}.sbatch"),
        request_stop=lambda target: None,
    )
    handoff._start = lambda departing, now: None
    handoff.start_or_retire(departing="owner", now=False)
    assert broker.retiring


def test_abandoned_handoff_releases_the_waiting_replacement(tmp_path) -> None:
    control = tmp_path / ".nro"
    claim = scheduler_bus.claim_launch(control)
    scheduler_handoff._write_handoff(control, {"from": claim.token, "to": "new", "job_id": "2"})
    scheduler_handoff.abandon_handoff(control, "someone-else")
    assert scheduler_handoff.read_handoff(control) is not None
    scheduler_handoff.abandon_handoff(control, claim.token)
    assert scheduler_handoff.read_handoff(control) is None

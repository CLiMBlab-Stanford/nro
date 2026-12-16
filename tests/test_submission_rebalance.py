"""Moving long-pending workers to users whose jobs would start sooner."""

from __future__ import annotations

import random
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nro.orchestration import submission_agents as agents
from nro.orchestration import submission_rebalance as rebalance

WEIGHT = 10_000
HOUR = 3600.0


def _job(**fields) -> rebalance.PendingJob:
    values = dict(
        submission_id=1,
        job_id="100",
        user="alice",
        script="/c/workers/w.sbatch",
        reason="Priority",
        pending_seconds=HOUR,
        priority=2_000,
        age=500,
        fairshare=1_000,
    )
    values.update(fields)
    return rebalance.PendingJob(**values)


def _plan(jobs, factors, *, moved_at=None, now=10 * HOUR, **options):
    return rebalance.plan_moves(
        jobs, factors, weight=WEIGHT, moved_at=moved_at or {}, now=now, **options
    )


def test_job_moves_to_a_user_with_much_higher_fairshare() -> None:
    (move,) = _plan([_job()], {"alice": 0.1, "bob": 0.8})
    assert move.target == "bob"
    assert move.expected_priority == 2_000 - 500 - 1_000 + 8_000


def test_long_wait_keeps_a_job_with_its_owner() -> None:
    # Accrued age outweighs bob's fairshare advantage.
    waited = _job(priority=9_500, age=8_500, fairshare=1_000)
    assert _plan([waited], {"alice": 0.1, "bob": 0.8}) == []


def test_small_gains_do_not_move_jobs() -> None:
    assert _plan([_job()], {"alice": 0.1, "bob": 0.12}) == []


def test_a_moved_job_does_not_move_back() -> None:
    (move,) = _plan([_job()], {"alice": 0.1, "bob": 0.8})
    resubmitted = _job(
        job_id="200",
        user="bob",
        priority=move.expected_priority,
        age=0,
        fairshare=8_000,
    )
    # Even after the cooldown, alice's lower fairshare cannot win it back,
    # and fairshare drifting a little does not either.
    for factors in ({"alice": 0.1, "bob": 0.8}, {"alice": 0.2, "bob": 0.7}):
        assert _plan([resubmitted], factors, moved_at={1: 0.0}) == []


def test_recently_moved_submissions_wait_for_the_cooldown() -> None:
    job = _job()
    factors = {"alice": 0.1, "bob": 0.8}
    assert _plan([job], factors, moved_at={1: 10 * HOUR - 60}) == []
    assert len(_plan([job], factors, moved_at={1: 0.0})) == 1


def test_young_and_dependent_jobs_are_left_alone() -> None:
    factors = {"alice": 0.1, "bob": 0.8}
    assert _plan([_job(pending_seconds=60)], factors) == []
    assert _plan([_job(reason="Dependency")], factors) == []
    assert _plan([_job(reason="QOSMaxJobsPerUserLimit")], factors) == []


def test_a_pass_moves_the_largest_gains_first_up_to_its_limit() -> None:
    jobs = [_job(submission_id=index, job_id=str(index), age=index * 100) for index in range(5)]
    moves = _plan(jobs, {"alice": 0.0, "bob": 1.0}, max_moves=2)
    assert [move.job.job_id for move in moves] == ["0", "1"]


def test_no_weight_or_no_other_agent_disables_moves() -> None:
    assert rebalance.plan_moves([_job()], {"bob": 1.0}, weight=0, moved_at={}, now=0) == []
    assert _plan([_job()], {"alice": 0.1}) == []


def test_pending_jobs_parses_squeue_and_sprio(monkeypatch) -> None:
    outputs = {
        "squeue": "100|alice|Priority|2026-12-16T10:00:00|/c/workers/w.sbatch\n",
        "sprio": "100|1500|400|900\n100|2000|500|1000\n",
    }
    monkeypatch.setattr(rebalance, "_run", lambda command: outputs[command[0]])
    now = rebalance.datetime.fromisoformat("2026-12-16T11:00:00").timestamp()
    (job,) = rebalance.pending_jobs([(7, "100"), (8, "101")], now=now)
    assert job == _job(submission_id=7, pending_seconds=HOUR)


def test_pending_jobs_is_empty_when_slurm_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(rebalance, "_run", lambda command: None)
    assert rebalance.pending_jobs([(7, "100")], now=0) == []


class _Registry:
    def __init__(self):
        self.updates = []

    def update_submission(self, submission_id, **values):
        self.updates.append((submission_id, values))


def _broker_with_agents(results, users=("alice", "bob")):
    broker = agents.SubmissionBroker(score=lambda user: None, rng=random.Random(0), owner="sched")
    stop = threading.Event()
    seen = []

    def serve(user):
        while not stop.is_set():
            for task in broker.poll(user=user, token="t", job_id="1")["tasks"]:
                seen.append((user, task))
                broker.report(user=user, token="t", task_id=task["id"], result=results(user, task))
            stop.wait(0.01)

    for user in users:
        broker.poll(user=user, token="t", job_id="1")
        threading.Thread(target=serve, args=(user,), daemon=True).start()
    return broker, stop, seen


@pytest.fixture
def control(tmp_path, monkeypatch):
    control = tmp_path / "c"
    script = control / "workers" / "w.sbatch"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n")
    monkeypatch.setattr(
        "nro.orchestration.scheduler_implementation.validate_worker_script", lambda *a: None
    )
    return control


def test_move_cancels_only_a_pending_job_then_resubmits_under_the_target(
    control, monkeypatch
) -> None:
    def results(user, task):
        if task["kind"] == "scancel":
            assert task["pending_only"] is True
            return {"errors": {job: None for job in task["job_ids"]}}
        return {"job_id": "555"}

    broker, stop, seen = _broker_with_agents(results)
    monkeypatch.setattr(rebalance, "_still_queued", lambda job_id: False)
    registry = _Registry()
    job = _job(script=str(control / "workers" / "w.sbatch"))
    try:
        new = rebalance.apply_move(
            registry, broker, rebalance.Move(job, "bob", 9_000), control=control
        )
    finally:
        stop.set()
    assert new == "555"
    assert [(user, task["kind"]) for user, task in seen] == [
        ("alice", "scancel"),
        ("bob", "sbatch"),
    ]
    assert registry.updates == [(1, {"state": "submitted", "slurm_job_id": "555"})]


def test_job_that_started_before_cancellation_is_not_moved(control, monkeypatch) -> None:
    broker, stop, seen = _broker_with_agents(
        lambda user, task: {"errors": {job: None for job in task.get("job_ids", ())}}
    )
    monkeypatch.setattr(rebalance, "_still_queued", lambda job_id: True)
    monkeypatch.setattr(rebalance.time, "sleep", lambda seconds: None)
    registry = _Registry()
    job = _job(script=str(control / "workers" / "w.sbatch"))
    try:
        assert (
            rebalance.apply_move(
                registry, broker, rebalance.Move(job, "bob", 9_000), control=control
            )
            is None
        )
    finally:
        stop.set()
    assert [task["kind"] for _user, task in seen] == ["scancel"]
    assert registry.updates == []


def test_scripts_outside_the_control_store_are_never_moved(control) -> None:
    broker = agents.SubmissionBroker(score=lambda user: None, owner="sched")
    job = _job(script="/tmp/elsewhere.sbatch")
    assert (
        rebalance.apply_move(_Registry(), broker, rebalance.Move(job, "bob", 1), control=control)
        is None
    )


def test_scheduler_user_cancels_its_own_jobs_directly(control, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(rebalance.getpass, "getuser", lambda: "alice")
    monkeypatch.setattr(
        rebalance,
        "run_scancel",
        lambda ids, pending_only: calls.append((ids, pending_only)) or {ids[0]: None},
    )
    monkeypatch.setattr(rebalance, "_still_queued", lambda job_id: False)
    broker, stop, _seen = _broker_with_agents(lambda user, task: {"job_id": "9"}, users=("bob",))
    try:
        new = rebalance.apply_move(
            _Registry(),
            broker,
            rebalance.Move(_job(script=str(control / "workers" / "w.sbatch")), "bob", 1),
            control=control,
        )
    finally:
        stop.set()
    assert new == "9"
    assert calls == [(["100"], True)]


def test_rebalancer_skips_without_agents_or_weight(monkeypatch) -> None:
    broker = agents.SubmissionBroker(score=lambda user: 0.5, owner="sched")
    registry = SimpleNamespace(queued_worker_submissions=lambda: pytest.fail("not queried"))
    runner = rebalance.Rebalancer(registry, broker, control=Path("/c"))
    assert runner.run_pass() == 0
    broker.poll(user="bob", token="t", job_id="1")
    monkeypatch.setattr(rebalance, "fairshare_weight", lambda: 0)
    assert runner.run_pass() == 0


def test_agent_honors_pending_only_cancellation(monkeypatch, tmp_path) -> None:
    from nro.orchestration import submission_agent

    calls = []
    monkeypatch.setattr(
        agents.subprocess,
        "run",
        lambda command, **k: calls.append(command) or SimpleNamespace(returncode=0, stdout=""),
    )
    submission_agent.execute_task(
        tmp_path, {"kind": "scancel", "job_ids": ["5"], "pending_only": True}
    )
    assert calls == [["scancel", "--state=PENDING", "5"]]

"""Test scheduler renewal before its time limit and backoff after failed launches."""

import time
from types import SimpleNamespace

import pytest

from nro.engine.io import atomic_write_json
from nro.orchestration import scheduler_bus, scheduler_handoff, slurm_jobs
from nro.orchestration.control_paths import ControlPaths
from nro.site.configuration import scheduler_partition


def _abandon_launch(control, job_id, *, activated=False):
    """Leave a launch record whose Slurm job has ended."""
    claim = scheduler_bus.claim_launch(control)
    assert claim is not None
    scheduler_bus.update_launch_job(claim, job_id)
    if activated:
        record = scheduler_bus.read_launch(control)
        record["activated_at"] = scheduler_bus.utcnow()
        atomic_write_json(claim.owner_path, record)


def test_launches_back_off_after_repeated_startup_failures(tmp_path, monkeypatch):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: True)

    _abandon_launch(control, "101")
    _abandon_launch(control, "102")
    _abandon_launch(control, "103")
    assert scheduler_bus.read_launch_failures(control)["retry_at"] is None
    # The third failure is counted when the next caller recovers the claim,
    # and that caller backs off instead of submitting.
    assert scheduler_bus.claim_launch(control) is None
    failures = scheduler_bus.read_launch_failures(control)
    assert failures["count"] == 3
    assert failures["job_id"] == "103"
    assert failures["retry_at"] > time.time()
    # Repeated polls count the same failed job once.
    assert scheduler_bus.claim_launch(control) is None
    assert scheduler_bus.read_launch_failures(control)["count"] == 3

    monkeypatch.setattr(scheduler_bus, "LAUNCH_BACKOFF_SECONDS", 0.0)
    assert scheduler_bus.claim_launch(control) is not None


def test_a_controller_that_served_resets_launch_failures(tmp_path, monkeypatch):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: True)
    _abandon_launch(control, "101")
    _abandon_launch(control, "102", activated=True)
    assert scheduler_bus.claim_launch(control) is not None
    assert scheduler_bus.read_launch_failures(control)["count"] == 0


def test_slurm_durations_parse():
    assert slurm_jobs.duration_seconds("1-02:03:04") == 93784
    assert slurm_jobs.duration_seconds("08:00:00") == 28800
    assert slurm_jobs.duration_seconds("5:07") == 307
    assert slurm_jobs.duration_seconds("UNLIMITED") is None


def test_scheduler_partition_falls_back_to_the_default_partition():
    assert scheduler_partition({"scheduler_partition": "john", "partition": "sphinx"}) == "john"
    assert scheduler_partition({"scheduler_partition": "", "partition": "sphinx"}) == "sphinx"


def _handoff(control, stops):
    paths = ControlPaths(control)
    paths.service.mkdir(parents=True, exist_ok=True)
    scripts = []

    def write_controller(token):
        script = paths.service / f"controller-{token}.sbatch"
        script.write_text("#!/bin/sh\n")
        scripts.append(script)
        return script

    handoff = scheduler_handoff.Handoff(
        control=control,
        token="old",
        broker=SimpleNamespace(owner="me", retiring=False),
        write_controller=write_controller,
        request_stop=stops.append,
    )
    return handoff, scripts


def _wait(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.fixture
def fast_polls(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr(scheduler_handoff.time, "sleep", lambda _seconds: real_sleep(0.01))


def test_renewal_hands_off_when_the_successor_starts(tmp_path, monkeypatch, fast_polls):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: False)
    stops = []
    handoff, scripts = _handoff(control, stops)

    assert handoff.renew(submit=lambda _script: "201", deadline=time.monotonic() + 60)
    record = scheduler_handoff.read_handoff(control)
    assert record == {"from": "old", "to": handoff.target["token"], "user": "me", "job_id": "201"}
    assert not handoff.renew(submit=lambda _script: "202", deadline=time.monotonic() + 60)
    assert len(scripts) == 1

    scheduler_handoff._ready_path(control, handoff.target["token"]).touch()
    _wait(lambda: stops)
    assert stops == [handoff.target]


def test_renewal_passes_the_claim_to_a_queued_successor_at_the_deadline(
    tmp_path, monkeypatch, fast_polls
):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: False)
    stops = []
    handoff, _scripts = _handoff(control, stops)

    assert handoff.renew(submit=lambda _script: "201", deadline=time.monotonic() + 0.2)
    _wait(lambda: stops)
    assert stops[0]["job_id"] == "201"


def test_failed_successor_is_counted_and_cleared(tmp_path, monkeypatch, fast_polls):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: True)
    stops = []
    handoff, _scripts = _handoff(control, stops)

    assert handoff.renew(submit=lambda _script: "201", deadline=time.monotonic() + 60)
    _wait(lambda: handoff.target is None)
    assert handoff.renewal_failures == 1
    assert scheduler_handoff.read_handoff(control) is None
    assert stops == []


def test_unused_successor_is_cancelled(tmp_path, monkeypatch, fast_polls):
    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: False)
    cancelled = []
    monkeypatch.setattr(
        scheduler_handoff,
        "run_scancel",
        lambda job_ids: cancelled.extend(job_ids) or {job_id: None for job_id in job_ids},
    )
    stops = []
    handoff, _scripts = _handoff(control, stops)

    assert handoff.renew(submit=lambda _script: "201", deadline=time.monotonic() + 60)
    handoff.cancel_renewal()
    assert cancelled == ["201"]
    assert handoff.target is None
    assert scheduler_handoff.read_handoff(control) is None


def test_failed_submission_leaves_no_handoff(tmp_path):
    control = tmp_path / "control"
    stops = []
    handoff, _scripts = _handoff(control, stops)

    def reject(_script):
        raise RuntimeError("Slurm rejected scheduler submission")

    assert not handoff.renew(submit=reject, deadline=time.monotonic() + 60)
    assert handoff.target is None
    assert scheduler_handoff.read_handoff(control) is None


def test_status_reports_launch_backoff_and_the_queued_launch(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_report

    control = tmp_path / "control"
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: True)
    for job_id in ("101", "102", "103"):
        _abandon_launch(control, job_id)
    assert scheduler_bus.claim_launch(control) is None
    monkeypatch.setattr(
        scheduler_report,
        "job_details",
        lambda job_ids: {job_id: {"state": "COMPLETED", "reason": "None"} for job_id in job_ids},
    )

    text = scheduler_report.render(scheduler_report.report(control))

    assert "Starting scheduler job 103: COMPLETED" in text
    assert "3 scheduler launches in a row ended before serving (last: job 103)" in text

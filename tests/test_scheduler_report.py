from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from nro.orchestration import scheduler_report, slurm_jobs
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.scheduler_bus import PROTOCOL


def _lease(control: Path, *, heartbeat: float) -> None:
    path = ControlPaths(control).service_active
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "token": "t",
                "generation": 1,
                "job_id": "100",
                "host": "node1",
                "pid": 42,
                "port": 5000,
                "heartbeat": heartbeat,
            }
        )
    )


def _snapshot(control: Path) -> None:
    path = ControlPaths(control).service_snapshot
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "generation": 1,
                "published_at": "2026-12-14T00:00:00+00:00",
                "service_active": True,
                "branches": {},
                "workers": [
                    {
                        "id": "w1",
                        "state": "running",
                        "slurm_job_id": "101",
                        "user_name": "alice",
                        "hostname": "node2",
                        "pid": 7,
                        "resource_class": "large",
                        "memory_gb": 32,
                        "attempts": 1,
                        "started_at": "2026-12-14T00:01:00+00:00",
                    },
                    {"id": "w0", "state": "exited", "slurm_job_id": "99"},
                ],
                "submissions": [
                    {"id": 1, "state": "submitted", "slurm_job_id": "102", "memory_gb": 64}
                ],
            }
        )
    )


def test_report_joins_lease_snapshot_and_slurm(monkeypatch, tmp_path: Path) -> None:
    now = time.time()
    _lease(tmp_path, heartbeat=now - 2)
    _snapshot(tmp_path)
    queried = []

    def details(job_ids):
        queried.append(sorted(job_ids))
        return {
            "100": {
                "job_id": "100",
                "user": "bob",
                "state": "RUNNING",
                "nodes": "node1",
                "cpus": "4",
                "memory": "8G",
                "elapsed": "1:00",
                "limit": "1-00:00:00",
                "reason": "None",
            },
            "102": {
                "job_id": "102",
                "user": "bob",
                "state": "PENDING",
                "nodes": "",
                "cpus": "2",
                "memory": "64G",
                "elapsed": "0:00",
                "limit": "1-00:00:00",
                "reason": "Priority",
            },
        }

    monkeypatch.setattr(scheduler_report, "job_details", details)

    value = scheduler_report.report(tmp_path, now=now)

    assert queried == [["100", "101", "102"]]
    assert value["scheduler"]["live"] and value["scheduler"]["slurm"]["user"] == "bob"
    assert [row["id"] for row in value["workers"]] == ["w1"]
    assert value["submissions"][0]["slurm"]["state"] == "PENDING"
    text = scheduler_report.render(value)
    assert "Scheduler: live, owned by bob (job 100, node1, pid 42" in text
    assert "Workers: 1 active (1 running an attempt)" in text
    assert "alice" in text and "node2" in text
    assert "Submissions: 1 not yet registered as workers (1 pending in Slurm)" in text
    assert "Priority" in text


def test_report_distinguishes_an_expired_lease_and_missing_slurm(
    monkeypatch, tmp_path: Path
) -> None:
    now = time.time()
    _lease(tmp_path, heartbeat=now - 300)
    monkeypatch.setattr(scheduler_report, "job_details", lambda _ids: None)

    value = scheduler_report.report(tmp_path, now=now)
    text = scheduler_report.render(value)

    assert not value["scheduler"]["live"] and not value["slurm_available"]
    assert "Scheduler: not running (lease expired; last heartbeat 300s ago)" in text
    assert "Pool snapshot: none published yet" in text
    assert "Slurm queue unavailable" in text


def test_report_without_a_lease(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(scheduler_report, "job_details", lambda _ids: {})
    text = scheduler_report.render(scheduler_report.report(tmp_path))
    assert text.startswith("Scheduler: not running (no controller lease)")


def test_job_details_parses_squeue(monkeypatch) -> None:
    monkeypatch.setattr(slurm_jobs.shutil, "which", lambda _name: "/usr/bin/squeue")
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="7|bob|PENDING||2|32G|0:00|1-00:00:00|Priority\nbad line\n",
            stderr="",
        )

    monkeypatch.setattr(slurm_jobs.subprocess, "run", run)

    assert slurm_jobs.job_details(["7", "x", "7"]) == {
        "7": {
            "job_id": "7",
            "user": "bob",
            "state": "PENDING",
            "nodes": "",
            "cpus": "2",
            "memory": "32G",
            "elapsed": "0:00",
            "limit": "1-00:00:00",
            "reason": "Priority",
        }
    }
    assert calls[0][calls[0].index("--jobs") + 1] == "7"
    assert slurm_jobs.job_details([]) == {}


def test_job_details_reports_unknown_on_failure(monkeypatch) -> None:
    monkeypatch.setattr(slurm_jobs.shutil, "which", lambda _name: "/usr/bin/squeue")
    monkeypatch.setattr(
        slurm_jobs.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 1, "", "unreachable"),
    )
    assert slurm_jobs.job_details(["7"]) is None


def test_status_scheduler_rejects_derivative_options() -> None:
    from nro.bin import status

    with pytest.raises(SystemExit, match="--scheduler cannot be combined"):
        status.main(["--scheduler", "--update"])


def test_report_shows_a_reload_in_progress(monkeypatch, tmp_path: Path) -> None:
    from nro.orchestration.scheduler_bus import publish_reloading

    now = time.time()
    _lease(tmp_path, heartbeat=now - 300)
    publish_reloading(tmp_path, token="t", phase="Migrating scheduler registry", grace=120)
    monkeypatch.setattr(scheduler_report, "job_details", lambda _ids: {})

    value = scheduler_report.report(tmp_path, now=now)

    assert value["scheduler"]["live"]
    assert "Reloading a new release: Migrating scheduler registry" in scheduler_report.render(value)

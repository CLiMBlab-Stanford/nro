"""Shared installation drains execution and publishes tagged main source."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from nro.orchestration import scheduler_operations, scheduler_service, slurm_jobs, worker_control
from nro.orchestration.branch_registry import SCHEMA_VERSION as SCIENTIFIC_SCHEMA_VERSION
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.registry import Registry
from nro.site import shared_installation


def test_installation_removes_retired_planner_state_but_keeps_logs(tmp_path):
    root = tmp_path / "control/shared/planner"
    launch = root / "launch"
    launch.mkdir(parents=True)
    (root / "active.json").write_text("{}")
    (launch / "owner.json").write_text("{}")
    script = root / "planner-token.sbatch"
    log = root / "planner-123.log"
    script.write_text("#!/bin/sh\n")
    log.write_text("historical log\n")

    shared_installation._remove_legacy_planner_state(tmp_path / "control")

    assert not (root / "active.json").exists()
    assert not launch.exists()
    assert not script.exists()
    assert log.read_text() == "historical log\n"


def _mock_service(monkeypatch, tmp_path, responses):
    implementation = tmp_path / "implementation.json"
    implementation.write_text("{}")
    operations = []
    values = iter(responses)
    monkeypatch.setattr(
        "nro.orchestration.scheduler_implementation.implementation_path",
        lambda control: implementation,
    )
    monkeypatch.setattr(
        "nro.orchestration.scheduler_client.maintenance",
        lambda *args, operation, **fields: operations.append((operation, fields)) or next(values),
    )
    monkeypatch.setattr(
        "nro.orchestration.scheduler_client.shutdown_service",
        lambda *args, **kwargs: {"shutdown": True},
    )
    monkeypatch.setattr("nro.orchestration.scheduler_bus.read_active", lambda control: None)
    return operations


def test_pool_drain_requires_confirmation_before_mutation(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    operations = _mock_service(
        monkeypatch,
        tmp_path,
        ({"workers": 1, "submissions": 0, "attempts": 0, "ingestion": 0},),
    )

    with pytest.raises(RuntimeError, match="not changed"):
        shared_installation.prepare_pool(
            registry, checkout=tmp_path / "main", confirm=lambda activity: None
        )

    assert [operation for operation, _ in operations] == ["installation_activity"]


@pytest.mark.parametrize("terminal", [False, True])
def test_initial_activation_checks_recorded_worker_allocations(tmp_path, monkeypatch, terminal):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    registry.register_worker("old-worker", resource_class="small", slurm_job_id="101")
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda job_id: terminal)

    if not terminal:
        with pytest.raises(RuntimeError, match="unmanaged worker pool"):
            shared_installation.prepare_pool(
                registry, checkout=tmp_path / "main", confirm=lambda activity: None
            )
        assert registry.worker_pool_activity()["workers"]
        return

    shared_installation.prepare_pool(
        registry, checkout=tmp_path / "main", confirm=lambda activity: None
    )
    assert not registry.worker_pool_activity()["workers"]


def test_in_place_migration_releases_only_its_repair_barrier(tmp_path):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()

    registry.finish_repair_stop()
    with registry.connection(write=True) as db:
        db.execute("INSERT INTO metadata VALUES ('maintenance_mode', 'repair')")
    registry.finish_repair_stop()

    with registry.connection() as db:
        assert db.execute("SELECT 1 FROM metadata WHERE key='maintenance_mode'").fetchone() is None


def test_pool_drain_preserves_demand_and_stops_workers(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    operations = _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 1, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )

    result = shared_installation.prepare_pool(
        registry, checkout=tmp_path / "main", confirm=lambda activity: "drain"
    )

    assert result["workers"] == 0
    assert [operation for operation, _ in operations] == [
        "installation_activity",
        "installation_prepare",
    ]


def test_offline_installation_cancels_orphaned_scheduler_requests(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_bus
    from nro.orchestration.scheduler_requests import register

    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    record = scheduler_bus.create_message({"operation": "project_rename"})
    assert register(registry, record) is None
    with registry.connection(write=True) as db:
        db.execute("UPDATE scheduler_requests SET state='running' WHERE id=?", (record["id"],))
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )

    shared_installation.prepare_pool(
        registry, checkout=tmp_path / "main", confirm=lambda _activity: "stop"
    )

    with registry.connection() as db:
        row = db.execute(
            "SELECT state,response_json FROM scheduler_requests WHERE id=?", (record["id"],)
        ).fetchone()
    assert row["state"] == "completed"
    assert "cancelled for shared installation maintenance" in row["response_json"]


def test_installation_repairs_scientific_schema_when_scheduler_is_current(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    branches = BranchStore(registry.paths.control)
    branches.initialize()
    scientific = branches.registry("main")
    scientific.record_work_item("example", {"module": "anat"}, expected_revision=None)
    with sqlite3.connect(scientific.database) as db:
        db.execute("DROP TABLE planning_cache")
        db.execute("DROP TABLE planning_files")
        db.execute("PRAGMA user_version=6")

    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )

    result = shared_installation.prepare_pool(
        registry, checkout=tmp_path / "main", confirm=lambda _activity: "stop"
    )

    assert result["scientific"] == [
        {
            "branch": "main",
            "stored_schema": 6,
            "schema": SCIENTIFIC_SCHEMA_VERSION,
            "backup": str(
                scientific.root / f"registry-before-schema-{SCIENTIFIC_SCHEMA_VERSION}.sqlite3"
            ),
            "work_items": None,
            "unavailable": [],
            "action": "migrated",
        }
    ]
    assert scientific.stored_schema_version() == SCIENTIFIC_SCHEMA_VERSION
    assert [item.key for item in scientific.work_items()] == ["example"]


def test_installation_rebuilds_obsolete_schema_before_scheduler_calls(
    tmp_path, monkeypatch, capsys
):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    operations = _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )
    monkeypatch.setattr(registry, "stored_schema_version", lambda: 17)
    monkeypatch.setattr(
        registry,
        "worker_pool_activity",
        lambda **_options: {"workers": [], "submissions": []},
    )
    repaired = []
    monkeypatch.setattr(
        "nro.orchestration.scheduler_repair.repair_for_installation",
        lambda selected, *, checkout: (
            repaired.append((selected, checkout)) or {"backup": tmp_path / "backup"}
        ),
    )

    result = shared_installation.prepare_pool(
        registry,
        checkout=tmp_path / "main",
        confirm=lambda _activity: "stop",
        update_schema=True,
    )

    assert result["done"]
    assert repaired == [(registry, (tmp_path / "main").resolve())]
    assert operations == []
    assert "Rebuilt scheduler schema 17" in capsys.readouterr().out


def test_schema_rebuild_stops_the_live_scheduler_before_direct_registry_access(
    tmp_path, monkeypatch
):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )
    scheduler_stopped = False
    active_records = [{"token": "old"}]
    monkeypatch.setattr(
        "nro.orchestration.scheduler_bus.read_active",
        lambda _control: active_records.pop() if active_records else None,
    )

    def stop_scheduler(*_args, **_kwargs):
        nonlocal scheduler_stopped
        scheduler_stopped = True
        return {"stopping": True}

    monkeypatch.setattr("nro.orchestration.scheduler_client.shutdown_service", stop_scheduler)

    def stored_schema_version():
        assert scheduler_stopped
        return 17

    monkeypatch.setattr(registry, "stored_schema_version", stored_schema_version)

    from nro.site import maintenance

    audit_shared_state = maintenance.audit_shared_state

    def audited(*args, **kwargs):
        assert scheduler_stopped
        return audit_shared_state(*args, **kwargs)

    monkeypatch.setattr(maintenance, "audit_shared_state", audited)

    def activity(**_options):
        assert scheduler_stopped
        return {"workers": [], "submissions": []}

    monkeypatch.setattr(registry, "worker_pool_activity", activity)
    monkeypatch.setattr(
        "nro.orchestration.scheduler_repair.repair_for_installation",
        lambda *_args, **_kwargs: {"backup": tmp_path / "backup"},
    )

    result = shared_installation.prepare_pool(
        registry,
        checkout=tmp_path / "main",
        confirm=lambda _activity: "stop",
        update_schema=True,
    )

    assert result["done"]
    assert scheduler_stopped


def test_pool_stop_interrupts_workers_without_waiting_for_attempts(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 1, "submissions": 0, "attempts": 1, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "stop",
                "done": True,
                "stopped_jobs": ["101"],
                "failures": [],
            },
        ),
    )

    result = shared_installation.prepare_pool(
        registry, checkout=tmp_path / "main", confirm=lambda activity: "stop"
    )

    assert result["action"] == "stop"
    assert result["stopped_jobs"] == ["101"]
    assert result["done"] is True


def test_installation_progress_is_polled_until_workers_stop(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    checkout = tmp_path / "main"
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 1, "submissions": 0, "attempts": 1, "ingestion": 0},
            {
                "workers": 1,
                "submissions": 0,
                "attempts": 1,
                "ingestion": 0,
                "action": "drain",
                "done": False,
                "stopped_jobs": [],
                "failures": [],
            },
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )

    result = shared_installation.prepare_pool(
        registry,
        checkout=checkout,
        confirm=lambda activity: "drain",
        poll_interval=0,
        report_interval=999,
    )

    assert result["done"] is True


def test_worker_cancellation_accepts_an_already_finished_allocation(monkeypatch):
    updates = []

    class RegistryStub:
        def update_submission(self, submission_id, *, state):
            updates.append((submission_id, state))

    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda job_id: True)
    monkeypatch.setattr(
        worker_control.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("an absent allocation cannot be cancelled again"),
    )
    stopped, failures = worker_control.cancel_worker_allocations(
        RegistryStub(),
        {
            "submissions": [(7, "101")],
            "job_ids": ("101",),
        },
    )

    assert stopped == 0
    assert failures == []
    assert updates == [(7, "cancelled")]


def test_installation_stop_waits_for_confirmed_allocation_exit(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    checkout = tmp_path / "main"
    checkout.mkdir()
    registry.register_worker("worker-1", resource_class="small", slurm_job_id="101")
    with registry.connection(write=True) as db:
        db.executemany(
            "INSERT INTO metadata(key,value) VALUES (?,?)",
            (
                ("maintenance_mode", "installation"),
                ("installation_checkout", str(checkout.resolve())),
                ("installation_action", "stop"),
            ),
        )

    topology = SimpleNamespace(registered_checkout=lambda _checkout: "main")
    monkeypatch.setattr(
        scheduler_operations,
        "BranchStore",
        lambda _control: SimpleNamespace(read=lambda: SimpleNamespace(topology=topology)),
    )
    terminal = False
    monkeypatch.setattr(slurm_jobs, "job_terminal", lambda _job_id: terminal)
    monkeypatch.setattr(
        worker_control.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    waiting = scheduler_service.installation_progress(registry, checkout=checkout)

    assert waiting["done"] is False
    assert waiting["workers"] == 1
    with registry.connection() as db:
        assert db.execute("SELECT state FROM workers WHERE id='worker-1'").fetchone()[0] == (
            "shutdown_requested"
        )

    terminal = True
    finished = scheduler_service.installation_progress(registry, checkout=checkout)

    assert finished["done"] is True
    assert finished["workers"] == 0
    with registry.connection() as db:
        assert db.execute("SELECT state FROM workers WHERE id='worker-1'").fetchone()[0] == (
            "terminated"
        )


@pytest.mark.parametrize("mode", ["shared", "personal"])
def test_publish_records_release_in_installation(tmp_path, monkeypatch, mode):
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="example"\nversion="1.2.3"\n')
    (root / ".gitignore").write_text(".nro-installation.json\nenvironment/\nsite.toml\n")
    import subprocess

    for args in (
        ("init", "-b", "main"),
        ("config", "user.name", "Test Maintainer"),
        ("config", "user.email", "maintainer@example.invalid"),
        ("add", "."),
        ("commit", "-m", "Release"),
        ("tag", "-a", "v1.2.3", "-m", "Release 1.2.3"),
        ("update-ref", "refs/remotes/origin/main", "HEAD"),
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    environment = root / "environment/bin"
    environment.mkdir(parents=True)
    (environment / "python").write_text("")
    site = root / "site.toml"
    site.write_text("")
    installation = {
        "mode": mode,
        "checkout": str(root),
        "environment": str(environment.parent),
        "site": str(site),
        "ready": True,
    }
    (root / ".nro-installation.json").write_text(json.dumps(installation))
    monkeypatch.setattr(
        "nro.site.configuration.installation_record", lambda checkout=None: installation.copy()
    )
    registry = Registry.for_project(
        "", bids_root=tmp_path / "BIDS", registry_path=tmp_path / ".nro"
    )
    registry.initialize()

    def activate(registry, checkout, **options):
        options["installation_path"].write_text(json.dumps(options["installation"]))
        return {"checkout": str(checkout)}

    monkeypatch.setattr(shared_installation, "activate", activate)

    result = shared_installation.publish(root, registry)

    saved = json.loads((root / ".nro-installation.json").read_text())
    assert saved["release"] == result["release"]
    assert saved["release"]["version"] == "1.2.3"


def test_publish_restores_both_bindings_when_cutover_fails(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="example"\nversion="1.2.3"\n')
    (root / ".gitignore").write_text(".nro-installation.json\ncandidate/\nsite.toml\n")
    import subprocess

    for args in (
        ("init", "-b", "main"),
        ("config", "user.name", "Test Maintainer"),
        ("config", "user.email", "maintainer@example.invalid"),
        ("add", "."),
        ("commit", "-m", "Release"),
        ("tag", "-a", "v1.2.3", "-m", "Release 1.2.3"),
        ("update-ref", "refs/remotes/origin/main", "HEAD"),
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    environment = root / "candidate/bin"
    environment.mkdir(parents=True)
    (environment / "python").write_text("")
    site = root / "site.toml"
    site.write_text("")
    candidate = {
        "mode": "shared",
        "checkout": str(root),
        "environment": str(environment.parent),
        "site": str(site),
        "ready": True,
    }
    record_path = root / ".nro-installation.json"
    record_path.write_text('{"old": true}\n')
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    from nro.orchestration.scheduler_implementation import implementation_path

    binding = implementation_path(registry.paths.control)
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text('{"old": true}\n')

    def activate(registry, checkout, **options):
        binding.write_text('{"new": true}\n')
        options["installation_path"].write_text('{"new": true}\n')
        raise RuntimeError("cutover failed")

    monkeypatch.setattr(shared_installation, "activate", activate)

    with pytest.raises(RuntimeError, match="cutover failed"):
        shared_installation.publish(root, registry, installation=candidate)

    assert record_path.read_text() == '{"old": true}\n'
    assert binding.read_text() == '{"old": true}\n'


def test_schema_migration_records_the_stopped_pool_before_activation(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "stop",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )
    events = []
    current = registry.stored_schema_version()
    monkeypatch.setattr(registry, "stored_schema_version", lambda: current - 1)
    monkeypatch.setattr(
        registry,
        "worker_pool_activity",
        lambda **_options: {
            "workers": [{"id": "worker-1"}],
            "submissions": [{"id": 7, "slurm_job_id": "123", "state": "running"}],
        },
    )
    monkeypatch.setattr(
        worker_control,
        "stop_worker_pool_for_repair",
        lambda _registry: events.append("stopped") or {"worker_rows": [{"id": "worker-1"}]},
    )
    monkeypatch.setattr(
        registry, "migrate_schema", lambda: events.append("migrated") or tmp_path / "backup"
    )
    monkeypatch.setattr(
        registry,
        "confirm_worker_shutdown",
        lambda ids: events.append(("confirmed", tuple(ids))) or {},
    )
    monkeypatch.setattr(
        registry,
        "update_submission",
        lambda submission_id, *, state: events.append(("submission", submission_id, state)),
    )
    monkeypatch.setattr(registry, "finish_repair_stop", lambda: None)

    shared_installation.prepare_pool(
        registry,
        checkout=tmp_path / "main",
        confirm=lambda _activity: "stop",
        update_schema=True,
    )

    assert events[:4] == [
        "stopped",
        "migrated",
        ("confirmed", ("worker-1",)),
        ("submission", 7, "cancelled"),
    ]


def test_schema_migration_cancels_orphaned_requests_only_after_migrating(tmp_path, monkeypatch):
    # Draining a live scheduler must not open the registry before migration: this
    # release cannot write the previous release's schema.
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    _mock_service(
        monkeypatch,
        tmp_path,
        (
            {"workers": 0, "submissions": 0, "attempts": 0, "ingestion": 0},
            {
                "workers": 0,
                "submissions": 0,
                "attempts": 0,
                "ingestion": 0,
                "action": "drain",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            },
        ),
    )
    active_records = [{"token": "old"}]
    monkeypatch.setattr(
        "nro.orchestration.scheduler_bus.read_active",
        lambda _control: active_records.pop() if active_records else None,
    )
    monkeypatch.setattr(
        "nro.orchestration.scheduler_client.shutdown_service",
        lambda *_args, **_kwargs: {"stopping": True},
    )
    events = []
    current = registry.stored_schema_version()
    monkeypatch.setattr(registry, "stored_schema_version", lambda: current - 1)
    monkeypatch.setattr(
        registry, "worker_pool_activity", lambda **_options: {"workers": [], "submissions": []}
    )
    monkeypatch.setattr(
        registry, "migrate_schema", lambda: events.append("migrated") or tmp_path / "backup"
    )
    monkeypatch.setattr(
        shared_installation,
        "_cancel_orphaned_scheduler_requests",
        lambda _registry: events.append("cancelled"),
    )
    monkeypatch.setattr(registry, "finish_repair_stop", lambda: None)

    shared_installation.prepare_pool(
        registry,
        checkout=tmp_path / "main",
        confirm=lambda _activity: "drain",
        update_schema=True,
    )

    assert events == ["migrated", "cancelled"]


def test_schema_migration_after_interrupted_maintenance_keeps_its_barrier(tmp_path, monkeypatch):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    _mock_service(monkeypatch, tmp_path, ())
    # An earlier maintenance run stopped the pool and timed out, leaving its barrier.
    shared_installation._set_installation_barrier(registry, tmp_path / "old", action="stop")
    current = registry.stored_schema_version()
    monkeypatch.setattr(registry, "stored_schema_version", lambda: current - 1)
    monkeypatch.setattr(
        registry, "worker_pool_activity", lambda **_options: {"workers": [], "submissions": []}
    )
    monkeypatch.setattr(registry, "migrate_schema", lambda: tmp_path / "backup")

    shared_installation.prepare_pool(
        registry,
        checkout=tmp_path / "main",
        confirm=lambda _activity: pytest.fail("No pool remains to stop"),
        update_schema=True,
    )

    with registry.connection() as db:
        barrier = dict(
            db.execute(
                "SELECT key, value FROM metadata WHERE key IN "
                "('maintenance_mode', 'installation_checkout')"
            ).fetchall()
        )
    assert barrier == {
        "maintenance_mode": "installation",
        "installation_checkout": str(tmp_path / "main"),
    }

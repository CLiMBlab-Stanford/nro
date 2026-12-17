"""The reloading lease keeps clients waiting instead of replacing the scheduler."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from nro.orchestration import scheduler_bus
from nro.orchestration.control_paths import ControlPaths


def _activate(control: Path, *, heartbeat_age: float = 0.0) -> None:
    scheduler_bus.publish_active(
        control, token="token", generation=3, job_id="100", host="node1", port=5000
    )
    path = ControlPaths(control).service_active
    record = json.loads(path.read_text())
    record["heartbeat"] = time.time() - heartbeat_age
    path.write_text(json.dumps(record))


def _age_heartbeat(control: Path, seconds: float) -> dict:
    path = ControlPaths(control).service_active
    record = json.loads(path.read_text())
    record["heartbeat"] = time.time() - seconds
    path.write_text(json.dumps(record))
    return record


def test_a_reloading_lease_lives_through_the_startup_grace(tmp_path):
    _activate(tmp_path)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=60)
    # The re-executed process cannot heartbeat until it has started.
    _age_heartbeat(tmp_path, 10 * scheduler_bus.LEASE_SECONDS)

    assert scheduler_bus.read_active(tmp_path) is not None
    assert scheduler_bus.reloading(tmp_path)["phase"] == "Starting"


def test_a_reloading_lease_has_no_deadline_while_its_heartbeat_is_fresh(tmp_path):
    _activate(tmp_path)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=1)
    path = ControlPaths(tmp_path).service_active
    record = json.loads(path.read_text())
    # An hour-long migration: the grace is long gone, the heartbeat is fresh.
    record["reloading"]["since"] = time.time() - 3600
    record["reloading"]["grace_until"] = time.time() - 3500
    path.write_text(json.dumps(record))
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Migrating")

    assert scheduler_bus.read_active(tmp_path) is not None
    reload = scheduler_bus.reloading(tmp_path)
    assert reload["phase"] == "Migrating"
    assert reload["since"] < time.time() - 3000


def test_a_reload_whose_heartbeat_stops_expires(tmp_path):
    _activate(tmp_path)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=1)
    record = _age_heartbeat(tmp_path, 10 * scheduler_bus.LEASE_SECONDS)
    record["reloading"]["grace_until"] = time.time() - 1
    ControlPaths(tmp_path).service_active.write_text(json.dumps(record))

    assert scheduler_bus.read_active(tmp_path) is None


def test_only_the_active_controller_can_reload(tmp_path):
    _activate(tmp_path)
    with pytest.raises(RuntimeError, match="Only the active controller"):
        scheduler_bus.publish_reloading(tmp_path, token="other", phase="Starting")


def test_activation_clears_the_reloading_mark(tmp_path):
    _activate(tmp_path)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=60)
    scheduler_bus.publish_active(
        tmp_path, token="token", generation=4, job_id="100", host="node1", port=5001
    )
    assert not scheduler_bus.reloading(tmp_path)
    assert scheduler_bus.read_active(tmp_path)["generation"] == 4


def test_a_client_never_starts_a_scheduler_during_a_reload(monkeypatch, tmp_path):
    from nro.orchestration import scheduler_client

    _activate(tmp_path, heartbeat_age=10 * scheduler_bus.LEASE_SECONDS)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=60)
    monkeypatch.setattr(
        scheduler_client,
        "_start_service",
        lambda *_args, **_kwargs: pytest.fail("a reload must not start a replacement"),
    )
    endpoint = scheduler_client.SchedulerEndpoint(tmp_path, tmp_path, object(), tmp_path, tmp_path)

    assert scheduler_client._service_available(endpoint, require_service=True)
    # Without require_service, a live lease also rules out a one-shot update.
    assert scheduler_client._service_available(endpoint, require_service=False)


@pytest.fixture
def service(monkeypatch):
    from nro.orchestration import scheduler_service

    monkeypatch.setattr(scheduler_service, "_STOP", False)
    monkeypatch.setattr(scheduler_service, "_RELOAD", None)
    monkeypatch.setenv("NRO_EXECUTION_SOURCE_DIGEST", "a" * 64)
    yield scheduler_service
    scheduler_service._PLANNING_STOP.clear()


def test_a_reload_request_stops_the_loop_without_shutting_down(service):
    result = service.dispatch(None, {"operation": "server_reload"}, values={}, message_id="m")

    assert result == {"reloading": True, "source_digest": "a" * 64}
    assert service._RELOAD is not None
    assert service._STOP is False
    assert service._PLANNING_STOP.is_set()


def test_the_reload_heartbeat_renews_the_lease_with_its_phase(tmp_path):
    from nro.orchestration import scheduler_service

    _activate(tmp_path)
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=1)
    _age_heartbeat(tmp_path, 10 * scheduler_bus.LEASE_SECONDS)
    heartbeat = scheduler_service._ReloadHeartbeat(tmp_path, "token")
    heartbeat.phase = "Migrating scheduler schema 31 to 32"
    heartbeat.start()
    heartbeat.stop()

    record = json.loads(ControlPaths(tmp_path).service_active.read_text())
    assert time.time() - record["heartbeat"] < 5
    assert record["reloading"]["phase"] == "Migrating scheduler schema 31 to 32"


def test_scheduler_info_reports_the_running_source(service, monkeypatch):
    monkeypatch.setenv("NRO_SCHEDULER_GENERATION", "7")

    result = service.dispatch(None, {"operation": "scheduler_info"}, values={}, message_id="m")

    assert result["source_digest"] == "a" * 64
    assert result["generation"] == 7


def test_reload_replaces_the_process_under_the_same_token(service, monkeypatch, tmp_path):
    executed = {}
    monkeypatch.setattr(
        service, "_reload_command", lambda control, root, token: ["new", "--launch-token", token]
    )
    monkeypatch.setattr(
        "nro.site.configuration.settings", lambda: ({"registry": str(tmp_path)}, None)
    )
    monkeypatch.setattr(
        service.os, "execvpe", lambda path, argv, env: executed.update(argv=argv, env=env)
    )
    monkeypatch.setattr(service.sys, "orig_argv", ["old", "--serve"], raising=False)

    service.exec_reload(launch_token="token", bids_root=tmp_path)

    assert executed["argv"] == ["new", "--launch-token", "token"]
    assert json.loads(executed["env"][service.RELOAD_PREVIOUS_ENV]) == ["old", "--serve"]
    assert "NRO_EXECUTION_SOURCE_DIGEST" not in executed["env"]


def test_reload_releases_the_claim_without_an_installed_release(service, monkeypatch, tmp_path):
    released = []

    def unavailable(*_args):
        raise ValueError("no binding")

    monkeypatch.setattr(service, "_reload_command", unavailable)
    monkeypatch.setattr(
        "nro.site.configuration.settings", lambda: ({"registry": str(tmp_path)}, None)
    )
    monkeypatch.setattr(scheduler_bus, "deactivate", lambda control, token: released.append(token))

    service.exec_reload(launch_token="token", bids_root=tmp_path)

    assert released == ["token"]


def test_a_failed_reload_restores_the_previous_command(service, monkeypatch, tmp_path):
    executed = []
    monkeypatch.setenv(service.RELOAD_PREVIOUS_ENV, json.dumps(["old", "--serve"]))
    monkeypatch.setattr(service.os, "execvpe", lambda path, argv, env: executed.append((argv, env)))
    _activate(tmp_path)

    service._restore_previous_scheduler(tmp_path, "token", "ImportError: boom")

    assert executed[0][0] == ["old", "--serve"]
    # The previous release keeps the lease fresh until it activates.
    assert executed[0][1][service.RELOAD_RESTORING_ENV] == "1"
    assert scheduler_bus.reloading(tmp_path)["phase"] == "Restoring the previous release"
    failure = json.loads((ControlPaths(tmp_path).service / "reload-failed-token.json").read_text())
    assert failure["error"] == "ImportError: boom"


class _Registry:
    def __init__(self, control: Path, schema: int):
        self.paths = type("Paths", (), {"control": control, "bids_root": control})()
        self.schema = schema

    def stored_schema_version(self):
        return self.schema


def _info(**overrides):
    from nro.orchestration.branch_registry import SCHEMA_VERSION as BRANCH_SCHEMA_VERSION
    from nro.orchestration.registry_schema import SCHEMA_VERSION
    from nro.orchestration.worker_protocol import WORKER_PROTOCOL

    return {
        "schema_version": SCHEMA_VERSION,
        "branch_schema_version": BRANCH_SCHEMA_VERSION,
        "worker_protocol": WORKER_PROTOCOL,
        **overrides,
    }


@pytest.mark.parametrize(
    ("info", "reason"),
    [
        (_info(), None),
        (_info(schema_version=_info()["schema_version"] - 1), None),
        (_info(schema_version=_info()["schema_version"] + 1), "registry schema"),
        (_info(branch_schema_version=-1), "scientific registry schema"),
        ({"source_digest": "x"}, "predates live upgrades"),
    ],
)
def test_live_upgrade_blockers(tmp_path, monkeypatch, info, reason):
    from nro.orchestration import scheduler_client
    from nro.site.shared_installation import live_upgrade_blocker

    monkeypatch.setattr(scheduler_client, "service_info", lambda *a, **k: info)
    assert live_upgrade_blocker(_Registry(tmp_path, 0), checkout=tmp_path) == (
        "no scheduler is active"
    )
    _activate(tmp_path)
    blocker = live_upgrade_blocker(_Registry(tmp_path, 0), checkout=tmp_path)
    if reason is None:
        assert blocker is None
    else:
        assert reason in blocker


class _MigratingRegistry:
    def __init__(self, stored):
        self.stored = stored
        self.migrated = False

    def stored_schema_version(self):
        return self.stored

    def migrate_schema(self, *, validate=None):
        self.validate = validate
        self.migrated = True
        return "backup"


def test_a_reload_migrates_a_supported_older_schema(service, tmp_path):
    from nro.orchestration.registry_schema import SCHEMA_VERSION

    current = _MigratingRegistry(SCHEMA_VERSION)
    assert service._migrate_for_reload(current, tmp_path, "token") is False
    assert not current.migrated
    older = _MigratingRegistry(SCHEMA_VERSION - 1)
    assert service._migrate_for_reload(older, tmp_path, "token") is True
    assert older.migrated
    from nro.orchestration.migration_inflight import check_inflight_attempts

    assert older.validate is check_inflight_attempts


def test_a_reload_refuses_a_newer_schema(service, tmp_path):
    from nro.orchestration.registry_schema import SCHEMA_VERSION

    newer = _MigratingRegistry(SCHEMA_VERSION + 1)
    with pytest.raises(RuntimeError, match="cannot migrate"):
        service._migrate_for_reload(newer, tmp_path, "token")
    assert not newer.migrated


def test_live_reload_waits_for_the_new_release(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_client
    from nro.site import shared_installation

    infos = iter([{"source_digest": "old"}, {"source_digest": "new"}])
    monkeypatch.setattr(scheduler_client, "reload_service", lambda *a, **k: {"reloading": True})
    monkeypatch.setattr(scheduler_client, "service_info", lambda *a, **k: next(infos))
    _activate(tmp_path)

    info = shared_installation.reload_live_scheduler(
        _Registry(tmp_path, 0), checkout=tmp_path, source_digest="new", poll_interval=0
    )

    assert info == {"source_digest": "new"}


def test_live_reload_waits_through_a_busy_previous_release(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_client
    from nro.orchestration.errors import SchedulerError
    from nro.site import shared_installation

    answers = iter(
        [
            SchedulerError("Central scheduler did not respond within 60 seconds"),
            {"source_digest": "new"},
        ]
    )

    def info(*_args, **_kwargs):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(scheduler_client, "reload_service", lambda *a, **k: {"reloading": True})
    monkeypatch.setattr(scheduler_client, "service_info", info)
    _activate(tmp_path)

    result = shared_installation.reload_live_scheduler(
        _Registry(tmp_path, 0), checkout=tmp_path, source_digest="new", poll_interval=0
    )

    assert result == {"source_digest": "new"}


def test_live_reload_reports_a_rolled_back_release(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_client
    from nro.site import shared_installation

    _activate(tmp_path)

    def reload(*_args, **_kwargs):
        (ControlPaths(tmp_path).service / "reload-failed-token.json").write_text(
            json.dumps({"error": "ImportError: boom"})
        )
        return {"reloading": True}

    monkeypatch.setattr(scheduler_client, "reload_service", reload)

    with pytest.raises(RuntimeError, match="ImportError: boom"):
        shared_installation.reload_live_scheduler(
            _Registry(tmp_path, 0), checkout=tmp_path, source_digest="new", poll_interval=0
        )


def test_a_failed_reload_after_migration_keeps_the_new_release(tmp_path, monkeypatch):
    from nro.orchestration import scheduler_client
    from nro.site import shared_installation

    def reload(*_args, **_kwargs):
        service = ControlPaths(tmp_path).service
        (service / "reload-migrated-token.json").write_text("{}")
        ControlPaths(tmp_path).service_active.unlink()
        return {"reloading": True}

    monkeypatch.setattr(scheduler_client, "reload_service", reload)
    _activate(tmp_path)

    result = shared_installation.reload_live_scheduler(
        _Registry(tmp_path, 0), checkout=tmp_path, source_digest="new", poll_interval=0
    )

    assert result == {"source_digest": "new", "replacement": True}
    assert not (ControlPaths(tmp_path).service / "reload-migrated-token.json").exists()


_VERSIONS = {"scheduler": 31, "scientific": 9, "definitions": 4, "worker_protocol": 1}


@pytest.mark.parametrize(
    ("baseline", "candidate", "expected"),
    [
        (_VERSIONS, _VERSIONS, "code"),
        (_VERSIONS, {**_VERSIONS, "scheduler": 32}, "schema"),
        (_VERSIONS, {**_VERSIONS, "worker_protocol": 2}, "code"),
        (_VERSIONS, {**_VERSIONS, "worker_protocol": 3}, "drain"),
        (_VERSIONS, {**_VERSIONS, "scientific": 10}, "drain"),
        (_VERSIONS, {**_VERSIONS, "definitions": 5}, "drain"),
        ({**_VERSIONS, "worker_protocol": None}, _VERSIONS, "drain"),
    ],
)
def test_upgrade_classes(baseline, candidate, expected):
    from nro.site.upgrade_rehearsal import upgrade_class

    assert upgrade_class(baseline, candidate)[0] == expected


def test_a_live_upgrade_stops_before_a_definitions_migration(tmp_path, monkeypatch):
    from nro.definitions import migrations
    from nro.site import bootstrap

    site = tmp_path / "site.toml"
    site.write_text(f'definitions = "{tmp_path / "definitions"}"\n')
    monkeypatch.setattr(migrations, "store_schema", lambda _root: migrations.SCHEMA_VERSION - 1)
    with pytest.raises(SystemExit, match="definitions schema"):
        bootstrap._refuse_live_definitions_migration(site)
    monkeypatch.setattr(migrations, "store_schema", lambda _root: migrations.SCHEMA_VERSION)
    bootstrap._refuse_live_definitions_migration(site)


def test_a_live_upgrade_keeps_the_previous_release_layers(tmp_path):
    from nro.site.installation_layers import prune_environments

    parent = tmp_path / ".nro-environments"
    old, new, stale = (parent / f"dependencies-{name}" for name in ("old", "new", "stale"))
    applications = parent / "applications"
    old_app, new_app = applications / "old", applications / "new"
    for path in (old, new, stale, old_app, new_app):
        path.mkdir(parents=True)

    prune_environments(tmp_path, new, active_application=new_app, retain=(old, old_app))

    assert old.is_dir() and new.is_dir() and old_app.is_dir() and new_app.is_dir()
    assert not stale.exists()

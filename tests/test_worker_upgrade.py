"""Worker shells from an older release finish their attempts, then re-execute."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nro.orchestration import scheduler_service
from nro.orchestration.scheduler_implementation import implementation_path
from nro.orchestration.worker_protocol import UPGRADE, WORKER_PROTOCOL, WorkerUpgradeRequired

NEW = "b" * 64
OLD = "a" * 64


class _Registry:
    def __init__(self, control: Path, assignment=None):
        self.paths = SimpleNamespace(control=control)
        self.assignment = assignment
        self.claims = 0

    def current_worker_assignment(self, _worker_id):
        return self.assignment

    def claim_ready_work_item(self, *_args, **_kwargs):
        self.claims += 1
        return None


@pytest.fixture
def installed(tmp_path, monkeypatch):
    path = implementation_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source_digest": NEW}))
    monkeypatch.setenv("NRO_EXECUTION_SOURCE_DIGEST", NEW)
    scheduler_service._INSTALLED_DIGEST[:] = [None, None]
    return tmp_path


def _claim(**fields):
    return {
        "action": "claim",
        "worker_id": "w",
        "resource_classes": ["large"],
        "memory_gb": 8,
        **fields,
    }


def test_a_current_worker_claims_normally(installed):
    registry = _Registry(installed)
    message = _claim(worker_protocol=WORKER_PROTOCOL, source_digest=NEW)

    assert scheduler_service._apply_worker_operation(registry, message) is None
    assert registry.claims == 1


def test_a_worker_from_the_previous_release_is_told_to_upgrade(installed):
    registry = _Registry(installed)
    message = _claim(worker_protocol=WORKER_PROTOCOL, source_digest=OLD)

    assert scheduler_service._apply_worker_operation(registry, message) == UPGRADE
    assert registry.claims == 0


def test_a_legacy_worker_gets_no_work_instead_of_an_upgrade(installed):
    registry = _Registry(installed)

    assert scheduler_service._apply_worker_operation(registry, _claim()) is None
    assert registry.claims == 0


def test_an_outdated_worker_still_receives_its_current_assignment(installed):
    assignment = SimpleNamespace(as_dict=lambda: {"attempt_id": 3})
    registry = _Registry(installed, assignment=assignment)
    message = _claim(worker_protocol=WORKER_PROTOCOL, source_digest=OLD)

    assert scheduler_service._apply_worker_operation(registry, message) == {"attempt_id": 3}


def test_a_scheduler_off_the_installed_release_never_asks_for_upgrades(installed, monkeypatch):
    monkeypatch.setenv("NRO_EXECUTION_SOURCE_DIGEST", OLD)
    registry = _Registry(installed)
    message = _claim(worker_protocol=WORKER_PROTOCOL, source_digest=OLD)

    assert scheduler_service._apply_worker_operation(registry, message) is None
    assert registry.claims == 1


def test_an_unknown_worker_protocol_is_rejected(installed):
    with pytest.raises(ValueError, match="Unsupported worker protocol"):
        scheduler_service._apply_worker_operation(
            _Registry(installed), _claim(worker_protocol=WORKER_PROTOCOL + 1)
        )


def _client(monkeypatch, tmp_path, **environment):
    from nro.orchestration import worker_client

    monkeypatch.setenv("NRO_EXECUTION_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("NRO_EXECUTION_SOURCE_DIGEST", OLD)
    monkeypatch.setenv("NRO_SITE_CONFIG", str(tmp_path / "site.toml"))
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return worker_client.WorkerSchedulerClient(bids_root=tmp_path, control=tmp_path, worker_id="w")


def test_the_client_raises_on_an_upgrade_result(monkeypatch, tmp_path):
    from nro.orchestration import worker_client

    sent = []
    monkeypatch.setattr(
        worker_client, "exchange", lambda _e, message, **_k: sent.append(message) or UPGRADE
    )
    client = _client(monkeypatch, tmp_path)

    with pytest.raises(WorkerUpgradeRequired):
        client.claim_ready_work_item("w", ["large"])
    assert sent[0]["worker_protocol"] == WORKER_PROTOCOL
    assert sent[0]["source_digest"] == OLD


def test_a_reexecuted_client_keeps_its_token_and_sequence(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path, NRO_WORKER_TOKEN="t" * 32, NRO_WORKER_SEQUENCE="41")

    assert client.token == "t" * 32
    assert client.sequence == 41


def _upgrading_registry(tmp_path):
    closed = []
    registry = SimpleNamespace(
        source_digest=OLD,
        worker_id="w",
        token="t" * 32,
        sequence=9,
        close_worker=lambda worker_id: closed.append(worker_id),
    )
    return registry, closed


def test_an_upgrade_reexecutes_with_the_same_identity(monkeypatch, tmp_path):
    from nro.orchestration import scheduler_client, worker

    endpoint = SimpleNamespace(
        source=SimpleNamespace(command=lambda argv, site: ["launch", *argv]),
        python=Path("/py"),
        site=tmp_path,
    )
    monkeypatch.setattr(scheduler_client, "command", lambda *_a, **_k: endpoint)
    executed = {}
    monkeypatch.setattr(
        worker.os, "execvpe", lambda _p, argv, env: executed.update(argv=argv, env=env)
    )
    registry, closed = _upgrading_registry(tmp_path)

    worker.exec_upgrade(registry, control=tmp_path, bids_root=tmp_path, argv=["--memory-gb", "8"])

    assert executed["argv"][-4:] == ["--memory-gb", "8", "--worker-id", "w"]
    assert executed["env"]["NRO_WORKER_TOKEN"] == "t" * 32
    assert executed["env"]["NRO_WORKER_SEQUENCE"] == "9"
    assert executed["env"]["NRO_WORKER_UPGRADED_FROM"] == OLD
    assert closed == []


def test_a_repeated_upgrade_from_the_same_release_exits(monkeypatch, tmp_path):
    from nro.orchestration import worker

    monkeypatch.setenv("NRO_WORKER_UPGRADED_FROM", OLD)
    monkeypatch.setattr(worker.os, "execvpe", lambda *_a: pytest.fail("re-executed again"))
    registry, closed = _upgrading_registry(tmp_path)

    worker.exec_upgrade(registry, control=tmp_path, bids_root=tmp_path, argv=[])

    assert closed == ["w"]


class _Completions(_Registry):
    def __init__(self, control: Path):
        super().__init__(control)
        self.finished = []
        self.heartbeats = []

    def finish_attempt(self, attempt_id, **fields):
        self.finished.append((attempt_id, fields["state"]))

    def heartbeat_worker(self, worker_id, *, state):
        self.heartbeats.append(state)


@pytest.mark.parametrize("version", [None, WORKER_PROTOCOL - 1, WORKER_PROTOCOL])
def test_an_older_worker_can_finish_its_attempt(installed, version):
    registry = _Completions(installed)
    common = {"worker_id": "w", "source_digest": OLD}
    if version is not None:
        common["worker_protocol"] = version

    scheduler_service._apply_worker_operation(
        registry, {**common, "action": "heartbeat", "state": "running"}
    )
    scheduler_service._apply_worker_operation(
        registry, {**common, "action": "finish_attempt", "attempt_id": 7, "state": "success"}
    )

    assert registry.heartbeats == ["running"]
    assert registry.finished == [(7, "success")]


def test_a_worker_poll_during_a_reload_returns_its_fallback(monkeypatch, tmp_path):
    from nro.orchestration import scheduler_bus, scheduler_client, worker_client

    scheduler_bus.publish_active(
        tmp_path, token="token", generation=3, job_id="100", host="localhost", port=1
    )
    scheduler_bus.publish_reloading(tmp_path, token="token", phase="Starting", grace=60)
    monkeypatch.setattr(
        scheduler_client,
        "_start_service",
        lambda *_a, **_k: pytest.fail("a client started a scheduler during a reload"),
    )
    monkeypatch.setattr(worker_client, "WORKER_POLL_TIMEOUT_SECONDS", 0.5)
    client = _client(monkeypatch, tmp_path)

    result = client.worker_checkin("w", state="idle")

    assert result == {"shutdown_requested": False, "attempt_cancel_requested": False}
    assert scheduler_bus.reloading(tmp_path)

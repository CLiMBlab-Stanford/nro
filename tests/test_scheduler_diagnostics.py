from pathlib import Path
from types import SimpleNamespace

from nro.orchestration import process_memory, scheduler_requests, scheduler_service


def test_memory_summary_reports_current_and_peak_rss():
    summary = process_memory.memory_summary()
    assert summary.startswith("RSS ") and "peak" in summary


def test_slow_registration_is_logged(monkeypatch, capsys):
    monkeypatch.setattr(scheduler_requests, "SLOW_REGISTRATION_SECONDS", 0.0)
    monkeypatch.setattr(scheduler_requests, "_register", lambda registry, record, started: None)
    record = {
        "kind": "worker",
        "user": "someone",
        "payload": {"operation": "worker", "action": "finish"},
    }

    scheduler_requests.register(None, record)

    output = capsys.readouterr().out
    assert "Slow request registration" in output
    assert "worker/worker/finish from someone" in output


def test_slow_snapshot_reports_each_phase(monkeypatch, capsys):
    topology = SimpleNamespace(
        records={
            "main": SimpleNamespace(retired=False, checkouts=["/checkout"]),
            "old": SimpleNamespace(retired=True, checkouts=["/old"]),
        }
    )
    monkeypatch.setattr(
        scheduler_service,
        "BranchStore",
        lambda control: SimpleNamespace(read=lambda: SimpleNamespace(topology=topology)),
    )
    monkeypatch.setattr(scheduler_service, "status", lambda registry, **options: {"rows": []})
    monkeypatch.setattr(scheduler_service, "SLOW_SNAPSHOT_SECONDS", 0.0)
    registry = SimpleNamespace(
        paths=SimpleNamespace(control="/control"),
        work_item_status_snapshot=lambda read_only: [],
        work_item_dependencies=lambda read_only: [],
    )

    assert scheduler_service._branch_reports(registry) == {"main": {"rows": []}}
    output = capsys.readouterr().out
    assert "Slow status snapshot" in output
    assert "rows " in output and "dependencies " in output and "main " in output
    assert "old " not in output


def test_session_mutex_reports_long_holds_and_waits(monkeypatch, capsys):
    import threading
    import time

    from nro.orchestration.registry import SessionMutex

    monkeypatch.setattr(SessionMutex, "report_seconds", 0.05)
    mutex = SessionMutex()
    holding = threading.Event()

    def hold():
        mutex.acquire()
        holding.set()
        time.sleep(0.2)
        mutex.release()

    holder = threading.Thread(target=hold, name="long-holder")
    holder.start()
    assert holding.wait(5)
    mutex.acquire()
    mutex.release()
    holder.join()

    output = capsys.readouterr().out
    assert "Registry session hold: long-holder held it" in output
    assert "test_scheduler_diagnostics.py" in output
    assert "waited" in output and "last held by long-holder" in output


def test_session_mutex_is_quiet_without_reporting(capsys):
    from nro.orchestration.registry import SessionMutex

    mutex = SessionMutex()
    mutex.acquire()
    mutex.release()
    assert capsys.readouterr().out == ""


def test_a_resent_request_is_not_registered_twice(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()
    registrations = []

    def slow_register(registry, record):
        registrations.append(record["id"])
        entered.set()
        assert release.wait(5)
        return {"result": "done"}

    monkeypatch.setattr(scheduler_requests, "register", slow_register)
    coordinator = scheduler_requests.RequestCoordinator(None, lambda record: {})
    record = {"id": "same", "kind": "command", "payload": {"operation": "admit_many"}}
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(coordinator.submit, record, executor)
        assert entered.wait(5)
        resent = coordinator.submit(record, executor)
        release.set()
        assert resent.result() == {"pending": "same"}
        assert first.result().result() == {"result": "done"}
    assert registrations == ["same"]


def test_one_shot_diagnostics_stay_off_the_response_stream(monkeypatch, capsys):
    import json

    def request(*, launch_token, bids_root, response_stream):
        print("Slow status snapshot: 12.0s")
        print(json.dumps({"result": {"ok": True}}), file=response_stream)
        return 0

    monkeypatch.setattr(scheduler_service, "_run_once", request)

    assert scheduler_service.run_once(launch_token="t", bids_root=Path("/b")) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"result": {"ok": True}}
    assert "Slow status snapshot" in captured.err

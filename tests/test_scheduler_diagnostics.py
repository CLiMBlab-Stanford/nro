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

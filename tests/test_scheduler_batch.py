from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from nro.definitions.store import fingerprint
from nro.orchestration import manifests, scheduler_operations, scheduler_service
from nro.orchestration.artifact_resolution import closure_fingerprint
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.registry import Registry
from nro.orchestration.source_snapshots import SourceSnapshot


def test_status_projection_omits_execution_payloads() -> None:
    row = {
        "id": 1,
        "status": "Success",
        "artifact_contract_json": "large contract",
        "command_json": "large command",
        "expected_outputs_json": "large outputs",
        "input_paths_json": "large inputs",
        "runtime_config_path": "/runtime/config.yml",
    }

    assert scheduler_operations.compact_status_rows([row]) == [{"id": 1, "status": "Success"}]
    assert "artifact_contract_json" in row


def test_batch_verifies_source_and_assesses_only_reusable_candidates(monkeypatch, tmp_path):
    class Database:
        @staticmethod
        def execute(statement, *_args, **_kwargs):
            if "SELECT id,artifact_state,current_generation" in statement:
                return (
                    {"id": 1, "artifact_state": "fresh", "current_generation": 0},
                    {"id": 2, "artifact_state": "fresh", "current_generation": 0},
                )
            return SimpleNamespace(fetchone=lambda: None)

    db = Database()
    registry = SimpleNamespace(
        paths=SimpleNamespace(bids_root=tmp_path / "BIDS", control=tmp_path / "control"),
        connection=lambda **_kwargs: nullcontext(db),
    )
    source = {"root": str(tmp_path / "source"), "digest": "a" * 64}
    entries = [
        {
            "project": project,
            "payload": {
                "project": project,
                "source": source,
                "contracts": {
                    f"{project}-upstream": {"project": project, "kind": "upstream"},
                    project: {"project": project, "kind": "terminal"},
                },
                "terminals": [project],
            },
        }
        for project in ("one", "one", "two")
    ]
    verified = []
    assessed = []
    admitted = []
    candidate_queries = []

    monkeypatch.setattr(
        SourceSnapshot, "verify_manifest", lambda self: verified.append(self.digest)
    )
    monkeypatch.setattr(
        "nro.orchestration.artifact_validation.assess_cached_artifacts",
        lambda selected, work_item_ids: (
            assessed.append((selected, work_item_ids)) or set(work_item_ids)
        ),
    )
    monkeypatch.setattr(
        Registry,
        "for_project",
        lambda project, **kwargs: SimpleNamespace(project=project, kwargs=kwargs),
    )
    topology = object()
    monkeypatch.setattr(
        scheduler_service,
        "BranchStore",
        lambda _control: SimpleNamespace(
            _lock=lambda: nullcontext(), read=lambda: SimpleNamespace(topology=topology)
        ),
    )

    def candidates(_db, project, **kwargs):
        candidate_queries.append((project, kwargs))
        return (
            SimpleNamespace(evidence={"work_item_id": 1 if project == "one" else 2}, generation=0),
        )

    monkeypatch.setattr(scheduler_service, "candidates_locked", candidates)
    monkeypatch.setattr(scheduler_service, "protected_site_fingerprint", lambda _path: "site")

    def fake_admit(selected, payload, **kwargs):
        admitted.append((selected, payload, kwargs))
        return payload["project"]

    monkeypatch.setattr(scheduler_service, "_admit", fake_admit)

    result = scheduler_service.admit_many(
        registry,
        entries,
        checkout=tmp_path / "checkout",
        site_values={"definitions": str(tmp_path / "definitions")},
    )

    assert result == ["one", "one", "two"]
    assert verified == ["a" * 64]
    assert assessed == [(registry, {1, 2})]
    assert candidate_queries == [
        (
            "one",
            {
                "fresh_only": False,
                "contract_fingerprints": {
                    closure_fingerprint(fingerprint({"project": "one", "kind": "upstream"}), {}),
                    closure_fingerprint(fingerprint({"project": "one", "kind": "terminal"}), {}),
                },
                "computed": {},
            },
        ),
        (
            "two",
            {
                "fresh_only": False,
                "contract_fingerprints": {
                    closure_fingerprint(fingerprint({"project": "two", "kind": "upstream"}), {}),
                    closure_fingerprint(fingerprint({"project": "two", "kind": "terminal"}), {}),
                },
                "computed": {},
            },
        ),
    ]
    assert all(call[2]["assess"] is False for call in admitted)
    assert all(call[2]["source_verified"] is True for call in admitted)
    assert all(call[2]["expected_site"] == "site" for call in admitted)
    assert [call[2]["locked"] for call in admitted] == [
        (topology, db, (SimpleNamespace(evidence={"work_item_id": 1}, generation=0),)),
        (topology, db, (SimpleNamespace(evidence={"work_item_id": 1}, generation=0),)),
        (topology, db, (SimpleNamespace(evidence={"work_item_id": 2}, generation=0),)),
    ]


def test_batch_rolls_back_every_admission_when_a_later_entry_fails(monkeypatch, tmp_path):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    source = {"root": str(tmp_path / "source"), "digest": "a" * 64}
    entries = [
        {"project": project, "payload": {"project": project, "source": source}}
        for project in ("one", "two")
    ]
    monkeypatch.setattr(SourceSnapshot, "verify_manifest", lambda self: None)
    monkeypatch.setattr(manifests, "assess_registry", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        Registry,
        "for_project",
        lambda project, **kwargs: SimpleNamespace(project=project, kwargs=kwargs),
    )
    topology = object()
    monkeypatch.setattr(
        scheduler_service,
        "BranchStore",
        lambda _control: SimpleNamespace(
            _lock=lambda: nullcontext(), read=lambda: SimpleNamespace(topology=topology)
        ),
    )
    monkeypatch.setattr(scheduler_service, "candidates_locked", lambda _db, _project, **_kwargs: ())
    monkeypatch.setattr(scheduler_service, "protected_site_fingerprint", lambda _path: "site")
    calls = 0

    def fake_admit(_registry, _payload, **kwargs):
        nonlocal calls
        calls += 1
        db = kwargs["locked"][1]
        db.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES ('batch-test', 'written')")
        if calls == 2:
            raise RuntimeError("later admission failed")
        return "request-one"

    monkeypatch.setattr(scheduler_service, "_admit", fake_admit)

    with pytest.raises(RuntimeError, match="later admission failed"):
        scheduler_service.admit_many(
            registry,
            entries,
            checkout=tmp_path / "checkout",
            site_values={"definitions": str(tmp_path / "definitions")},
        )

    with registry.connection() as db:
        assert db.execute("SELECT value FROM metadata WHERE key='batch-test'").fetchone() is None


def test_status_uses_mixed_contract_assessment_for_every_checkout(monkeypatch, tmp_path):
    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    branches = BranchStore(registry.paths.control)
    main = tmp_path / "main"
    feature = tmp_path / "feature"
    main.mkdir()
    feature.mkdir()
    revision = branches.initialize().revision
    monkeypatch.setattr(
        "nro.orchestration.branches.checkout_identity",
        lambda checkout: (checkout, checkout.name, "revision"),
    )
    branches.authorize_checkout("main", main, revision=revision)
    branches.register("feature", "dev", revision=branches.read().revision, checkout=feature)
    assessed = []
    monkeypatch.setattr(
        manifests,
        "assess_registry",
        lambda selected, **kwargs: assessed.append((selected, kwargs)),
    )

    scheduler_operations.status(registry, checkout=main, mode="verify")
    scheduler_operations.status(registry, checkout=feature, mode="verify")

    assert assessed == [
        (
            registry,
            {"work_item_ids": set(), "compiled": False, "recover_public": True},
        ),
        (
            registry,
            {"work_item_ids": set(), "compiled": False, "recover_public": True},
        ),
    ]


def test_main_status_does_not_adopt_another_branch_recovery_record(monkeypatch, tmp_path):
    from nro.definitions.store import ConfigStore
    from nro.orchestration import branches as branches_module

    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    branches = BranchStore(registry.paths.control)
    checkout = tmp_path / "main"
    checkout.mkdir()
    monkeypatch.setattr(
        branches_module,
        "checkout_identity",
        lambda path: (Path(path), "main", "a" * 40),
    )
    snapshot = branches.initialize()
    branches.authorize_checkout("main", checkout, revision=snapshot.revision)
    topology = branches.read().topology
    dev_owner = topology.records["dev"].registry_id
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)

    def spec(key: str) -> WorkItemSpec:
        output = tmp_path / f"{key}.txt"
        return WorkItemSpec.create(
            key=key,
            module="anat",
            project="demo",
            participant="01",
            entities={},
            scope="subject",
            module_lineage_id=registered.lineages["anat"],
            config_fingerprint="configuration",
            directory_label=registered.directories["anat"],
            runtime_config=registry.runtime_config_path(registered, "anat"),
            command=("python", "-m", "nro.modules.anat"),
            dependencies=(),
            input_paths=(),
            output_root=output.parent,
            output_prefix=key,
            expected_outputs=(output,),
            output_format="test",
            resource_class="small",
        )

    legacy, recovered = spec("legacy-main"), spec("recovered-dev")
    ids = registry.register_work_items((legacy, recovered))
    with registry.connection(write=True) as db:
        db.execute(
            "UPDATE work_items SET artifact_state='stale' WHERE id IN (?,?)",
            (ids[legacy.key], ids[recovered.key]),
        )
        db.execute(
            "INSERT INTO branch_work_items VALUES (?,?,?,?)",
            (dev_owner, recovered.key, ids[recovered.key], "{}"),
        )

    report = scheduler_operations.status(registry, checkout=checkout, mode="cached")

    assert report["visible_ids"] == [ids[legacy.key]]
    assert [row["id"] for row in report["rows"]] == [ids[legacy.key]]


def test_failed_request_logs_traceback_and_keeps_reply(monkeypatch, capsys, tmp_path):
    import sqlite3

    def failing_dispatch(*_args, **_kwargs):
        raise sqlite3.OperationalError("too many SQL variables")

    monkeypatch.setattr(scheduler_service, "dispatch", failing_dispatch)
    record = {"id": "message-1", "payload": {"project": "demo", "operation": "run"}}

    response = scheduler_service._message_response(
        record,
        values={"bids": tmp_path / "bids", "registry": tmp_path / "registry"},
    )

    assert response == {"error": "too many SQL variables", "error_type": "OperationalError"}
    output = capsys.readouterr().out
    assert "Scheduler request message-1 (run) failed:" in output
    assert "Traceback (most recent call last)" in output
    assert "failing_dispatch" in output

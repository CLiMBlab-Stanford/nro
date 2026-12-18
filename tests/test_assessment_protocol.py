"""Scientific validators exchange bounded reports with a catalog-independent publisher."""

import json
import os
import sys
from pathlib import Path

import pytest

from nro.definitions.store import ConfigStore, fingerprint
from nro.orchestration import manifests
from nro.orchestration.artifact_records import file_record, inventories_match, inventory
from nro.orchestration.artifact_validation import assess_cached_artifacts
from nro.orchestration.assessment import (
    AssessmentConflict,
    AssessmentReport,
    AssessmentSnapshot,
    apply_assessment,
    capture_assessment,
)
from nro.orchestration.catalog import module_descriptor
from nro.orchestration.completion import record_completion
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.registry import Registry


@pytest.fixture
def graph(tmp_path):
    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    processing = module_descriptor("anat").processing_contract()
    specs = []
    for name, parents in [("root", ()), ("leaf", ("root",)), ("unrelated", ())]:
        output = (
            tmp_path
            / "BIDS/demo/derivatives/nro/anat"
            / registered.directories["anat"]
            / "sub-01"
            / name
            / "result_manifest.json"
        )
        output.parent.mkdir(parents=True)
        output.write_text(
            json.dumps(
                {"complete": True, "output_metadata_contract": processing["output_metadata"]}
            )
        )
        specs.append(
            WorkItemSpec.create(
                key=name,
                module="anat",
                project="demo",
                participant="01",
                entities={},
                scope="subject",
                module_lineage_id=registered.lineages["anat"],
                directory_label=registered.directories["anat"],
                config_fingerprint=workflow.configuration("anat").scientific_fingerprint,
                runtime_config=registry.runtime_config_path(registered, "anat"),
                command=(sys.executable, "-m", "nro.modules.anat"),
                input_paths=(),
                expected_outputs=(output,),
                output_root=output.parent,
                output_prefix=None,
                dependencies=parents,
                resource_class="large",
                processing=processing,
            )
        )
    registry.create_request(
        registered=registered,
        target_module="anat",
        selectors={},
        work_items=specs,
        terminal_work_item_keys=("leaf", "unrelated"),
        concurrency=5,
        partition=None,
    )
    ids = registry.work_item_ids(tuple(spec.key for spec in specs))
    return registry, specs, ids


def test_snapshot_is_consistent_detached_and_includes_ancestors(graph, monkeypatch):
    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["leaf"]])
    assert {row["id"] for row in snapshot.work_items} == {ids["root"], ids["leaf"]}
    decoded = AssessmentSnapshot.from_dict(snapshot.as_dict())
    assert decoded == snapshot
    detached = snapshot.as_dict()
    detached["work_items"][0]["module"] = "changed"
    assert decoded == snapshot
    before = registry.paths.database.read_bytes()
    monkeypatch.setattr(
        Registry, "connection", lambda *a, **k: pytest.fail("Validator opened registry")
    )
    report = manifests.evaluate_assessment(decoded)
    assert AssessmentReport.from_dict(report.as_dict()) == report
    assert registry.paths.database.read_bytes() == before
    assert decoded.completions == ()


def test_recovered_branch_artifact_uses_its_registered_contract(graph, monkeypatch):
    registry, _, ids = graph
    row = next(item for item in registry.work_item_rows() if item["id"] == ids["root"])
    with registry.connection(write=True) as db:
        db.execute(
            "INSERT INTO branch_work_items VALUES (?,?,?,?)",
            ("branch-owner", "root", ids["root"], row["artifact_contract_json"]),
        )
    snapshot = capture_assessment(registry, work_item_ids=[ids["root"]])
    assert snapshot.work_items[0]["branch_owned"] == 1
    monkeypatch.setattr(
        manifests,
        "_current_contract",
        lambda _row: pytest.fail("Recovered branch contract was recompiled centrally"),
    )
    report = manifests.evaluate_assessment(snapshot)
    assert report.updates[0]["contract"] is None


def test_repair_can_recover_branch_artifact_from_public_evidence(graph):
    registry, _, ids = graph
    row = next(item for item in registry.work_item_rows() if item["id"] == ids["root"])
    with registry.connection(write=True) as db:
        db.execute(
            "INSERT INTO branch_work_items VALUES (?,?,?,?)",
            ("branch-owner", "root", ids["root"], row["artifact_contract_json"]),
        )

    state = manifests.assess_registry(
        registry,
        work_item_ids=[ids["root"]],
        compiled=True,
        recover_public=True,
    )[ids["root"]]

    assert state[0] == "fresh", state
    assert "private orchestration provenance is unavailable" in state[1]


def test_repair_rejects_output_newer_than_public_completion_manifest(graph):
    registry, _, ids = graph
    row = next(item for item in registry.work_item_rows() if item["id"] == ids["root"])
    completion = Path(json.loads(row["expected_outputs_json"])[0])
    derivative = completion.with_name("result.nii.gz")
    derivative.write_bytes(b"completed derivative")
    document = json.loads(completion.read_text())
    document["public_outputs"] = [str(derivative)]
    completion.write_text(json.dumps(document))
    os.utime(completion, ns=(1_000_000_000, 1_000_000_000))
    os.utime(derivative, ns=(2_000_000_000, 2_000_000_000))

    state = manifests.assess_registry(
        registry,
        work_item_ids=[ids["root"]],
        compiled=True,
        recover_public=True,
    )[ids["root"]]

    assert state[0] == "corrupt", state
    assert "changed after its completion manifest" in state[1]


def test_global_registry_writes_receipts_inside_the_work_item_project(graph):
    from nro.orchestration.ownership import write_work_item_ownership

    registry, _, ids = graph
    global_registry = Registry.for_project(
        "", bids_root=registry.paths.bids_root, registry_path=registry.paths.control
    )
    receipt = write_work_item_ownership(global_registry, ids["root"])
    assert receipt.is_relative_to(registry.paths.bids_root / "demo" / "derivatives")
    assert not (registry.paths.bids_root / "derivatives").exists()


def test_assessment_does_not_rewrite_ownership_receipts(graph, monkeypatch):
    from nro.orchestration.ownership import write_work_item_ownership

    registry, _, ids = graph
    write_work_item_ownership(registry, ids["root"])
    monkeypatch.setattr(
        manifests,
        "write_work_item_ownership",
        lambda *_args, **_kwargs: pytest.fail("assessment rewrote ownership"),
    )
    assert (
        manifests.assess_registry(registry, work_item_ids=[ids["root"]])[ids["root"]][0] == "fresh"
    )


def test_assessment_restores_a_missing_ownership_receipt(graph):
    from nro.orchestration.ownership import work_item_record_path

    registry, _, ids = graph
    assert (
        manifests.assess_registry(registry, work_item_ids=[ids["root"]])[ids["root"]][0] == "fresh"
    )
    row = next(row for row in registry.work_item_rows() if row["id"] == ids["root"])
    receipt = work_item_record_path(
        registry.paths.bids_root / "demo",
        "anat",
        row["directory_label"],
        "anat",
        row["work_item_key"],
    )
    assert receipt.is_file()


@pytest.mark.parametrize(
    "mutation",
    ["generation", "contract", "inputs", "graph", "configuration", "claim", "reservation"],
)
def test_obsolete_reports_cannot_overwrite_newer_state(graph, mutation):
    registry, specs, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["leaf"]])
    report = manifests.evaluate_assessment(snapshot)
    with registry.connection(write=True) as db:
        if mutation == "generation":
            db.execute(
                "UPDATE work_items SET current_generation=1, artifact_state='fresh' WHERE id=?",
                (ids["root"],),
            )
        elif mutation == "contract":
            db.execute(
                "UPDATE work_items SET artifact_fingerprint='new' WHERE id=?", (ids["leaf"],)
            )
        elif mutation == "inputs":
            db.execute(
                "UPDATE work_item_payloads SET input_paths_json='[\"new-input\"]' "
                "WHERE work_item_id=?",
                (ids["leaf"],),
            )
        elif mutation == "graph":
            db.execute(
                "INSERT INTO work_item_dependencies VALUES (?, ?, ?, NULL)",
                (ids["leaf"], ids["unrelated"], "input"),
            )
        elif mutation == "configuration":
            db.execute(
                "UPDATE module_lineages SET resolved_yaml='changed: true' WHERE id=?",
                (specs[0].module_lineage_id,),
            )
        elif mutation == "reservation":
            db.execute("INSERT INTO artifact_mutations VALUES (?, ?)", (ids["root"], "mutation"))
    if mutation == "claim":
        registry.register_worker("test", resource_class="large")
        assert registry.claim_ready_work_item("test", ("large",)) is not None
    before = registry.work_item_rows()
    with pytest.raises(AssessmentConflict):
        apply_assessment(registry, snapshot, report)
    after = registry.work_item_rows()
    for rows in (before, after):
        for row in rows:
            row.pop("elapsed_seconds", None)
    assert after == before


def test_unrelated_work_resources_and_heartbeats_do_not_reject_report(graph):
    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["leaf"]])
    report = manifests.evaluate_assessment(snapshot)
    with registry.connection(write=True) as db:
        db.execute("UPDATE work_items SET current_generation=8 WHERE id=?", (ids["unrelated"],))
        db.execute("UPDATE work_items SET memory_gb=128, max_memory_gb=256")
    registry.register_worker("idle", resource_class="large")
    registry.heartbeat_worker("idle", state="idle")
    states = apply_assessment(registry, snapshot, report)
    assert states[ids["root"]][0] == "fresh"
    assert states[ids["leaf"]][0] == "fresh"
    assert ids["unrelated"] not in states


@pytest.mark.parametrize(
    "change", ["extra", "duplicate", "unknown_field", "fingerprint", "bad_state"]
)
def test_reports_cannot_expand_or_change_their_publication_scope(graph, change):
    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["root"]])
    value = manifests.evaluate_assessment(snapshot).as_dict()
    if change == "extra":
        value["updates"].append({**value["updates"][0], "id": ids["unrelated"]})
    elif change == "duplicate":
        value["updates"].append(value["updates"][0])
    elif change == "unknown_field":
        value["updates"][0]["current_generation"] = 10
    elif change == "fingerprint":
        value["snapshot_fingerprint"] = "wrong"
    elif change == "bad_state":
        value["updates"][0]["state"] = "success"
    with pytest.raises(ValueError):
        apply_assessment(registry, snapshot, AssessmentReport.from_dict(value))
    assert all(row["artifact_state"] == "missing" for row in registry.work_item_rows())


def test_normal_assessment_retries_a_concurrent_completion(graph, monkeypatch):
    registry, _, ids = graph
    evaluate = manifests.evaluate_assessment
    calls = []

    def concurrent(snapshot, **options):
        report = evaluate(snapshot, **options)
        calls.append(snapshot)
        if len(calls) == 1:
            with registry.connection(write=True) as db:
                db.execute("UPDATE work_items SET current_generation=1 WHERE id=?", (ids["root"],))
        return report

    monkeypatch.setattr(manifests, "evaluate_assessment", concurrent)
    result = manifests.assess_registry(registry, work_item_ids=[ids["leaf"]])
    assert result[ids["root"]][0] == "fresh"
    assert len(calls) == 2


def test_assessment_cannot_redirect_outputs(graph):
    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["root"]])
    value = manifests.evaluate_assessment(snapshot).as_dict()
    contract = json.loads(snapshot.work_items[0]["artifact_contract_json"])
    contract["output"]["root"] = "/unrelated"
    value["updates"][0]["contract"] = contract
    with pytest.raises(ValueError, match="cannot change"):
        apply_assessment(registry, snapshot, AssessmentReport.from_dict(value))


def test_assessment_can_advance_contract_schema(graph):
    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=[ids["root"]])
    value = manifests.evaluate_assessment(snapshot).as_dict()
    contract = json.loads(snapshot.work_items[0]["artifact_contract_json"])
    contract["contract_schema"] += 1
    value["updates"][0]["contract"] = contract

    apply_assessment(registry, snapshot, AssessmentReport.from_dict(value))

    row = next(row for row in registry.work_item_rows() if row["id"] == ids["root"])
    assert (
        json.loads(row["artifact_contract_json"])["contract_schema"] == contract["contract_schema"]
    )


@pytest.mark.parametrize("declared", (True, False))
def test_assessment_drops_only_inputs_a_migration_retires(graph, monkeypatch, declared):
    from nro.orchestration import contract_migrations

    registry, _, ids = graph
    retired = "/snapshot/nro/modules/anat/resources/reference.nii.gz"
    with registry.connection(write=True) as db:
        contract = json.loads(
            db.execute(
                "SELECT artifact_contract_json FROM work_item_payloads WHERE work_item_id=?",
                (ids["root"],),
            ).fetchone()[0]
        )
        stored = {**contract, "inputs": [*contract["inputs"], retired]}
        db.execute(
            "UPDATE work_item_payloads SET artifact_contract_json=? WHERE work_item_id=?",
            (json.dumps(stored), ids["root"]),
        )
    monkeypatch.setattr(
        contract_migrations,
        "retired_input",
        lambda module, path: declared and module == "anat" and path == retired,
    )
    snapshot = capture_assessment(registry, work_item_ids=[ids["root"]])
    value = manifests.evaluate_assessment(snapshot).as_dict()
    value["updates"][0]["contract"] = {
        **contract,
        "contract_schema": contract["contract_schema"] + 1,
    }

    if declared:
        apply_assessment(registry, snapshot, AssessmentReport.from_dict(value))
        row = next(row for row in registry.work_item_rows() if row["id"] == ids["root"])
        assert retired not in json.loads(row["artifact_contract_json"])["inputs"]
    else:
        with pytest.raises(ValueError, match="cannot change"):
            apply_assessment(registry, snapshot, AssessmentReport.from_dict(value))


def test_equivalent_parent_contract_migration_preserves_descendant_freshness(graph):
    registry, _, ids = graph
    with registry.connection(write=True) as db:
        db.execute(
            "UPDATE work_items SET artifact_state='fresh',current_generation=4 WHERE id=?",
            (ids["root"],),
        )
        db.execute(
            "UPDATE work_items SET artifact_state='fresh' WHERE id=?",
            (ids["leaf"],),
        )
        db.execute(
            """UPDATE work_item_dependencies SET required_generation=3
               WHERE work_item_id=? AND upstream_work_item_id=?""",
            (ids["leaf"], ids["root"]),
        )
    snapshot = capture_assessment(registry, work_item_ids=[ids["leaf"]])
    root = next(row for row in snapshot.work_items if row["id"] == ids["root"])
    contract = json.loads(root["artifact_contract_json"])
    contract["contract_schema"] += 1
    updates = []
    for row in snapshot.work_items:
        updates.append(
            {
                "id": int(row["id"]),
                "state": "fresh",
                "reason": "Completed successfully",
                "contract": contract if row["id"] == ids["root"] else None,
                "command": None,
                "inputs": None,
            }
        )

    states = apply_assessment(
        registry,
        snapshot,
        AssessmentReport(snapshot.fingerprint, tuple(updates)),
    )

    assert states[ids["root"]][0] == "fresh"
    assert states[ids["leaf"]][0] == "fresh"
    with registry.connection() as db:
        generation = db.execute(
            "SELECT current_generation FROM work_items WHERE id=?", (ids["root"],)
        ).fetchone()[0]
        required = db.execute(
            """SELECT required_generation FROM work_item_dependencies
               WHERE work_item_id=? AND upstream_work_item_id=?""",
            (ids["leaf"], ids["root"]),
        ).fetchone()[0]
    assert generation == required == 4


def test_scheduler_defers_contended_assessment(graph, monkeypatch):
    from nro.orchestration import scheduler_maintenance

    registry, _, _ = graph
    registry.register_worker("active", resource_class="large")
    assert registry.claim_ready_work_item("active", ("large",)) is not None

    def conflict(*args, **kwargs):
        raise AssessmentConflict("test contention")

    monkeypatch.setattr(manifests, "assess_registry", conflict)
    scheduler_maintenance.refresh_scheduler_state(registry)
    with registry.connection() as db:
        assert (
            db.execute(
                "SELECT value FROM metadata WHERE key='artifact_assessment_lease_until'"
            ).fetchone()[0]
            == "0"
        )


def test_workers_may_claim_independent_work_during_artifact_assessment(graph):
    registry, _, ids = graph
    assert registry.reserve_artifact_assessment()
    registry.register_worker("active", resource_class="large")

    claim = registry.claim_ready_work_item("active", ("large",))

    assert claim is not None
    assert claim.work_item_id in {ids["root"], ids["unrelated"]}
    registry.finish_artifact_assessment()


def test_scheduler_maintenance_assesses_only_active_execution(graph, monkeypatch):
    from nro.orchestration import scheduler_maintenance

    registry, _, ids = graph
    registry.register_worker("active", resource_class="large")
    claim = registry.claim_ready_work_item("active", ("large",))
    assert claim is not None
    calls = []
    monkeypatch.setattr(
        manifests,
        "assess_registry",
        lambda selected, **options: calls.append((selected, options)) or {},
    )

    scheduler_maintenance.refresh_scheduler_state(registry)

    assert len(calls) == 1
    assert calls[0][0] is registry
    assert calls[0][1]["work_item_ids"] == (claim.work_item_id,)
    assert calls[0][1]["compiled"] is False
    assert set(registry.demanded_work_item_ids()) == set(ids.values())


def test_pending_resource_step_remains_in_active_assessment_scope(graph):
    registry, _, _ = graph
    registry.register_worker("active", resource_class="large")
    claim = registry.claim_ready_work_item("active", ("large",))
    assert claim is not None
    assert registry.active_execution_work_item_ids() == (claim.work_item_id,)

    registry.defer_resource_step(
        claim.attempt_id,
        step_id="gpu-step",
        resource_class="gpu",
    )

    assert registry.active_execution_work_item_ids() == (claim.work_item_id,)


def test_worker_validates_registered_contract_without_scientific_catalog(graph, monkeypatch):
    import nro.orchestration.catalog as catalog

    registry, specs, ids = graph
    registry.register_worker("test", resource_class="large")
    claim = registry.claim_ready_work_item("test", ("large",))
    assert claim.work_item_id == ids["root"]
    with registry.connection(write=True) as db:
        contract = json.loads(
            db.execute(
                "SELECT artifact_contract_json FROM work_item_payloads WHERE work_item_id=?",
                (ids["root"],),
            ).fetchone()[0]
        )
        contract["module"] = "unknown_extension"
        db.execute(
            "UPDATE work_items SET module=?,artifact_fingerprint=? WHERE id=?",
            ("unknown_extension", fingerprint(contract), ids["root"]),
        )
        db.execute(
            "UPDATE work_item_payloads SET artifact_contract_json=? WHERE work_item_id=?",
            (json.dumps(contract), ids["root"]),
        )
    monkeypatch.setattr(
        catalog,
        "module_descriptor",
        lambda *_: pytest.fail("Worker consulted a scientific catalog"),
    )
    monkeypatch.setattr(
        catalog, "canonical_contract", lambda *_: pytest.fail("Worker recompiled a contract")
    )
    record_completion(
        registry,
        work_item_id=ids["root"],
        attempt_id=claim.attempt_id,
        outputs=specs[0].expected_outputs,
    )
    assert (
        manifests.assess_registry(registry, work_item_ids=[ids["root"]], compiled=True)[
            ids["root"]
        ][0]
        == "fresh"
    )
    with registry.connection(write=True) as db:
        contract["processing"]["new_requirement"] = True
        db.execute(
            "UPDATE work_items SET artifact_fingerprint=? WHERE id=?",
            (fingerprint(contract), ids["root"]),
        )
        db.execute(
            "UPDATE work_item_payloads SET artifact_contract_json=? WHERE work_item_id=?",
            (json.dumps(contract), ids["root"]),
        )
    assert (
        manifests.assess_registry(registry, work_item_ids=[ids["root"]], compiled=True)[
            ids["root"]
        ][0]
        == "stale"
    )


def test_cached_artifact_metadata_propagates_upstream_changes(graph):
    registry, specs, ids = graph
    by_key = {spec.key: spec for spec in specs}
    registry.register_worker("metadata", resource_class="large")
    while claim := registry.claim_ready_work_item("metadata", ("large",)):
        record_completion(
            registry,
            work_item_id=claim.work_item_id,
            attempt_id=claim.attempt_id,
            outputs=by_key[claim.work_item_key].expected_outputs,
        )

    assert assess_cached_artifacts(registry, ids.values()) == set(ids.values())
    root_output = by_key["root"].expected_outputs[0]
    stat = root_output.stat()
    os.utime(root_output, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))

    reusable = assess_cached_artifacts(registry, ids.values())
    assert ids["root"] not in reusable
    assert ids["leaf"] not in reusable
    assert ids["unrelated"] in reusable
    rows = {row["id"]: row for row in registry.work_item_rows()}
    assert rows[ids["root"]]["artifact_state"] == "stale"
    assert rows[ids["leaf"]]["artifact_state"] == "stale"


def test_completed_file_record_uses_metadata_without_content_hash(tmp_path):
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("content")

    record = inventory((artifact,))[0]

    stat = artifact.stat()
    assert record == {
        "path": str(artifact.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    legacy = file_record(artifact)
    assert "sha256" in legacy
    assert inventories_match([record], [legacy])


def test_narrow_capture_matches_the_filtered_full_capture(graph):
    registry, _, ids = graph
    full = capture_assessment(registry)
    narrow = capture_assessment(registry, work_item_ids=[ids["leaf"]])
    keep = {ids["root"], ids["leaf"]}

    assert narrow.work_items == tuple(row for row in full.work_items if row["id"] in keep)
    assert narrow.dependencies == tuple(
        edge for edge in full.dependencies if edge["work_item_id"] in keep
    )
    assert narrow.configurations == full.configurations
    assert (
        capture_assessment(registry, work_item_ids=[ids["leaf"]], projects=["other"]).work_items
        == ()
    )
    by_project = capture_assessment(registry, projects=["demo"])
    assert {row["id"] for row in by_project.work_items} == set(ids.values())


def test_assessment_components_split_independent_work(graph):
    from nro.orchestration import assessment_pool

    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=list(ids.values()))
    assert assessment_pool.components(snapshot) == sorted(
        [tuple(sorted((ids["root"], ids["leaf"]))), (ids["unrelated"],)]
    )
    restricted = assessment_pool.restrict(snapshot, {ids["unrelated"]})
    assert [row["id"] for row in restricted.work_items] == [ids["unrelated"]]
    assert restricted.dependencies == ()


def test_pooled_assessment_matches_inline_assessment(graph, monkeypatch):
    from nro.orchestration import assessment_pool

    registry, _, ids = graph
    snapshot = capture_assessment(registry, work_item_ids=list(ids.values()))
    inline = manifests.evaluate_assessment(snapshot)
    monkeypatch.setattr(assessment_pool, "MINIMUM_POOLED_WORK_ITEMS", 1)
    import functools

    from nro.site import configuration

    assessment_pool.configure(
        1,
        child_setup=functools.partial(
            _test_site_in_child,
            lab=str(configuration.LAB),
            checkout=str(configuration.CHECKOUT),
            defaults=dict(configuration.DEFAULTS),
        ),
    )
    try:
        pooled = assessment_pool.evaluate(snapshot, compiled=False, recover_public=False)
    finally:
        assessment_pool.shutdown()
    assert pooled == inline


def test_assessment_retry_reevaluates_only_changed_components(graph, monkeypatch):
    registry, _, ids = graph
    evaluate = manifests.evaluate_assessment
    evaluated = []

    def concurrent(snapshot, **options):
        report = evaluate(snapshot, **options)
        evaluated.append({row["id"] for row in snapshot.work_items})
        if len(evaluated) == 1:
            with registry.connection(write=True) as db:
                db.execute("UPDATE work_items SET current_generation=1 WHERE id=?", (ids["root"],))
        return report

    monkeypatch.setattr(manifests, "evaluate_assessment", concurrent)
    result = manifests.assess_registry(registry, work_item_ids=list(ids.values()))
    assert set(result) == set(ids.values())
    assert evaluated == [set(ids.values()), {ids["root"], ids["leaf"]}]


def _test_site_in_child(*, lab, checkout, defaults):
    # Spawned children do not inherit this process's conftest patches.
    from nro.site import configuration

    configuration.LAB = Path(lab)
    configuration.CHECKOUT = Path(checkout)
    configuration.DEFAULTS.clear()
    configuration.DEFAULTS.update(defaults)
    configuration.installation_record = _no_installation


def _no_installation():
    return {}

"""Branch recipes share real scheduler claims, execution, and cancellation."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nro.definitions.store import ConfigStore
from nro.orchestration.artifact_ownership import work_item_paths
from nro.orchestration.artifact_resolution import ArtifactCandidate
from nro.orchestration.branch_admission import admit_plan
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.branches import BranchPaths
from nro.orchestration.completion_records import completion_record
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.ownership import lineage_record_path, work_item_record_path
from nro.orchestration.registry import Registry
from nro.orchestration.source_snapshots import SourceStore
from nro.orchestration.work_item_payloads import EXECUTION_ROWS
from nro.orchestration.worker import Worker

pytestmark = pytest.mark.integration


def source_tree(tmp_path, name):
    checkout = tmp_path / name
    package = checkout / "nro"
    support = package / "orchestration"
    support.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (support / "__init__.py").write_text("")
    actual = Path(__file__).resolve().parents[1] / "nro/orchestration"
    for filename in (
        "source_launcher.py",
        "attempt_entry.py",
        "execution_context.py",
        "branches.py",
    ):
        shutil.copyfile(actual / filename, support / filename)
    (support / "runtime.py").write_text(
        'CONFIGURATION_FINGERPRINT_ENV="NRO_CONFIGURATION_FINGERPRINT"\n'
    )
    configuration = package / "configuration"
    configuration.mkdir()
    (configuration / "__init__.py").write_text("")
    (configuration / "site.py").write_text("ENVIRONMENT_KEYS={}\n")
    module = package / ("probe_" + name)
    module.mkdir()
    (module / "__init__.py").write_text("")
    (module / "__main__.py").write_text(
        "from pathlib import Path\n"
        "def main(argv, *, execution_context):\n"
        "    out = execution_context.output_path(Path(argv[0]))\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        f"    out.write_text({name!r})\n"
    )
    (checkout / "pyproject.toml").write_text('[project]\nname="nro"\nversion="0.0.dev0"\n')
    return checkout


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import nro.orchestration.branches as branches_module

    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    branches = BranchStore(registry.paths.control)
    branches.initialize()
    identities = {}
    monkeypatch.setattr(
        branches_module,
        "checkout_identity",
        lambda path: (Path(path), identities[Path(path)], "a" * 40),
    )
    site = tmp_path / "site.toml"
    site.write_text("")

    def prepare(name, *, parent="dev", demand=True):
        root = source_tree(tmp_path, name)
        for module in (tmp_path / parent / "nro").glob("probe_*"):
            shutil.copytree(module, root / "nro" / module.name)
        identities[root] = name
        branches.register(name, parent, revision=branches.read().revision, checkout=root)
        science = branches.registry(name)
        registered = science.register_workflow(ConfigStore().resolve("main"))
        paths = BranchPaths(name, registry.paths.bids_root, tmp_path / "WORK", tmp_path / "DEV")
        directory = registered.directories["anat"]
        out = (
            paths.source_project("demo")
            / "derivatives/nro/anat"
            / directory
            / "sub-01/sub-01_result.txt"
        )
        spec = WorkItemSpec.create(
            key="same-logical-key",
            module="probe_" + name,
            project="demo",
            participant="01",
            entities={},
            scope="subject",
            module_lineage_id=registered.lineages["anat"],
            config_fingerprint="test-science",
            directory_label=directory,
            runtime_config=science.runtime_config_path(registered, "anat"),
            command=(sys.executable, "-m", "nro.probe_" + name, str(out)),
            dependencies=(),
            input_paths=(),
            output_root=out.parent,
            output_prefix="sub-01",
            expected_outputs=(out,),
            resource_class="small",
            output_format="probe-v1",
        )
        plan = branches.resolve_plan(root, paths, (spec,), (spec.key,), (), validate=lambda _: True)
        source = SourceStore(tmp_path / "cache").capture(root)
        request = (
            admit_plan(
                registry,
                branches,
                root,
                plan,
                registered,
                source=source,
                site=site,
                python=Path(sys.executable),
                concurrency=1,
                partition=None,
                selectors={},
            )
            if demand
            else None
        )
        return root, paths, spec, plan, registered, source, request

    return registry, branches, site, prepare


def test_two_catalogs_share_capacity_and_complete_through_worker(setup):
    registry, branches, site, prepare = setup
    one = prepare("one")
    two = prepare("two")
    workers = [Worker(registry, resource_class="large", poll_interval=0.01) for _ in range(2)]
    for worker in workers:
        registry.register_worker(worker.worker_id, resource_class="large")
    first = registry.claim_ready_work_item(workers[0].worker_id, ("small",))
    assert first is not None
    assert registry.claim_ready_work_item(workers[1].worker_id, ("small",)) is None
    workers[0]._execute(first)
    with registry.connection() as db:
        attempt = dict(
            db.execute("SELECT * FROM attempts WHERE id=?", (first.attempt_id,)).fetchone()
        )
    assert attempt["state"] == "success", attempt["error_message"]
    second = registry.claim_ready_work_item(workers[0].worker_id, ("small",))
    assert second is not None and second.work_item_id != first.work_item_id
    workers[0]._execute(second)
    with registry.connection() as db:
        assert all(row["state"] == "success" for row in db.execute("SELECT state FROM attempts"))
    for name, prepared in (("one", one), ("two", two)):
        _, paths, spec, _, registered, *_ = prepared
        output = (
            paths.output_project("demo")
            / "derivatives/nro/anat"
            / registered.directories["anat"]
            / "sub-01/sub-01_result.txt"
        )
        assert output.read_text() == name
        assert not spec.expected_outputs[0].exists()
        row = next(row for row in registry.work_item_rows() if row["module"] == "probe_" + name)
        with registry.connection() as db:
            completion = completion_record(db, int(row["id"]))
        assert completion is not None
        assert completion["implementation"]["branch"] == name
        assert completion["implementation"]["source_digest"] == prepared[5].digest
        assert "nro.orchestration.attempt_entry" in completion["software"]["command"]
        marker = json.loads(
            lineage_record_path(
                paths.output_project("demo"), "anat", spec.directory_label
            ).read_text()
        )
        receipt = json.loads(
            work_item_record_path(
                paths.output_project("demo"),
                "anat",
                spec.directory_label,
                spec.module,
                spec.key,
            ).read_text()
        )
        assert marker["lineage_fingerprint"] == registered.lineage_fingerprints["anat"]
        assert receipt["lineage_fingerprint"] == registered.lineage_fingerprints["anat"]
        assert receipt["work_item_key"] == spec.key
        assert receipt["scientific_contract"]["project"] == "demo"
    assert first.log_path != second.log_path
    assert {row["work_item_key"] for row in registry.work_item_rows()} == {
        branches.registry(name).record.registry_id + ":same-logical-key" for name in ("one", "two")
    }
    for prepared in (one, two):
        shutil.rmtree(prepared[5].root)
    from nro.orchestration.manifests import assess_registry

    assert all(state == "fresh" for state, _ in assess_registry(registry).values())
    assert all(state == "fresh" for state, _ in assess_registry(registry, compiled=True).values())
    assert "nro.probe_one" not in sys.modules and "nro.probe_two" not in sys.modules


def test_admission_repairs_namespaced_project_rename_identity(setup):
    registry, branches, site, prepare = setup
    checkout, _paths, spec, plan, registered, source, _request = prepare("one")
    owner = branches.registry("one").record.registry_id
    stored = owner + ":" + spec.key
    wrong_logical = "wrong-logical-key"
    wrong_stored = owner + ":" + wrong_logical
    with registry.connection(write=True) as db:
        item_id = db.execute(
            "SELECT id FROM work_items WHERE work_item_key=?", (stored,)
        ).fetchone()[0]
        db.execute("UPDATE work_items SET work_item_key=? WHERE id=?", (wrong_stored, item_id))
        db.execute(
            "UPDATE work_item_execution SET logical_key=? WHERE work_item_id=?",
            (wrong_logical, item_id),
        )
        db.execute(
            "UPDATE compiled_revisions SET logical_key=? WHERE registry_id=? AND logical_key=?",
            (wrong_logical, owner, spec.key),
        )
        db.execute(
            "UPDATE branch_work_items SET logical_key=? WHERE registry_id=? AND logical_key=?",
            (wrong_logical, owner, spec.key),
        )
        db.execute(
            "INSERT INTO compiled_revisions VALUES (?,?,?,?)",
            (owner, spec.key, 2, "canonical-fingerprint"),
        )

    admit_plan(
        registry,
        branches,
        checkout,
        plan,
        registered,
        source=source,
        site=site,
        python=Path(sys.executable),
        concurrency=1,
        partition=None,
        selectors={},
    )

    with registry.connection() as db:
        assert (
            db.execute("SELECT work_item_key FROM work_items WHERE id=?", (item_id,)).fetchone()[0]
            == stored
        )
        assert (
            db.execute(
                "SELECT logical_key FROM work_item_execution WHERE work_item_id=?", (item_id,)
            ).fetchone()[0]
            == spec.key
        )
        assert (
            db.execute(
                "SELECT revision FROM compiled_revisions WHERE registry_id=? AND logical_key=?",
                (owner, spec.key),
            ).fetchone()[0]
            == 2
        )
        assert (
            db.execute(
                "SELECT 1 FROM compiled_revisions WHERE registry_id=? AND logical_key=?",
                (owner, wrong_logical),
            ).fetchone()
            is None
        )


@pytest.mark.parametrize("discard_execution", (False, True))
@pytest.mark.parametrize("missing_receipt", (False, True))
def test_branch_purge_removes_receipts_and_empty_lineage_directories(
    setup, discard_execution, missing_receipt, monkeypatch
):
    from nro.orchestration.branch_purge import purge, snapshot

    registry, _branches, _site, prepare = setup
    prepared = prepare("one")
    checkout, paths, spec, _plan, registered, *_ = prepared
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    claim = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert claim is not None
    worker._execute(claim)
    if discard_execution:
        with registry.connection(write=True) as db:
            db.execute(
                "DELETE FROM work_item_execution WHERE work_item_id=?",
                (claim.work_item_id,),
            )

    site_values = {
        "bids": str(paths.bids),
        "work": str(paths.work),
        "development": str(paths.development),
    }
    monkeypatch.setattr(
        "nro.orchestration.scheduler_service.status",
        lambda *_args, **_kwargs: pytest.fail("purge snapshot requested full status"),
    )
    view = snapshot(registry, checkout=checkout, site_values=site_values)
    row = next(item for item in view["rows"] if item["module"] == spec.module)
    scientific_view = snapshot(
        registry,
        checkout=checkout,
        site_values=site_values,
        include_scientific_inputs=True,
    )
    scientific_row = next(item for item in scientific_view["rows"] if item["module"] == spec.module)
    assert isinstance(json.loads(scientific_row["input_paths_json"]), list)
    assert "resolved_configuration_yaml" not in scientific_row
    lineage = str(scientific_row["module_lineage_id"])
    assert "markup:" in scientific_view["lineage_configurations"][lineage]
    compact_view = snapshot(
        registry,
        checkout=checkout,
        site_values=site_values,
        include_scientific_inputs=True,
        selection_only=True,
    )
    compact_row = next(item for item in compact_view["rows"] if item["module"] == spec.module)
    assert "execution_context" not in compact_row
    assert "purge_token" not in compact_row
    assert "artifact_contract_json" not in compact_row
    assert "command_json" not in compact_row
    selected_view = snapshot(
        registry,
        checkout=checkout,
        site_values=site_values,
        work_item_ids={int(row["id"])},
    )
    assert [int(item["id"]) for item in selected_view["rows"]] == [int(row["id"])]
    assert selected_view["dependencies"] == []
    participant_view = snapshot(
        registry,
        checkout=checkout,
        site_values=site_values,
        participants=[(row["project"], row["participant"])],
        selection_only=True,
    )
    assert int(row["id"]) in {int(item["id"]) for item in participant_view["rows"]}
    assert {item["participant"] for item in participant_view["rows"]} == {row["participant"]}
    other_view = snapshot(
        registry,
        checkout=checkout,
        site_values=site_values,
        participants=[(row["project"], "no-such-participant")],
    )
    assert other_view["rows"] == []
    context = ExecutionContext.from_dict(row["execution_context"])
    facade = SimpleNamespace(
        paths=SimpleNamespace(
            project=row["project"],
            control=registry.paths.control,
            project_root=context.paths.output_project(row["project"]),
        )
    )
    public, private = work_item_paths(
        row,
        registry=facade,
        work_root=context.paths.private_project(row["project"]).parent,
    )
    public = [path for path in public if path.exists() or path.is_symlink()]
    private = [path for path in private if path.exists() or path.is_symlink()]
    receipt = work_item_record_path(
        paths.output_project("demo"),
        "anat",
        registered.directories["anat"],
        spec.module,
        spec.key,
    )
    lineage = receipt.parents[3]
    assert receipt in public
    if missing_receipt:
        receipt.unlink()

    progress = []

    result = purge(
        registry,
        checkout=checkout,
        site_values=site_values,
        plan=[
            {
                "id": row["id"],
                "token": row["purge_token"],
                "public": list(map(str, public)),
                "private": list(map(str, private)),
            }
        ],
        logs_only=False,
        dry_run=False,
        progress=lambda phase, completed, total: progress.append((phase, completed, total)),
    )

    assert all(0 <= completed <= total for _phase, completed, total in progress)
    assert result["scheduler_records"] == 1
    assert not receipt.exists()
    assert not lineage.exists()


@pytest.mark.parametrize("conflict", (False, True))
def test_promotion_checks_current_target_contract_and_retains_producer(
    setup, conflict, monkeypatch
):
    from nro.orchestration.manifests import assess_registry
    from nro.orchestration.promotion import preview, publish

    registry, branches, site, prepare = setup
    parent = prepare("parent")
    child = prepare("child", parent="parent", demand=False)
    root, paths, _, _, registered, source, _ = child
    spec = parent[2].evolve(
        module_lineage_id=registered.lineages["anat"],
        runtime_config=branches.registry("child").runtime_config_path(registered, "anat"),
    )
    plan = branches.resolve_plan(root, paths, (spec,), (spec.key,), (), validate=lambda _: True)
    admit_plan(
        registry,
        branches,
        root,
        plan,
        registered,
        source=source,
        site=site,
        python=Path(sys.executable),
        concurrency=1,
        partition=None,
        selectors={},
    )
    with registry.connection(write=True) as db:
        db.execute("UPDATE requests SET state='registered' WHERE id=?", (parent[-1],))
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    claimed = registry.claim_ready_work_item(worker.worker_id, ("small",))
    worker._execute(claimed)
    parent_directory = parent[4].directories["anat"]
    output = (
        parent[1].output_project("demo")
        / "derivatives/nro/anat"
        / parent_directory
        / "sub-01/sub-01_result.txt"
    )
    if conflict:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("incompatible target")
        with registry.connection(write=True) as db:
            target_id = db.execute(
                "SELECT work_item_id FROM request_artifacts WHERE request_id=?", (parent[-1],)
            ).fetchone()[0]
            row = db.execute("SELECT * FROM work_items WHERE id=?", (target_id,)).fetchone()
            db.execute(
                """INSERT INTO completions
                       SELECT ?,NULL,?,?,?,?,?,c.config_id,c.config_fingerprint,
                              c.lineage_fingerprint,c.resolved_yaml,?,?
                       FROM module_lineages c WHERE c.id=?""",
                (
                    target_id,
                    1,
                    "2026-01-01T00:00:00+00:00",
                    row["revision_fingerprint"],
                    "{}",
                    "invalid",
                    "{}",
                    "[]",
                    row["module_lineage_id"],
                ),
            )
    report = preview(
        registry,
        checkout=parent[0],
        source="child",
        requests=[parent[-1]],
        pr="test#1",
        attest=True,
    )
    assert report["items"][0]["action"] == ("replace" if conflict else "copy")
    if conflict:
        with pytest.raises(ValueError, match="--replace"):
            publish(registry, checkout=parent[0], report=report, replace=False, attest=True)
        assert output.read_text() == "incompatible target"
        import nro.orchestration.promotion as promotion

        replace = promotion.os.replace
        failed = False

        def interrupt(source, destination):
            nonlocal failed
            if not failed and ".nro-promotion-" in str(source) and ".rollback" not in str(source):
                failed = True
                raise OSError("interrupted publication")
            return replace(source, destination)

        monkeypatch.setattr(promotion.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            publish(registry, checkout=parent[0], report=report, replace=True, attest=True)
        assert output.read_text() == "incompatible target"
        monkeypatch.setattr(promotion.os, "replace", replace)
    else:
        import nro.orchestration.ownership as ownership

        write = ownership.write_work_item_ownership
        failed = False

        def interrupt_ownership(*args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                raise OSError("interrupted ownership publication")
            return write(*args, **kwargs)

        monkeypatch.setattr(ownership, "write_work_item_ownership", interrupt_ownership)
        with pytest.raises(OSError, match="interrupted ownership publication"):
            publish(registry, checkout=parent[0], report=report, replace=False, attest=True)
        monkeypatch.setattr(ownership, "write_work_item_ownership", write)
    result = publish(registry, checkout=parent[0], report=report, replace=conflict, attest=True)
    assert result["promoted"] == 1
    assert (
        paths.output_project("demo")
        / "derivatives/nro/anat"
        / parent_directory
        / "sub-01/sub-01_result.txt"
    ).read_text() == "parent"
    output = (
        parent[1].output_project("demo")
        / "derivatives/nro/anat"
        / parent_directory
        / "sub-01/sub-01_result.txt"
    )
    assert output.read_text() == "parent"
    assess_registry(registry, compiled=True)
    report = preview(
        registry,
        checkout=parent[0],
        source="child",
        requests=[parent[-1]],
        pr="test#1",
        attest=True,
    )
    assert report["items"][0]["action"] == "keep"
    assert (
        publish(registry, checkout=parent[0], report=report, replace=False, attest=True)["promoted"]
        == 0
    )
    row = next(row for row in registry.work_item_rows() if row["output_root"] == str(output.parent))
    with registry.connection() as db:
        completion = completion_record(db, int(row["id"]))
    assert completion is not None
    provenance = completion["implementation"]
    assert provenance["branch"] == "child"
    assert provenance["promotion"]["to_branch"] == "parent"
    with pytest.raises(ValueError, match="attestation"):
        preview(
            registry,
            checkout=parent[0],
            source="child",
            requests=[parent[-1]],
            pr="test#1",
            attest=False,
        )


def test_promotion_rollback_recovers_renames_at_journal_boundaries(tmp_path):
    from nro.orchestration.promotion import _rollback_publication

    introduced = tmp_path / "introduced"
    introduced.write_text("new")
    moved_source = tmp_path / "stage" / "introduced"
    _rollback_publication(
        {
            "publication": [
                {
                    "destination": str(introduced),
                    "backup": str(tmp_path / "unused"),
                    "source": str(moved_source),
                    "had_destination": False,
                    "state": "prepared",
                }
            ]
        }
    )
    assert not introduced.exists()

    destination = tmp_path / "replaced"
    destination.write_text("new")
    backup = tmp_path / "stage" / ".rollback" / "replaced"
    backup.parent.mkdir(parents=True)
    backup.write_text("old")
    _rollback_publication(
        {
            "publication": [
                {
                    "destination": str(destination),
                    "backup": str(backup),
                    "source": str(tmp_path / "stage" / "replaced"),
                    "had_destination": True,
                    "state": "prepared",
                }
            ]
        }
    )
    assert destination.read_text() == "old"
    assert not backup.exists()


def test_retirement_immediately_cancels_owned_attempts(setup):
    from nro.orchestration.branch_operations import update

    registry, branches, _, prepare = setup
    prepared = prepare("retiring")
    checkout, request = prepared[0], prepared[-1]
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    claim = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert claim is not None
    result = update(
        registry,
        checkout=checkout,
        branch="retiring",
        action="retire",
        revision=branches.read().revision,
    )
    assert result["retired"]
    assert result["cancelled_attempts"] == 1
    assert registry.attempt_cancel_requested(claim.attempt_id)
    with registry.connection() as db:
        assert (
            db.execute("SELECT state FROM requests WHERE id=?", (request,)).fetchone()[0]
            == "cancelled"
        )


@pytest.mark.parametrize("legacy_plan", [False, True])
def test_inherited_read_has_no_parent_demand_and_cancels_on_parent_change(setup, legacy_plan):
    from nro.orchestration import dependency_state
    from nro.orchestration.completion import record_completion

    registry, branches, site, prepare = setup
    _, _, producer, producer_plan, *_ = prepare("parent")
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    built = registry.claim_ready_work_item(worker.worker_id, ("small",))
    worker._execute(built)
    registry.reconcile_requests()
    original = next(row for row in registry.work_item_rows() if row["id"] == built.work_item_id)
    checkout, paths, base, _, registered, source, _ = prepare(
        "child", parent="parent", demand=False
    )
    output = base.output_root / "child" / "sub-01_child.txt"
    consumer = base.evolve(
        key="consumer",
        dependencies=(producer.key,),
        input_paths=producer.expected_outputs,
        output_root=output.parent,
        expected_outputs=(output,),
        command=(sys.executable, "-m", "nro.probe_child", str(output)),
    )
    candidate = ArtifactCandidate(
        "parent",
        producer.key,
        producer_plan.work_items[0].contract,
        original["current_generation"],
        Path(original["output_root"]),
        {},
    )
    requested_parent = producer.evolve(
        runtime_config=base.runtime_config, module_lineage_id=base.module_lineage_id
    )
    plan = branches.resolve_plan(
        checkout,
        paths,
        (requested_parent, consumer),
        (consumer.key,),
        (candidate,),
        validate=lambda _: True,
    )
    assert tuple(item.spec.key for item in plan.work) == ("consumer",)
    request = admit_plan(
        registry,
        branches,
        checkout,
        plan,
        registered,
        source=source,
        site=site,
        python=Path(sys.executable),
        concurrency=1,
        partition=None,
        selectors={},
    )
    with registry.connection() as db:
        assert [
            row[0]
            for row in db.execute(
                "SELECT work_item_id FROM request_work_items WHERE request_id=?", (request,)
            )
        ] != [built.work_item_id]
        assert not db.execute(
            "SELECT 1 FROM request_work_items WHERE request_id=? AND work_item_id=?",
            (request, built.work_item_id),
        ).fetchone()
    assert (
        next(row for row in registry.work_item_rows() if row["id"] == built.work_item_id)
        == original
    )
    claim = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert claim is not None and claim.work_item_id != built.work_item_id
    with registry.connection() as db:
        assert (
            db.execute(
                "SELECT generation FROM attempt_dependencies WHERE attempt_id=? AND upstream_work_item_id=?",
                (claim.attempt_id, built.work_item_id),
            ).fetchone()[0]
            == original["current_generation"]
        )
        context = json.loads(
            db.execute(
                "SELECT context_json FROM attempt_execution WHERE attempt_id=?", (claim.attempt_id,)
            ).fetchone()[0]
        )
        assert context["inputs"][0]["generation"] == original["current_generation"]
    with registry.connection(write=True) as db:
        db.execute("UPDATE work_items SET artifact_state='stale' WHERE id=?", (built.work_item_id,))
    registry.cancel_attempts_with_stale_upstreams()
    assert registry.attempt_cancel_requested(claim.attempt_id)
    with pytest.raises(dependency_state.AttemptInvalidated):
        record_completion(
            registry,
            work_item_id=claim.work_item_id,
            attempt_id=claim.attempt_id,
            outputs=(
                paths.output_project("demo") / output.relative_to(paths.source_project("demo")),
            ),
        )
    from nro.orchestration.branch_reconciliation import reconcile_branch_requests

    if legacy_plan:
        # A plan admitted before schema 30 cites the parent by fingerprint.
        from nro.orchestration.request_plans import decode_plan, encode_plan

        with registry.connection(write=True) as db:
            stored = decode_plan(
                db.execute(
                    "SELECT payload_json FROM request_plans WHERE request_id=?", (request,)
                ).fetchone()[0]
            )
            for contract in stored["contracts"].values():
                contract["dependencies"] = ["d" * 64 for _ in contract["dependencies"]]
                for entry in contract["inputs"]:
                    if "artifact" in entry:
                        entry["artifact"] = "d" * 64
            db.execute(
                "UPDATE request_plans SET payload_json=? WHERE request_id=?",
                (encode_plan(stored), request),
            )
    assert reconcile_branch_requests(registry) == 1
    with registry.connection() as db:
        recorded = json.loads(
            db.execute(
                "SELECT scientific_contract_json FROM work_item_execution_payloads "
                "WHERE work_item_id=?",
                (claim.work_item_id,),
            ).fetchone()[0]
        )
    assert recorded["dependencies"] == [producer.key]
    registry.finish_attempt(claim.attempt_id, state="cancelled")
    local_parent = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert local_parent is not None and local_parent.work_item_id != built.work_item_id
    assert str(paths.output_project("demo")) in str(local_parent.output_root)
    worker._execute(local_parent)
    local_consumer = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert local_consumer.work_item_id == claim.work_item_id
    worker._execute(local_consumer)
    with registry.connection() as db:
        assert (
            db.execute(
                "SELECT state FROM attempts WHERE id=?", (local_consumer.attempt_id,)
            ).fetchone()[0]
            == "success"
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM attempts WHERE work_item_id=?", (built.work_item_id,)
            ).fetchone()[0]
            == 1
        )
    assert reconcile_branch_requests(registry) == 0


def test_equivalent_demand_updates_next_recipe_without_rewriting_attempt(setup, tmp_path):
    registry, branches, site, prepare = setup
    checkout, _, _, plan, registered, source, _ = prepare("one")
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    attempt = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert attempt is not None
    with registry.connection() as db:
        previous = dict(db.execute(EXECUTION_ROWS).fetchone())
        command = db.execute("SELECT command_json FROM work_item_payloads").fetchone()[0]
        captured_attempt = dict(
            db.execute(
                "SELECT * FROM attempt_execution WHERE attempt_id=?", (attempt.attempt_id,)
            ).fetchone()
        )
    (checkout / "nro/__init__.py").write_text("RUNTIME_CHANGE = True\n")
    changed = SourceStore(tmp_path / "cache").capture(checkout)
    assert changed.digest != source.digest
    admit_plan(
        registry,
        branches,
        checkout,
        plan,
        registered,
        source=changed,
        site=site,
        python=Path(sys.executable),
        concurrency=1,
        partition=None,
        selectors={},
    )
    with registry.connection() as db:
        current = dict(db.execute(EXECUTION_ROWS).fetchone())
        current_command = db.execute("SELECT command_json FROM work_item_payloads").fetchone()[0]
        assert current != previous
        assert json.loads(current["provenance_json"])["source_digest"] == changed.digest
        assert current_command != command
        assert json.loads(current_command)[2] == changed.digest
        assert (
            dict(
                db.execute(
                    "SELECT * FROM attempt_execution WHERE attempt_id=?", (attempt.attempt_id,)
                ).fetchone()
            )
            == captured_attempt
        )


def test_detached_service_rejects_late_science_without_opening_branch_code(setup, monkeypatch):
    from nro.orchestration import branch_planning, branch_reconciliation, scheduler_service
    from nro.orchestration.branch_registry import BranchRegistry
    from nro.orchestration.scheduler_service import admit

    registry, branches, site, prepare = setup
    checkout, paths, spec, plan, registered, source, request_id = prepare("one")
    from nro.orchestration.request_plans import decode_plan

    with registry.connection() as db:
        payload = decode_plan(
            db.execute(
                "SELECT payload_json FROM request_plans WHERE request_id=?", (request_id,)
            ).fetchone()[0]
        )
    payload["revisions"] = {spec.key: 2}
    from nro.site.configuration import settings

    values = {
        **settings()[0],
        **{key: str(getattr(paths, key)) for key in ("bids", "work", "development")},
    }
    monkeypatch.setattr(
        BranchRegistry,
        "work_items",
        lambda *args: pytest.fail("Central service read branch science"),
    )
    monkeypatch.setattr(
        scheduler_service,
        "scientific_contracts",
        lambda *_args: pytest.fail("Central service recompiled submitted contracts"),
    )
    monkeypatch.setattr(
        branch_planning,
        "scientific_contracts",
        lambda *_args: pytest.fail("Central plan recompiled submitted contracts"),
    )
    monkeypatch.setattr(
        branch_reconciliation,
        "scientific_contracts",
        lambda *_args: pytest.fail("Central candidate lookup recompiled stored contracts"),
    )
    request_id = admit(registry, payload, checkout=checkout, site_values=values)
    assert request_id
    payload["site_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="site definitions differ"):
        admit(registry, payload, checkout=checkout, site_values=values)
    payload["site_fingerprint"] = scheduler_service.protected_site_fingerprint(
        Path(values["definitions"])
    )
    payload["revisions"][spec.key] = 1
    with pytest.raises(ValueError, match="newer scientific request"):
        admit(registry, payload, checkout=checkout, site_values=values)
    payload["revisions"][spec.key] = 2
    payload["contracts"][spec.key]["processing"] = {"changed": True}
    with pytest.raises(ValueError, match="newer scientific request"):
        admit(registry, payload, checkout=checkout, site_values=values)
    with registry.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM request_plans").fetchone()[0] == 2


def test_terminal_request_plan_discards_reconciliation_recipe(setup):
    from nro.orchestration.request_plans import compact_terminal_plans, decode_plan

    registry, _branches, _site, prepare = setup
    *_prepared, request_id = prepare("one")
    with registry.connection(write=True) as db:
        payload = decode_plan(
            db.execute(
                "SELECT payload_json FROM request_plans WHERE request_id=?", (request_id,)
            ).fetchone()[0]
        )
        assert payload["specifications"]
        terminals = payload["terminals"]
        db.execute("UPDATE requests SET state='satisfied' WHERE id=?", (request_id,))
        assert compact_terminal_plans(db) == 1
        compact = decode_plan(
            db.execute(
                "SELECT payload_json FROM request_plans WHERE request_id=?", (request_id,)
            ).fetchone()[0]
        )
        assert compact == {"terminals": terminals}
        assert compact_terminal_plans(db) == 0


def test_central_status_and_stop_are_branch_scoped(setup, monkeypatch):
    from nro.orchestration.scheduler_service import status, stop

    registry, branches, site, prepare = setup
    one = prepare("one")
    two = prepare("two")
    first = status(registry, checkout=one[0], mode="cached")
    second = status(registry, checkout=two[0], mode="preview")
    assert len(first["visible_ids"]) == len(second["visible_ids"]) == 1
    assert set(first["visible_ids"]).isdisjoint(second["visible_ids"])
    assert [row["id"] for row in first["rows"]] == first["visible_ids"]
    assert [row["id"] for row in second["rows"]] == second["visible_ids"]
    assert first["rows"][0]["resume_workflow_ids"] == "main"
    assert second["rows"][0]["resume_workflow_ids"] == "main"
    with registry.connection(write=True) as db:
        db.execute("DELETE FROM request_artifacts WHERE request_id=?", (one[-1],))
    repaired_view = status(registry, checkout=one[0], mode="cached")
    assert repaired_view["rows"][0]["workflow_ids"] == "main"
    from nro.orchestration import manifests

    assessments = []
    visible_one = tuple(first["visible_ids"])
    assess_registry = manifests.assess_registry

    def observe_assessment(*args, **kwargs):
        assessments.append(kwargs)
        return assess_registry(*args, **kwargs)

    monkeypatch.setattr(manifests, "assess_registry", observe_assessment)
    status(registry, checkout=one[0], mode="verify")
    assert assessments == [
        {
            "work_item_ids": set(visible_one),
            "compiled": False,
            "recover_public": True,
        }
    ]
    assessments.clear()
    status(
        registry,
        checkout=one[0],
        mode="verify",
        work_item_ids=[*visible_one, *second["visible_ids"]],
    )
    status(registry, checkout=one[0], mode="verify", work_item_ids=[])
    assert [call["work_item_ids"] for call in assessments] == [set(visible_one), set()]
    result = stop(registry, checkout=one[0], selection={"force": True})
    assert result["requests"] == 1
    with registry.connection() as db:
        assert (
            db.execute("SELECT state FROM requests WHERE id=?", (one[-1],)).fetchone()[0]
            == "stopped"
        )
        assert (
            db.execute("SELECT state FROM requests WHERE id=?", (two[-1],)).fetchone()[0]
            == "active"
        )


def test_work_only_purge_keeps_public_outputs_records_and_state(setup):
    from nro.orchestration.branch_purge import purge, snapshot

    registry, _branches, _site, prepare = setup
    checkout, paths, spec, _plan, _registered, *_ = prepare("one")
    worker = Worker(registry, resource_class="large", poll_interval=0.01)
    registry.register_worker(worker.worker_id, resource_class="large")
    claim = registry.claim_ready_work_item(worker.worker_id, ("small",))
    assert claim is not None
    worker._execute(claim)
    site_values = {
        "bids": str(paths.bids),
        "work": str(paths.work),
        "development": str(paths.development),
    }
    row = next(
        item
        for item in snapshot(registry, checkout=checkout, site_values=site_values)["rows"]
        if item["module"] == spec.module
    )
    context = ExecutionContext.from_dict(row["execution_context"])
    facade = SimpleNamespace(
        paths=SimpleNamespace(
            project=row["project"],
            control=registry.paths.control,
            project_root=context.paths.output_project(row["project"]),
        )
    )
    public, private = work_item_paths(
        row,
        registry=facade,
        work_root=context.paths.private_project(row["project"]).parent,
    )
    public = [path for path in public if path.exists()]
    private = [
        context.paths.private_project(row["project"]) / "derivatives" / "nro" / "scratch-item"
    ]
    scratch = private[0] / "scratch.txt"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.write_text("intermediate")
    with registry.connection() as db:
        state = db.execute(
            "SELECT artifact_state FROM work_items WHERE id=?", (row["id"],)
        ).fetchone()[0]

    item = {
        "id": row["id"],
        "token": row["purge_token"],
        "public": [],
        "private": [str(private[0])],
    }
    with pytest.raises(ValueError, match="public"):
        purge(
            registry,
            checkout=checkout,
            site_values=site_values,
            plan=[{**item, "public": list(map(str, public))}],
            logs_only=False,
            dry_run=False,
            work_only=True,
        )
    result = purge(
        registry,
        checkout=checkout,
        site_values=site_values,
        plan=[item],
        logs_only=False,
        dry_run=False,
        work_only=True,
    )

    assert result["work_paths"] == 1
    assert not private[0].exists()
    assert public and all(path.exists() for path in public)
    with registry.connection() as db:
        after = db.execute(
            "SELECT artifact_state FROM work_items WHERE id=?", (row["id"],)
        ).fetchone()
    assert after is not None and after[0] == state

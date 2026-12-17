"""Scientific contracts cite parents by work-item identity, not by contract fingerprint."""

from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from pathlib import Path

import pytest

from nro.definitions.store import fingerprint
from nro.orchestration.artifact_resolution import (
    ArtifactCandidate,
    has_legacy_citations,
    parent_citation,
    requested_closures,
    scientific_contract_fingerprint,
    scientific_contracts,
    select_artifact,
)
from nro.orchestration.branches import BranchRecord, BranchTopology
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.migrations.citations import Consumer, Parent, convert

PARENT = "clean:" + "a" * 64
CHILD = "dynconn:" + "b" * 64


def _graph(root: Path, *, prefix: str = "", processing: dict | None = None, config="same"):
    from nro.orchestration.catalog import module_descriptor

    common = dict(
        project="demo",
        participant="01",
        entities={},
        scope="subject",
        module_lineage_id=1,
        directory_label="main",
        runtime_config=root / "runtime.yml",
        command=("example",),
        resource_class="small",
        output_format="example-v1",
    )
    parent = WorkItemSpec.create(
        key=prefix + PARENT,
        module="clean",
        config_fingerprint=config,
        dependencies=(),
        input_paths=(Path("/shared/raw.nii"),),
        output_root=root / "parent",
        output_prefix="sub-01",
        expected_outputs=(root / "parent/sub-01_result.nii",),
        processing=processing
        if processing is not None
        else module_descriptor("clean").processing_contract(),
        **common,
    )
    child = WorkItemSpec.create(
        key=prefix + CHILD,
        module="child",
        config_fingerprint="same",
        dependencies=(parent.key,),
        input_paths=parent.expected_outputs,
        output_root=root / "child",
        output_prefix="sub-01",
        expected_outputs=(root / "child/sub-01_result.nii",),
        **common,
    )
    return parent, child


def _legacy_clean_processing() -> dict:
    """Return the clean processing contract before its December 2026 sidecar fields."""
    from nro.modules.clean.contract import clean_output_contract
    from nro.orchestration.catalog import module_descriptor

    # Contracts recorded before 0.73.0 carried the full manifest field schemas.
    legacy = {
        **deepcopy(module_descriptor("clean").processing_contract()),
        "output_metadata": clean_output_contract(),
    }
    for name in ("Cleaning.NuisanceColumns", "Cleaning.TemporalMaskColumns"):
        del legacy["output_metadata"]["sidecar_fields"][name]
    return legacy


def test_contracts_cite_parents_by_logical_key(tmp_path: Path) -> None:
    contracts = scientific_contracts(_graph(tmp_path))
    assert contracts[CHILD]["dependencies"] == [PARENT]
    assert contracts[CHILD]["inputs"] == [{"artifact": PARENT, "member": "sub-01_result.nii"}]
    # A development registry prefix is storage identity, not part of the citation.
    developed = scientific_contracts(_graph(tmp_path, prefix="0123abcd:"))
    assert developed["0123abcd:" + CHILD] == contracts[CHILD]
    assert parent_citation("0123abcd:" + PARENT) == PARENT
    assert not has_legacy_citations(contracts)


def test_compatible_parent_canonicalization_does_not_change_its_consumers(tmp_path: Path) -> None:
    """Regression: a parent recorded in an older compatible form must not invalidate consumers.

    Before identity citations, the child cited a hash of the parent's contract.
    A release that changed the parent's canonical form changed that hash, and
    admission then invalidated every consumer although nothing had changed.
    """
    old = scientific_contracts(_graph(tmp_path, processing=_legacy_clean_processing()))
    new = scientific_contracts(_graph(tmp_path))
    assert fingerprint(old[PARENT]) != fingerprint(new[PARENT])
    assert scientific_contract_fingerprint(old[PARENT]) == scientific_contract_fingerprint(
        new[PARENT]
    )
    # Admission compares the consumer's own contract fingerprint.
    assert scientific_contract_fingerprint(old[CHILD]) == scientific_contract_fingerprint(
        new[CHILD]
    )
    assert requested_closures(old) == requested_closures(new)


@pytest.mark.parametrize("change", ["config", "processing", "source"])
def test_a_scientific_parent_change_changes_the_parent_and_the_ancestry(
    tmp_path: Path, change: str
) -> None:
    before = scientific_contracts(_graph(tmp_path))
    if change == "config":
        after = scientific_contracts(_graph(tmp_path, config="changed"))
    elif change == "processing":
        after = scientific_contracts(_graph(tmp_path, processing={"algorithm": "different"}))
    else:
        parent, child = _graph(tmp_path)
        after = scientific_contracts(
            (parent.evolve(input_paths=(Path("/shared/other.nii"),)), child)
        )
    # The parent's own contract changes, so admission invalidates it and,
    # through the dependency edges, every consumer.
    assert scientific_contract_fingerprint(after[PARENT]) != scientific_contract_fingerprint(
        before[PARENT]
    )
    # The consumer's own contract does not, but its ancestry does, so it is
    # never reused across branches in place of a consumer of the old parent.
    assert after[CHILD] == before[CHILD]
    assert requested_closures(after)[CHILD] != requested_closures(before)[CHILD]


def test_selection_requires_an_equivalent_ancestry(tmp_path: Path) -> None:
    topology = BranchTopology.reserved().register(BranchRecord("feature", "dev"))
    main = scientific_contracts(_graph(tmp_path))
    closures = requested_closures(main)
    candidate = ArtifactCandidate(
        "main", CHILD, main[CHILD], 1, tmp_path / "child", {}, closures[CHILD]
    )
    selected = select_artifact(
        topology,
        "feature",
        main[CHILD],
        [candidate],
        validate=lambda _: True,
        expected=closures[CHILD],
    )
    assert selected == candidate
    # The feature branch changed the parent's configuration but not its key.
    feature = scientific_contracts(_graph(tmp_path, config="changed"))
    assert feature[CHILD] == main[CHILD]
    assert (
        select_artifact(
            topology,
            "feature",
            feature[CHILD],
            [candidate],
            validate=lambda _: True,
            expected=requested_closures(feature)[CHILD],
        )
        is None
    )
    # Without an ancestry fingerprint, a consumer never matches.
    assert (
        select_artifact(topology, "feature", main[CHILD], [candidate], validate=lambda _: True)
        is None
    )


def _legacy_pair(tmp_path: Path):
    """Return a parent contract and a child contract citing it by raw fingerprint."""
    contracts = scientific_contracts(_graph(tmp_path, processing=_legacy_clean_processing()))
    parent = contracts[PARENT]
    child = deepcopy(contracts[CHILD])
    child["dependencies"] = [fingerprint(parent)]
    child["inputs"] = [{**child["inputs"][0], "artifact": fingerprint(parent)}]
    return parent, child, contracts[CHILD]


def test_conversion_accepts_only_citations_that_identify_the_parent(tmp_path: Path) -> None:
    parent, legacy, expected = _legacy_pair(tmp_path)

    def state(*, recorded=True, fresh=True, generation=3):
        return {
            1: Parent(
                key=PARENT,
                recorded={fingerprint(parent)} if recorded else set(),
                fresh=fresh,
                generation=generation,
                artifact_fingerprint="parent-artifact",
                prefix="sub-01",
            )
        }

    def child(*, required=3, source="parent-artifact"):
        return Consumer(legacy, (1,), required={1: required}, sources={1: source})

    # The citation equals the fingerprint of the parent's recorded contract.
    assert convert(child(required=1, source="older"), state(fresh=False)) == (expected, None)
    # The parent was re-recorded, but the child read its current generation.
    assert convert(child(source="older"), state(recorded=False)) == (expected, None)
    # The child recorded reading the parent's current artifact fingerprint.
    assert convert(child(required=1), state(recorded=False)) == (expected, None)
    # The parent changed after the child read it, or is no longer fresh.
    for consumer, parents in (
        (child(required=1, source="older"), state(recorded=False)),
        (child(), state(recorded=False, fresh=False)),
    ):
        assert convert(consumer, parents) == (None, "a parent changed after this work item read it")
    # A converted contract is left as it is.
    assert convert(Consumer(expected, (1,)), state()) == (expected, None)
    # Citations that do not match the recorded edges are left alone.
    assert convert(Consumer(legacy, ()), state())[1] == "its citations do not match its parents"


def _registry(path: Path, parent: dict, child: dict, *, parent_state="fresh") -> None:
    from nro.orchestration.registry_schema import SCHEMA

    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA.application_id}")
        database.executescript(SCHEMA.sql(version=29))
        database.execute("PRAGMA user_version=29")
        database.execute("INSERT INTO metadata VALUES ('schema_version','29')")
        database.execute(
            "INSERT INTO module_lineages VALUES (1,'clean','main','c','l','{}','main','t')"
        )
        for work_item_id, key, state, generation, contract in (
            (1, PARENT, parent_state, 3, parent),
            (2, CHILD, "fresh", 2, child),
            (3, "dynconn:" + "c" * 64, "stale", 1, child),
        ):
            database.execute(
                """INSERT INTO work_items VALUES (?,?,?,1,'demo','01','{}','subject',?,NULL,?,
                   'small',32,256,'r',?,'runtime.yml','/out','sub-01','[]','t','t')""",
                (
                    work_item_id,
                    key,
                    key.split(":")[0],
                    state,
                    generation,
                    f"artifact-{work_item_id}",
                ),
            )
            database.execute(
                "INSERT INTO work_item_execution VALUES (?,'main','main-registry',?)",
                (work_item_id, key),
            )
            read = "artifact-1" if work_item_id == 2 else "older-artifact"
            sources = [{"id": 1, "contract": read, "inherited": False}]
            database.execute(
                "INSERT INTO work_item_execution_payloads VALUES (?,'{}',?,'{}',?)",
                (
                    work_item_id,
                    json.dumps(sources if work_item_id > 1 else []),
                    json.dumps(contract),
                ),
            )
            database.execute(
                "INSERT INTO branch_work_items VALUES ('main-registry',?,?,?)",
                (key, work_item_id, json.dumps(contract)),
            )
        database.execute("INSERT INTO work_item_dependencies VALUES (2,1,'input',3)")
        database.execute("INSERT INTO work_item_dependencies VALUES (3,1,'input',1)")


def test_schema_30_converts_identified_citations_and_retains_the_old_form(tmp_path: Path) -> None:
    from nro.orchestration.migrations import migrate_database
    from nro.orchestration.registry_schema import SCHEMA

    parent, legacy, expected = _legacy_pair(tmp_path)
    # Both consumers cite a fingerprint that the parent's recorded form no
    # longer has. Item 2 read the parent's current generation; item 3 read an
    # earlier one and is stale.
    stored_parent = {**parent, "contract_schema": 99}
    path = tmp_path / "registry.sqlite3"
    _registry(path, stored_parent, legacy)
    with sqlite3.connect(path) as database:
        before = database.execute(
            "SELECT id,artifact_state,current_generation FROM work_items ORDER BY id"
        ).fetchall()

    assert migrate_database(path, SCHEMA) is not None

    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == SCHEMA.version
        assert SCHEMA.signature(database) == SCHEMA.signature(SCHEMA.build())
        assert (
            database.execute(
                "SELECT id,artifact_state,current_generation FROM work_items ORDER BY id"
            ).fetchall()
            == before
        )
        execution = dict(
            database.execute(
                "SELECT work_item_id,scientific_contract_json FROM work_item_execution_payloads"
            ).fetchall()
        )
        branch = dict(
            database.execute(
                "SELECT work_item_id,scientific_contract_json FROM branch_work_items"
            ).fetchall()
        )
        assert json.loads(execution[2]) == expected == json.loads(branch[2])
        assert json.loads(execution[3]) == legacy == json.loads(branch[3])
        assert json.loads(execution[1]) == stored_parent
        assert database.execute(
            "SELECT work_item_id,contract_json FROM retired_parent_citations"
        ).fetchall() == [(2, json.dumps(legacy))]
        assert database.execute("PRAGMA foreign_key_check").fetchall() == []


def test_receipt_hotfix_converts_receipts_that_match_a_retired_form(tmp_path: Path) -> None:
    from nro.orchestration.hotfixes.v0670_identity_parent_receipts import _Item, plan_receipts
    from nro.orchestration.ownership import ownership_record_fingerprint

    _parent, legacy, expected = _legacy_pair(tmp_path)
    lineage = tmp_path / "derivatives/nro/child/main-x"
    (lineage / ".nro").mkdir(parents=True)
    (lineage / ".nro/lineage.json").write_text("{}")
    receipt_path = lineage / ".nro/work_items/child/abc.json"
    receipt_path.parent.mkdir(parents=True)

    def write(contract):
        receipt = {"owner": "nro", "scientific_contract": contract, "recorded_at": "then"}
        receipt["record_fingerprint"] = ownership_record_fingerprint(receipt)
        receipt_path.write_text(json.dumps(receipt))

    items = {
        2: _Item(
            contract=expected,
            retired=[legacy],
            module="child",
            receipt_key="child:abc",
            output_root=lineage / "sub-01",
        )
    }
    write(legacy)
    receipts, outcomes, settled = plan_receipts(items)
    assert outcomes == {"rewritten": 1} and settled == {2}
    work_item_id, planned_from, updated = receipts[receipt_path]
    assert work_item_id == 2 and planned_from == receipt_path.read_text()
    assert updated["scientific_contract"]["dependencies"] == expected["dependencies"]
    assert updated["scientific_contract"]["inputs"] == expected["inputs"]
    assert updated["record_fingerprint"] == ownership_record_fingerprint(updated)
    # A rerun after the receipt was written finds it current.
    write(updated["scientific_contract"])
    assert plan_receipts(items) == ({}, {"current": 1}, {2})
    # A receipt citing anything else is left alone and keeps its retired form.
    write({**legacy, "dependencies": ["f" * 64]})
    assert plan_receipts(items) == ({}, {"unmatched": 1}, set())
    receipt_path.write_text("{not json")
    assert plan_receipts(items) == ({}, {"unreadable": 1}, set())
    # A lineage root without the receipt means the work item never wrote one.
    receipt_path.unlink()
    assert plan_receipts(items) == ({}, {"missing": 1}, {2})
    # Without a lineage root the receipt location is unknown; keep the retired forms.
    items[2].output_root = tmp_path / "elsewhere/sub-01"
    assert plan_receipts(items) == ({}, {"no lineage root": 1}, set())


def test_receipt_writes_skip_active_work_and_receipts_changed_since_planning(
    tmp_path: Path,
) -> None:
    from collections import Counter

    from nro.orchestration.hotfixes.v0670_identity_parent_receipts import write_receipts

    database = sqlite3.connect(":memory:")
    database.execute("CREATE TABLE attempts (id INTEGER, work_item_id INTEGER, state TEXT)")
    database.execute("INSERT INTO attempts VALUES (1, 2, 'running'), (2, 3, 'success')")
    paths = {work_item_id: tmp_path / f"{work_item_id}.json" for work_item_id in (2, 3, 4)}
    for path in paths.values():
        path.write_text("old")
    receipts = {
        path: (work_item_id, "old", {"work_item": work_item_id})
        for work_item_id, path in paths.items()
    }
    # A completion rewrote receipt 4 after the hotfix planned it.
    paths[4].write_text("newer")
    outcomes, settled = Counter(rewritten=3), {2, 3, 4}
    write_receipts(database, receipts, outcomes, settled)
    assert outcomes == {
        "rewritten": 1,
        "an attempt is active": 1,
        "changed during the hotfix": 1,
    }
    assert settled == {3}
    assert json.loads(paths[3].read_text()) == {"work_item": 3}
    assert paths[2].read_text() == "old" and paths[4].read_text() == "newer"


GRAND, MIDDLE, LEAF = ("g:" + "1" * 64, "m:" + "2" * 64, "l:" + "3" * 64)


def _chain(root: Path, *, middle_config: str = "same") -> tuple[WorkItemSpec, ...]:
    common = dict(
        project="demo",
        participant="01",
        entities={},
        scope="subject",
        module_lineage_id=1,
        directory_label="main",
        runtime_config=root / "runtime.yml",
        command=("example",),
        resource_class="small",
        output_format="example-v1",
    )
    specs = []
    parent = None
    for key, config in ((GRAND, "same"), (MIDDLE, middle_config), (LEAF, "same")):
        name = key.split(":")[0]
        specs.append(
            WorkItemSpec.create(
                key=key,
                module=name,
                config_fingerprint=config,
                dependencies=(parent.key,) if parent else (),
                input_paths=parent.expected_outputs if parent else (Path("/shared/raw.nii"),),
                output_root=root / name,
                output_prefix="sub-01",
                expected_outputs=(root / name / "nested/sub-01_result.nii",),
                **common,
            )
        )
        parent = specs[-1]
    return tuple(specs)


@pytest.fixture
def chain_registry(tmp_path: Path):
    """A registry with a main graph and a development leaf that inherits main's parents."""
    from nro.orchestration.registry_schema import current_schema_sql

    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript(current_schema_sql())
    database.execute("INSERT INTO module_lineages VALUES (1,'anat','main','c','l','{}','main','t')")
    contracts = scientific_contracts(_chain(tmp_path))
    rows = (
        (1, GRAND, GRAND, "main", "main-registry", ()),
        (2, MIDDLE, MIDDLE, "main", "main-registry", (1,)),
        (3, LEAF, LEAF, "main", "main-registry", (2,)),
        (4, "devreg:" + LEAF, LEAF, "dev", "dev-registry", (2,)),
    )
    for work_item_id, key, logical, branch, registry_id, parents in rows:
        database.execute(
            """INSERT INTO work_items(id,work_item_key,module,module_lineage_id,project,
                   participant,entities_json,scope,artifact_state,resource_class,
                   revision_fingerprint,artifact_fingerprint,runtime_config_path,output_root,
                   created_at,updated_at,current_generation)
               VALUES (?,?,?,1,'demo','01','{}','subject','fresh','small','r','f','/c',?,
                   't','t',1)""",
            (work_item_id, key, logical.split(":")[0], f"/out/{work_item_id}"),
        )
        database.execute(
            "INSERT INTO work_item_payloads VALUES (?,'{}','[]','[]')", (work_item_id,)
        )
        database.execute(
            "INSERT INTO work_item_execution VALUES (?,?,?,?)",
            (work_item_id, branch, registry_id, logical),
        )
        database.execute(
            "INSERT INTO work_item_execution_payloads VALUES (?,'{}','[]','{}',?)",
            (work_item_id, json.dumps(contracts[logical])),
        )
        for parent in parents:
            database.execute(
                "INSERT INTO work_item_dependencies VALUES (?,?,'input',1)", (work_item_id, parent)
            )
    for registry_id, ids in (("main-registry", (1, 2, 3)), ("dev-registry", (1, 2, 4))):
        for work_item_id in ids:
            logical = rows[work_item_id - 1][2]
            database.execute(
                "INSERT INTO branch_work_items VALUES (?,?,?,?)",
                (registry_id, logical, work_item_id, json.dumps(contracts[logical])),
            )
    return database, contracts


def test_edge_and_citation_ancestries_agree_in_a_registry(chain_registry, tmp_path) -> None:
    from nro.orchestration.branch_reconciliation import branch_closures, candidates_locked

    database, contracts = chain_registry
    requested = requested_closures(contracts)
    by_key = {GRAND: (1,), MIDDLE: (2,), LEAF: (3, 4)}
    expected = {work_item_id: requested[key] for key, ids in by_key.items() for work_item_id in ids}
    # Artifact selection: candidate closures come from dependency edges.
    candidates = candidates_locked(database, "demo")
    assert {c.evidence["work_item_id"]: c.contract_fingerprint for c in candidates} == expected
    # Promotion: closures come from a branch registry's recorded contracts.
    assert branch_closures(database, "dev-registry") == {
        1: expected[1],
        2: expected[2],
        4: expected[4],
    }
    assert branch_closures(database, "main-registry") == {i: expected[i] for i in (1, 2, 3)}
    # Scheduler pre-filter: requested closures select every equivalent candidate.
    found = candidates_locked(database, "demo", contract_fingerprints=set(requested.values()))
    assert [c.evidence["work_item_id"] for c in found] == [1, 2, 3, 4]
    # A changed middle configuration keeps every key but changes its ancestry.
    edited = requested_closures(scientific_contracts(_chain(tmp_path, middle_config="edited")))
    assert edited[GRAND] == requested[GRAND]
    assert edited[MIDDLE] != requested[MIDDLE] and edited[LEAF] != requested[LEAF]
    found = candidates_locked(database, "demo", contract_fingerprints=set(edited.values()))
    assert [c.evidence["work_item_id"] for c in found] == [1]


def test_legacy_request_contracts_are_dropped_for_recompilation(tmp_path: Path) -> None:
    from nro.orchestration.artifact_resolution import without_legacy_contracts

    contracts = scientific_contracts(_chain(tmp_path))
    payload = {"contracts": contracts, "terminals": [LEAF]}
    assert without_legacy_contracts(payload) is payload
    legacy = deepcopy(contracts)
    legacy[LEAF]["dependencies"] = ["e" * 64]
    assert without_legacy_contracts({**payload, "contracts": legacy})["contracts"] is None
    assert without_legacy_contracts({"contracts": None}) == {"contracts": None}


def test_input_prefix_fallback_uses_the_member_file_name(tmp_path: Path) -> None:
    contracts = scientific_contracts(_chain(tmp_path))
    expected = contracts[LEAF]
    assert expected["inputs"] == [{"artifact": MIDDLE, "member": "nested/sub-01_result.nii"}]
    legacy = {
        **expected,
        "dependencies": ["a" * 64],
        "inputs": [{"artifact": "b" * 64, "member": "nested/sub-01_result.nii"}],
    }
    parents = {
        2: Parent(MIDDLE, {"c" * 64}, True, 1, "f", prefix="sub-01"),
    }
    # Neither citation matches a recorded form; the parent is fresh and was read,
    # so the dependency is assigned and the input follows by its file-name prefix.
    assert convert(Consumer(legacy, (2,), required={2: 1}), parents) == (expected, None)


def test_receipt_hotfix_converts_receipts_older_than_the_retired_form(tmp_path: Path) -> None:
    """A receipt kept from before a later admission still converts by the migration rules."""
    from nro.orchestration.hotfixes.v0670_identity_parent_receipts import _Item, plan_receipts
    from nro.orchestration.ownership import ownership_record_fingerprint

    parent, legacy, expected = _legacy_pair(tmp_path)
    lineage = tmp_path / "derivatives/nro/child/main-x"
    (lineage / ".nro").mkdir(parents=True)
    (lineage / ".nro/lineage.json").write_text("{}")
    receipt_path = lineage / ".nro/work_items/child/abc.json"
    receipt_path.parent.mkdir(parents=True)
    receipt = {"owner": "nro", "scientific_contract": legacy, "recorded_at": "then"}
    receipt["record_fingerprint"] = ownership_record_fingerprint(receipt)
    receipt_path.write_text(json.dumps(receipt))
    # The registry's retired form cites the parent by another fingerprint.
    later = {
        **legacy,
        "dependencies": ["e" * 64],
        "inputs": [{**legacy["inputs"][0], "artifact": "e" * 64}],
    }
    items = {
        2: _Item(
            contract=expected,
            retired=[later],
            module="child",
            receipt_key="child:abc",
            output_root=lineage / "sub-01",
            consumer=Consumer({}, (1,), required={1: 3}),
        )
    }

    def parents(*, recorded=True, fresh=True):
        return {
            1: Parent(
                key=PARENT,
                recorded={fingerprint(parent)} if recorded else set(),
                fresh=fresh,
                generation=3,
                artifact_fingerprint="parent-artifact",
                prefix="sub-01",
            )
        }

    assert plan_receipts(items) == ({}, {"unmatched": 1}, set())
    receipts, outcomes, settled = plan_receipts(items, parents())
    assert outcomes == {"rewritten": 1} and settled == {2}
    updated = receipts[receipt_path][2]["scientific_contract"]
    assert updated["dependencies"] == expected["dependencies"]
    assert updated["inputs"] == expected["inputs"]
    # Without a recorded fingerprint, a parent that is no longer fresh is not identified.
    assert plan_receipts(items, parents(recorded=False, fresh=False)) == (
        {},
        {"unmatched": 1},
        set(),
    )

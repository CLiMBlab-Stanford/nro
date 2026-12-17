"""Migrate recorded networks contracts to packaged labeling references.

0.54.2 stopped recording packaged labeling reference maps as networks inputs
and added ``labeling.references`` to the networks configuration. Its contract
migration did not reach the scientific contracts that admission compares:
those record each input as ``{"source": path}``, and the configuration step
needs the resolved configuration, which admission does not supply. Every
networks item therefore looked changed when next admitted, and so did its
consumers.

This hotfix rewrites each networks contract to its migrated form, using the
resolved configuration stored with the item's completion, and updates the
parent citations of its consumers. Items that an admission already marked
stale for this reason become fresh again when four things hold: the item's
recorded receipt is scientifically equivalent to the migrated contract, its
completion is the current generation, its published files are unchanged, and
its parents are fresh. Receipts are then rewritten from the registry.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from nro.definitions.store import fingerprint
from nro.engine.references import (
    encode_path_values,
    omit_private_path_values,
    resolve_path_values,
)
from nro.orchestration import dependency_state
from nro.orchestration.artifact_resolution import (
    is_identity_citation,
    scientific_contract_fingerprint,
)
from nro.orchestration.catalog import canonical_contract
from nro.orchestration.hotfixes import HotfixReport
from nro.orchestration.registry import utcnow

HOTFIX_ID = "v0545-networks-packaged-references"
SUMMARY = "Migrate recorded networks contracts to packaged labeling references."
_INVALIDATION = "Resolved scientific contract changed"
_RESTORED = "Restored after the packaged-reference contract migration"


@dataclass
class _Item:
    """The recorded state of one networks item or consumer."""

    id: int
    module: str
    project: str
    state: str
    reason: str | None
    generation: int
    artifact_fingerprint: str
    artifact_contract: dict
    payload: dict
    branch_rowid: int | None
    branch: dict | None
    parents: tuple[int, ...]
    completion: dict | None
    active: bool
    output_root: Path | None
    receipt_key: str


@dataclass
class Plan:
    """The contract rewrites, state restorations, and receipts one run changes."""

    contracts: dict[int, dict] = field(default_factory=dict)
    restore: list[int] = field(default_factory=list)
    receipts: list[int] = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)


def _configuration(completion: dict | None) -> dict | None:
    if completion is None:
        return None
    return {
        "id": completion["config_id"],
        "fingerprint": completion["config_fingerprint"],
        "resolved": yaml.safe_load(completion["resolved_yaml"]) or {},
    }


def migrate_networks(contract: dict, completion: dict | None) -> dict:
    """Return a networks contract in the form current planning records."""
    migrated = canonical_contract(json.loads(json.dumps(contract)), _configuration(completion))
    migrated.pop("contract_schema", None)
    return migrated


def _cite(contract: dict, citations: dict[str, str]) -> dict:
    """Replace parent citations according to ``citations``."""
    if not citations:
        return contract
    inputs = [
        {**entry, "artifact": citations.get(entry["artifact"], entry["artifact"])}
        if "artifact" in entry
        else entry
        for entry in contract.get("inputs", [])
    ]
    return {
        **contract,
        "dependencies": sorted(citations.get(value, value) for value in contract["dependencies"]),
        "inputs": sorted(inputs, key=fingerprint),
    }


def _uncited(contract: dict) -> dict:
    """Return a contract with parent citations removed, keeping their topology."""
    return {
        **contract,
        "dependencies": len(contract.get("dependencies", [])),
        "inputs": sorted(
            (
                {"member": entry["member"]} if "artifact" in entry else entry
                for entry in contract.get("inputs", [])
            ),
            key=lambda entry: json.dumps(entry, sort_keys=True),
        ),
    }


def _scope(database, projects: tuple[str, ...]) -> dict[int, _Item]:
    """Read every networks item of the projects and all of their consumers."""
    placeholders = ",".join("?" for _project in projects)
    ids = {
        int(row[0])
        for row in database.execute(
            f"""WITH RECURSIVE scope(id) AS (
                    SELECT id FROM work_items
                    WHERE module='networks' AND project IN ({placeholders})
                    UNION
                    SELECT edge.work_item_id FROM work_item_dependencies edge
                    JOIN scope ON edge.upstream_work_item_id=scope.id
                ) SELECT id FROM scope""",
            projects,
        )
    }
    branch = {
        int(row[0]): (int(row[1]), json.loads(row[2]))
        for row in database.execute(
            "SELECT work_item_id,rowid,scientific_contract_json FROM branch_work_items"
        )
        if int(row[0]) in ids
    }
    parents: dict[int, set[int]] = {work_item_id: set() for work_item_id in ids}
    for child, parent in database.execute(
        "SELECT work_item_id,upstream_work_item_id FROM work_item_dependencies"
    ):
        if int(child) in parents:
            parents[int(child)].add(int(parent))
    active = {
        int(row[0])
        for row in database.execute(
            "SELECT DISTINCT work_item_id FROM attempts WHERE state NOT IN ('success','error','cancelled')"
        )
    }
    items: dict[int, _Item] = {}
    for row in database.execute(
        """SELECT w.id,w.module,w.project,w.artifact_state,w.artifact_reason,
                  w.current_generation,w.artifact_fingerprint,w.output_root,w.work_item_key,
                  e.logical_key,p.scientific_contract_json,wp.artifact_contract_json
           FROM work_items w
           JOIN work_item_execution_payloads p ON p.work_item_id=w.id
           JOIN work_item_payloads wp ON wp.work_item_id=w.id
           LEFT JOIN work_item_execution e ON e.work_item_id=w.id"""
    ):
        work_item_id = int(row["id"])
        if work_item_id not in ids:
            continue
        completion = database.execute(
            """SELECT generation,attempt_id,artifact_fingerprint,artifact_contract_json,
                      config_id,config_fingerprint,resolved_yaml
               FROM completions WHERE work_item_id=?""",
            (work_item_id,),
        ).fetchone()
        rowid, branch_contract = branch.get(work_item_id, (None, None))
        items[work_item_id] = _Item(
            id=work_item_id,
            module=str(row["module"]),
            project=str(row["project"]),
            state=str(row["artifact_state"]),
            reason=row["artifact_reason"],
            generation=int(row["current_generation"]),
            artifact_fingerprint=str(row["artifact_fingerprint"]),
            artifact_contract=json.loads(row["artifact_contract_json"]),
            payload=json.loads(row["scientific_contract_json"]),
            branch_rowid=rowid,
            branch=branch_contract,
            parents=tuple(sorted(parents[work_item_id])),
            completion=dict(completion) if completion is not None else None,
            active=work_item_id in active,
            output_root=Path(row["output_root"]) if row["output_root"] else None,
            receipt_key=str(row["logical_key"] or row["work_item_key"]),
        )
    return items


def _receipt(item: _Item) -> dict | None:
    """Return an item's ownership receipt below the nearest lineage root."""
    if item.output_root is None:
        return None
    digest = item.receipt_key.split(":", 1)[-1]
    for root in (item.output_root, *item.output_root.parents):
        if (root / ".nro/lineage.json").is_file():
            path = root / ".nro/work_items" / item.module / f"{digest}.json"
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _view(contract: dict, roots) -> dict:
    """Return a contract as an ownership receipt records it."""
    return resolve_path_values(
        encode_path_values(omit_private_path_values(contract, roots), roots, public=True),
        roots,
    )


def _completed_current(item: _Item) -> bool:
    """Return whether the item's completion produced its current artifact.

    Admission re-records the work-item contract in its migrated form, so the
    completion's contract is compared canonically, with its configuration.
    """
    completion = item.completion
    if completion is None or int(completion["generation"]) != item.generation:
        return False
    if completion["artifact_fingerprint"] == item.artifact_fingerprint:
        return True
    configuration = _configuration(completion)
    recorded = json.loads(completion["artifact_contract_json"])
    return fingerprint(canonical_contract(recorded, configuration)) == fingerprint(
        canonical_contract(json.loads(json.dumps(item.artifact_contract)), configuration)
    )


def _files_unchanged(database, item: _Item) -> bool:
    from nro.orchestration.freshen import _artifact_rows, _same_file

    rows = _artifact_rows(database, item.id)
    return bool(rows) and all(_same_file(row)[0] for row in rows)


def _completion_attempts(database) -> dict[int, int]:
    """Return the attempt that produced each completed work item."""
    return {
        int(row[0]): int(row[1])
        for row in database.execute("SELECT work_item_id,attempt_id FROM completions")
    }


def plan(database, registry, projects: tuple[str, ...]) -> Plan:
    """Return the rewrites and restorations for the selected projects."""
    from nro.orchestration.ownership import _reference_roots, work_item_ownership_current

    items = _scope(database, projects)
    result = Plan()
    recorded_receipts: list[int] = []
    citations: dict[str, str] = {}
    final: dict[int, str] = {}
    fresh = {
        int(row[0])
        for row in database.execute("SELECT id FROM work_items WHERE artifact_state='fresh'")
    }
    pending = set(items)
    while pending:
        ready = sorted(
            work_item_id
            for work_item_id in pending
            if not any(parent in pending for parent in items[work_item_id].parents)
        )
        if not ready:
            raise ValueError("Recorded work-item dependencies are cyclic")
        for work_item_id in ready:
            pending.remove(work_item_id)
            item = items[work_item_id]
            target = _cite(item.payload, citations)
            if item.module == "networks":
                target = migrate_networks(target, item.completion)
            cited = {final[parent] for parent in item.parents if parent in final}
            dependencies = target.get("dependencies", [])
            # Since scheduler schema 30, a consumer cites its parents by work-item
            # key, and a parent's migration leaves those citations unchanged.
            if not all(is_identity_citation(value) for value in dependencies) and not (
                cited <= set(dependencies)
            ):
                # A parent changed here but this consumer cites another form of it.
                result.outcomes["left alone: a parent citation is unidentified"] += 1
                final[work_item_id] = scientific_contract_fingerprint(item.payload)
                continue
            final[work_item_id] = scientific_contract_fingerprint(target)
            if target != item.payload or (item.branch is not None and item.branch != target):
                result.contracts[work_item_id] = target
            old, new = (
                scientific_contract_fingerprint(item.payload),
                scientific_contract_fingerprint(target),
            )
            if old != new:
                citations[old] = new
            roots = _reference_roots(registry.paths.bids_root / item.project)
            receipt = _receipt(item)
            recorded = receipt.get("scientific_contract") if receipt else None
            if not isinstance(recorded, dict):
                result.outcomes["receipt missing"] += 1
                if item.state == "fresh":
                    fresh.add(work_item_id)
                continue
            decoded = resolve_path_values(recorded, roots)
            previous = decoded
            if item.module == "networks":
                # A receipt omits private host paths, so the packaged reference
                # maps it recorded from the implementation cache are empty inputs.
                previous = migrate_networks(
                    {**decoded, "inputs": [entry for entry in decoded.get("inputs", []) if entry]},
                    item.completion,
                )
            equivalent = _uncited(_view(previous, roots)) == _uncited(_view(target, roots))
            recorded_receipts.append(work_item_id)
            if item.state == "fresh":
                continue
            if item.reason != _INVALIDATION:
                result.outcomes[f"left {item.state}: {item.reason}"] += 1
            elif not equivalent:
                result.outcomes["left stale: science differs from its receipt"] += 1
            elif not _completed_current(item):
                result.outcomes["left stale: completion is not the current artifact"] += 1
            elif item.active:
                result.outcomes["left stale: an attempt is active"] += 1
            elif not all(parent in fresh for parent in item.parents):
                result.outcomes["left stale: a parent is not fresh"] += 1
            elif not _files_unchanged(database, item):
                result.outcomes["left stale: published files changed"] += 1
            else:
                result.restore.append(work_item_id)
                fresh.add(work_item_id)
    # A receipt records the contract in its own form: logical dependency keys,
    # portable paths, and, without attempt context, the work-item contract.
    # Compare it with what the receipt writer would record now instead.
    attempts = _completion_attempts(database)
    changed = set(result.contracts) | set(result.restore)
    result.receipts.extend(
        work_item_id
        for work_item_id in recorded_receipts
        if work_item_id in changed
        or not work_item_ownership_current(
            registry, work_item_id, attempt_id=attempts.get(work_item_id)
        )
    )
    result.outcomes["contracts rewritten"] = len(result.contracts)
    result.outcomes["restored fresh"] = len(result.restore)
    return result


def run(registry, *, projects: tuple[str, ...], execute: bool) -> HotfixReport:
    """Migrate networks contracts and restore items stale only for this defect."""
    from nro.orchestration.ownership import write_work_item_ownership

    selected = tuple(sorted(set(projects)))
    if not selected:
        raise ValueError("Hotfix requires at least one BIDS project")
    missing = [project for project in selected if not (registry.paths.bids_root / project).is_dir()]
    if missing:
        raise ValueError("Unknown BIDS project(s): " + ", ".join(missing))
    with registry.connection(write=execute) as database:
        result = plan(database, registry, selected)
        if execute:
            now = utcnow()
            for work_item_id, contract in sorted(result.contracts.items()):
                text = json.dumps(contract)
                database.execute(
                    """UPDATE work_item_execution_payloads SET scientific_contract_json=?
                       WHERE work_item_id=?""",
                    (text, work_item_id),
                )
                rowid = database.execute(
                    "SELECT rowid FROM branch_work_items WHERE work_item_id=?", (work_item_id,)
                ).fetchone()
                if rowid is not None:
                    database.execute(
                        "UPDATE branch_work_items SET scientific_contract_json=? WHERE rowid=?",
                        (text, int(rowid[0])),
                    )
            database.executemany(
                """UPDATE work_items SET artifact_state='fresh',artifact_reason=?,updated_at=?
                   WHERE id=? AND artifact_state='stale'""",
                [(_RESTORED, now, work_item_id) for work_item_id in result.restore],
            )
            if result.restore:
                dependency_state.synchronize(database, now=now)
    receipts = 0
    if execute:
        # Receipts are written from the committed registry. A rerun after a
        # partial write finds the receipts that still differ and finishes them.
        with registry.connection() as database:
            attempts = _completion_attempts(database)
        for work_item_id in result.receipts:
            write_work_item_ownership(registry, work_item_id, attempt_id=attempts.get(work_item_id))
            receipts += 1
    left = ", ".join(
        f"{name} {count}"
        for name, count in sorted(result.outcomes.items())
        if name not in {"contracts rewritten", "restored fresh"}
    )
    return HotfixReport(
        identifier=HOTFIX_ID,
        summary=SUMMARY
        + f" Contracts to rewrite: {len(result.contracts)}."
        + f" Stale items to restore: {len(result.restore)}."
        + f" Ownership receipts to rewrite: {len(result.receipts)}."
        + (f" Other outcomes: {left}." if left else ""),
        projects=selected,
        paths=(),
        records=len(result.contracts) + len(result.restore) + len(result.receipts),
        applied=execute,
    )

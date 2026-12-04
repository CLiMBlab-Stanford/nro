"""Cite parents by canonical fingerprint in recorded scientific contracts.

Before 0.54.4, a scientific contract cited each parent by the fingerprint of
the parent's stored contract. A compatible migration of the parent, such as a
new sidecar field in the clean output metadata, left the parent fresh but
changed that citation, so admission invalidated every consumer. This hotfix
rewrites the recorded contracts to the canonical citations that current
planning computes, without recomputing any derivative.

A citation is rewritten only when it identifies its parent. Either it equals
the fingerprint of a recorded form of that parent's contract, or the consumer
recorded that it read the parent's current work-item contract and the parent
is still fresh. Any other citation is left alone, and the consumer goes stale
as it would have before.

Ownership receipts are the durable recovery record, so each receipt that still
cites its parents as the registry did is rewritten too, before the registry.
A receipt that cites anything else is left alone and counted.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from nro.definitions.store import fingerprint
from nro.engine.io import atomic_write_json
from nro.orchestration.artifact_resolution import scientific_contract_fingerprint
from nro.orchestration.hotfixes import HotfixReport
from nro.orchestration.ownership import ownership_record_fingerprint

HOTFIX_ID = "v0544-canonical-parent-references"
SUMMARY = "Cite parents by canonical fingerprint in recorded scientific contracts."

_TABLES = ("work_item_execution_payloads", "branch_work_items")


@dataclass
class _Item:
    """The recorded state of one work item that the rewrite reads."""

    contracts: dict[str, dict]
    fresh: bool
    artifact_fingerprint: str
    sources: dict[int, str]
    parents: tuple[int, ...] = ()
    branch_rowid: int | None = None
    module: str = ""
    receipt_key: str = ""
    output_root: Path | None = None


@dataclass
class Rewrite:
    """The planned contract changes and the citations that were left alone."""

    contracts: dict[tuple[str, int], dict] = field(default_factory=dict)
    unresolved: dict[int, str] = field(default_factory=dict)


def _citation(contract: dict) -> str:
    return scientific_contract_fingerprint(contract)


def _owner(member: str, candidates: list[int], items: dict[int, _Item], table: str) -> int | None:
    """Return the unique candidate parent whose output prefix names this member."""
    owners = []
    for parent in candidates:
        prefix = items[parent].contracts[table].get("output", {}).get("prefix")
        if not prefix or member == prefix or member.startswith(prefix + "_"):
            owners.append(parent)
    return owners[0] if len(owners) == 1 else None


def plan_rewrite(items: dict[int, _Item]) -> Rewrite:
    """Return every recorded contract whose parent citations change.

    ``items`` must hold every work item with a recorded contract, keyed by ID.
    Parents are rewritten before their consumers, so a consumer cites the
    canonical fingerprint of its parent's rewritten contract.
    """
    result = Rewrite()
    rewritten: dict[int, dict[str, dict]] = {}
    # Each parent's fingerprints are computed once, after its own rewrite.
    citation_cache: dict[int, dict[str, str]] = {}
    recorded_cache: dict[int, set[str]] = {}

    def citations_of(parent: int) -> dict[str, str]:
        if parent not in citation_cache:
            citation_cache[parent] = {
                table: _citation(contract) for table, contract in rewritten[parent].items()
            }
        return citation_cache[parent]

    def recorded_of(parent: int) -> set[str]:
        if parent not in recorded_cache:
            recorded_cache[parent] = {
                fingerprint(contract) for contract in items[parent].contracts.values()
            }
        return recorded_cache[parent]

    pending = set(items)
    while pending:
        ready = sorted(
            work_item_id
            for work_item_id in pending
            if all(parent not in pending for parent in items[work_item_id].parents)
        )
        if not ready:
            raise ValueError("Recorded work-item dependencies are cyclic")
        for work_item_id in ready:
            pending.remove(work_item_id)
            item = items[work_item_id]
            rewritten[work_item_id] = dict(item.contracts)
            if not item.parents:
                continue
            if any(parent not in items for parent in item.parents):
                result.unresolved[work_item_id] = "a parent has no recorded contract"
                continue
            recorded = {parent: recorded_of(parent) for parent in item.parents}
            for table, contract in item.contracts.items():
                citations = {
                    parent: citations_of(parent).get(table)
                    or next(iter(citations_of(parent).values()))
                    for parent in item.parents
                }
                cited = list(contract.get("dependencies", []))
                if len(cited) != len(item.parents):
                    result.unresolved[work_item_id] = "its citations do not match its parents"
                    break
                owner: dict[str, int] = {}
                for value in cited:
                    matches = [parent for parent in item.parents if value in recorded[parent]]
                    if len(matches) == 1:
                        owner[value] = matches[0]
                unmatched = [parent for parent in item.parents if parent not in owner.values()]
                stale = [
                    parent
                    for parent in unmatched
                    if not items[parent].fresh
                    or item.sources.get(parent) != items[parent].artifact_fingerprint
                ]
                if stale:
                    result.unresolved[work_item_id] = (
                        "a parent changed after this work item read it"
                    )
                    break
                remaining = [value for value in cited if value not in owner]
                if len(remaining) == 1 and len(unmatched) == 1:
                    owner[remaining[0]] = unmatched[0]
                inputs = []
                for entry in contract.get("inputs", []):
                    if "artifact" not in entry:
                        inputs.append(entry)
                        continue
                    parent = owner.get(entry["artifact"])
                    if parent is None:
                        parent = _owner(str(entry.get("member", "")), unmatched, items, table)
                    if parent is None:
                        break
                    inputs.append({**entry, "artifact": citations[parent]})
                else:
                    updated = {
                        **contract,
                        "dependencies": sorted(citations[parent] for parent in item.parents),
                        "inputs": sorted(inputs, key=fingerprint),
                    }
                    rewritten[work_item_id][table] = updated
                    if updated != contract:
                        result.contracts[(table, work_item_id)] = updated
                    continue
                result.unresolved[work_item_id] = "an input cites no identifiable parent"
                break
            if work_item_id in result.unresolved:
                rewritten[work_item_id] = dict(item.contracts)
                for table in _TABLES:
                    result.contracts.pop((table, work_item_id), None)
    return result


def _items(database, projects: tuple[str, ...]) -> dict[int, _Item]:
    placeholders = ",".join("?" for _project in projects)
    # branch_work_items is keyed by registry and logical key, so a join on the
    # work-item ID would scan it once per row. Read it once instead.
    branch = {
        int(row[0]): (int(row[1]), row[2])
        for row in database.execute(
            "SELECT work_item_id,rowid,scientific_contract_json FROM branch_work_items"
        )
    }
    items: dict[int, _Item] = {}
    for row in database.execute(
        f"""SELECT w.id,w.artifact_state,w.current_generation,w.artifact_fingerprint,
               w.module,w.work_item_key,w.output_root,e.logical_key,
               p.scientific_contract_json AS execution,p.binding_sources_json
            FROM work_items w
            JOIN work_item_execution_payloads p ON p.work_item_id=w.id
            LEFT JOIN work_item_execution e ON e.work_item_id=w.id
            WHERE w.project IN ({placeholders})""",
        projects,
    ):
        contracts = {"work_item_execution_payloads": json.loads(row["execution"])}
        if int(row["id"]) in branch:
            contracts["branch_work_items"] = json.loads(branch[int(row["id"])][1])
        items[int(row["id"])] = _Item(
            contracts=contracts,
            fresh=row["artifact_state"] == "fresh" and int(row["current_generation"]) >= 0,
            artifact_fingerprint=str(row["artifact_fingerprint"]),
            sources={
                int(source["id"]): str(source["contract"])
                for source in json.loads(row["binding_sources_json"])
            },
            branch_rowid=branch[int(row["id"])][0] if int(row["id"]) in branch else None,
            module=str(row["module"]),
            receipt_key=str(row["logical_key"] or row["work_item_key"]),
            output_root=Path(row["output_root"]) if row["output_root"] else None,
        )
    parents: dict[int, list[int]] = defaultdict(list)
    for row in database.execute(
        "SELECT DISTINCT work_item_id,upstream_work_item_id FROM work_item_dependencies"
    ):
        if int(row[0]) in items:
            parents[int(row[0])].append(int(row[1]))
    for work_item_id, values in parents.items():
        items[work_item_id].parents = tuple(sorted(set(values)))
    return items


def _citations(contract: dict) -> tuple[list[str], dict[str, str]]:
    """Return a contract's parent citations and its input citations by member."""
    return list(contract.get("dependencies", [])), {
        str(entry["member"]): str(entry["artifact"])
        for entry in contract.get("inputs", [])
        if "artifact" in entry
    }


def _receipt_path(item: _Item) -> Path | None:
    """Return the ownership receipt below the nearest lineage root of an output."""
    if item.output_root is None:
        return None
    digest = item.receipt_key.split(":", 1)[-1]
    for root in (item.output_root, *item.output_root.parents):
        control = root / ".nro"
        if (control / "lineage.json").is_file():
            return control / "work_items" / item.module / f"{digest}.json"
    return None


def plan_receipts(items: dict[int, _Item], rewrite: Rewrite) -> tuple[dict[Path, dict], Counter]:
    """Return rewritten receipts, and a count of receipts by outcome.

    A receipt is rewritten only when its citations equal those of the registry
    contract that the hotfix replaces.
    """
    receipts: dict[Path, dict] = {}
    outcomes: Counter = Counter()
    for work_item_id in sorted({work_item_id for _table, work_item_id in rewrite.contracts}):
        item = items[work_item_id]
        table = "work_item_execution_payloads"
        new = rewrite.contracts.get((table, work_item_id)) or next(
            contract for (name, key), contract in rewrite.contracts.items() if key == work_item_id
        )
        path = _receipt_path(item)
        if path is None or not path.is_file():
            outcomes["missing"] += 1
            continue
        receipt = json.loads(path.read_text(encoding="utf-8"))
        recorded = receipt.get("scientific_contract")
        if not isinstance(recorded, dict):
            outcomes["unreadable"] += 1
            continue
        current = _citations(recorded)
        if current == _citations(new):
            outcomes["current"] += 1
            continue
        if not any(current == _citations(old) for old in item.contracts.values()):
            outcomes["unmatched"] += 1
            continue
        dependencies, members = _citations(new)
        inputs = [
            {**entry, "artifact": members[str(entry["member"])]} if "artifact" in entry else entry
            for entry in recorded.get("inputs", [])
        ]
        updated = {
            **receipt,
            "scientific_contract": {
                **recorded,
                "dependencies": dependencies,
                "inputs": sorted(inputs, key=fingerprint),
            },
        }
        updated["record_fingerprint"] = ownership_record_fingerprint(updated)
        receipts[path] = updated
        outcomes["rewritten"] += 1
    return receipts, outcomes


def run(registry, *, projects: tuple[str, ...], execute: bool) -> HotfixReport:
    """Rewrite recorded parent citations; no work item changes state."""
    selected = tuple(sorted(set(projects)))
    if not selected:
        raise ValueError("Hotfix requires at least one BIDS project")
    missing = [project for project in selected if not (registry.paths.bids_root / project).is_dir()]
    if missing:
        raise ValueError("Unknown BIDS project(s): " + ", ".join(missing))
    with registry.connection(write=execute) as database:
        items = _items(database, selected)
        rewrite = plan_rewrite(items)
        receipts, outcomes = plan_receipts(items, rewrite)
        if execute:
            # Receipts first: while the registry still holds the old citations,
            # a rerun after a partial write finds and finishes the rest.
            for path, receipt in sorted(receipts.items()):
                atomic_write_json(path, receipt, sort_keys=True, mode=0o664, durable=True)
            for (table, work_item_id), contract in sorted(rewrite.contracts.items()):
                if table == "branch_work_items":
                    # Its key is (registry_id, logical_key); the rowid avoids a scan.
                    database.execute(
                        "UPDATE branch_work_items SET scientific_contract_json=? WHERE rowid=?",
                        (json.dumps(contract), items[work_item_id].branch_rowid),
                    )
                else:
                    database.execute(
                        f"UPDATE {table} SET scientific_contract_json=? WHERE work_item_id=?",
                        (json.dumps(contract), work_item_id),
                    )
    left = {name: count for name, count in sorted(outcomes.items()) if name != "rewritten"}
    return HotfixReport(
        identifier=HOTFIX_ID,
        summary=SUMMARY
        + f" Ownership receipts to rewrite: {outcomes['rewritten']}"
        + (" (left alone: " + ", ".join(f"{k} {v}" for k, v in left.items()) + ")" if left else "")
        + ".",
        projects=selected,
        paths=(),
        records=len({work_item_id for _table, work_item_id in rewrite.contracts}),
        applied=execute,
    )

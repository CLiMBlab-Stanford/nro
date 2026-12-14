"""Cite parents by work-item identity in public ownership receipts.

Scheduler schema 30 converts the parent citations in recorded scientific
contracts from contract fingerprints to logical work-item keys, and keeps
each replaced contract in ``retired_parent_citations``. Ownership receipts
are durable recovery records outside the registry, so the migration does not
write them. This hotfix converts each receipt whose citations equal those of
a retired registry form of the same work item, using the citations that the
registry now records. A receipt written before an earlier admission replaced
the registry contract cites parents that no retired form records; it is
converted when the migration's own rules identify each cited parent from the
current registry and the result equals the registry's citations. A receipt
with any other citations is left alone and counted.

Receipts are written before their retired forms are removed, so a rerun
after a partial write finds and finishes the rest. Receipts are written under
the registry write lock; a receipt whose work item has an active attempt, or
that changed since planning, is skipped. No work item changes state.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from nro.definitions.store import fingerprint
from nro.engine.io import atomic_write_json
from nro.orchestration.dependency_state import ACTIVE
from nro.orchestration.hotfixes import HotfixReport
from nro.orchestration.migrations.citations import (
    Consumer,
    Parent,
    convert,
    logical_citation,
)
from nro.orchestration.ownership import ownership_record_fingerprint
from nro.orchestration.sql_values import JSON_VALUES, chunks, json_values

HOTFIX_ID = "v0670-identity-parent-receipts"
SUMMARY = "Cite parents by work-item identity in ownership receipts."


@dataclass
class _Item:
    """The registry state of one work item whose contract the migration converted."""

    contract: dict
    retired: list[dict]
    module: str
    receipt_key: str
    output_root: Path | None
    consumer: Consumer | None = None


def _converted_citations(item: _Item, recorded: dict, parents: dict[int, Parent]):
    """Return a receipt's citations as the migration rules convert them, or None."""
    if item.consumer is None:
        return None
    consumer = Consumer(
        contract=recorded,
        parents=item.consumer.parents,
        required=item.consumer.required,
        sources=item.consumer.sources,
    )
    converted, reason = convert(consumer, parents)
    return None if reason is not None or converted is None else _citations(converted)


def _citations(contract: dict) -> tuple[list[str], dict[str, str]]:
    """Return a contract's parent citations and its input citations by member."""
    return sorted(str(value) for value in contract.get("dependencies", [])), {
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


def plan_receipts(
    items: dict[int, _Item],
    parents: dict[int, Parent] | None = None,
) -> tuple[dict[Path, tuple[int, str, dict]], Counter, set[int]]:
    """Return rewritten receipts, a count of receipts by outcome, and settled work items.

    Each rewritten receipt maps to its work item, the receipt text it was
    planned from, and its new content. A work item is settled when its receipt
    is current, will be rewritten, or is absent below a lineage root that
    exists; its retired forms are then no longer needed. A work item whose
    output has no lineage root, or whose receipt cannot be read, keeps its
    retired forms.
    """
    receipts: dict[Path, tuple[int, str, dict]] = {}
    outcomes: Counter = Counter()
    settled: set[int] = set()
    for work_item_id, item in sorted(items.items()):
        path = _receipt_path(item)
        if path is None:
            outcomes["no lineage root"] += 1
            continue
        if not path.is_file():
            outcomes["missing"] += 1
            settled.add(work_item_id)
            continue
        try:
            text = path.read_text(encoding="utf-8")
            receipt = json.loads(text)
        except (OSError, ValueError):
            outcomes["unreadable"] += 1
            continue
        recorded = receipt.get("scientific_contract") if isinstance(receipt, dict) else None
        if not isinstance(recorded, dict):
            outcomes["unreadable"] += 1
            continue
        current = _citations(recorded)
        target = _citations(item.contract)
        if current == target:
            outcomes["current"] += 1
            settled.add(work_item_id)
            continue
        if not any(current == _citations(old) for old in item.retired) and (
            parents is None or _converted_citations(item, recorded, parents) != target
        ):
            outcomes["unmatched"] += 1
            continue
        dependencies, members = target
        if set(members) != set(current[1]):
            outcomes["unmatched"] += 1
            continue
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
        receipts[path] = (work_item_id, text, updated)
        outcomes["rewritten"] += 1
        settled.add(work_item_id)
    return receipts, outcomes, settled


def write_receipts(
    database,
    receipts: dict[Path, tuple[int, str, dict]],
    outcomes: Counter,
    settled: set[int],
) -> None:
    """Write planned receipts whose work items cannot be completing.

    Call inside a registry write transaction. A completion writes its receipt
    on another scheduler executor before it records the completion, and only a
    work item with a queued, running, or cancel-requested attempt can complete.
    No attempt can be claimed while this transaction holds the write lock, so
    a work item without one cannot get a newer receipt until it commits. Work
    items with such an attempt are skipped. A receipt whose text changed since
    planning, for example because an attempt finished in between, is skipped
    too. Skipped receipts are counted and their work items are not settled.
    """
    active = {
        int(row[0])
        for row in database.execute(
            f"SELECT DISTINCT work_item_id FROM attempts WHERE state IN {ACTIVE}"
        )
    }
    for path, (work_item_id, text, receipt) in sorted(receipts.items()):
        if work_item_id in active:
            reason = "an attempt is active"
        else:
            try:
                reason = None if path.read_text(encoding="utf-8") == text else "changed"
            except OSError:
                reason = "changed"
            if reason == "changed":
                reason = "changed during the hotfix"
        if reason is not None:
            outcomes["rewritten"] -= 1
            outcomes[reason] += 1
            settled.discard(work_item_id)
            continue
        atomic_write_json(path, receipt, sort_keys=True, mode=0o664, durable=True)


def _items(database, projects: tuple[str, ...]) -> dict[int, _Item]:
    retired: dict[int, list[dict]] = defaultdict(list)
    for work_item_id, text in database.execute(
        "SELECT work_item_id,contract_json FROM retired_parent_citations"
    ):
        retired[int(work_item_id)].append(json.loads(text))
    items: dict[int, _Item] = {}
    for chunk in chunks(sorted(retired)):
        for row in database.execute(
            f"""SELECT w.id,w.project,w.module,w.work_item_key,w.output_root,e.logical_key,
                       p.scientific_contract_json
                FROM work_items w
                JOIN work_item_execution_payloads p ON p.work_item_id=w.id
                LEFT JOIN work_item_execution e ON e.work_item_id=w.id
                WHERE w.id IN ({JSON_VALUES})""",
            (json_values(chunk),),
        ):
            if row["project"] not in projects:
                continue
            items[int(row["id"])] = _Item(
                contract=json.loads(row["scientific_contract_json"]),
                retired=retired[int(row["id"])],
                module=str(row["module"]),
                receipt_key=str(row["logical_key"] or row["work_item_key"]),
                output_root=Path(row["output_root"]) if row["output_root"] else None,
            )
    return items


def _parents(database, items: dict[int, _Item]) -> dict[int, Parent]:
    """Attach dependency evidence to items and return the parents it names.

    A parent's recorded fingerprints cover its current execution and branch
    contracts and any retired forms, so a citation of the contract the parent
    had before the migration still identifies it.
    """
    edges: dict[int, dict[int, int | None]] = defaultdict(dict)
    for chunk in chunks(sorted(items)):
        for row in database.execute(
            f"""SELECT work_item_id,upstream_work_item_id,required_generation
                FROM work_item_dependencies WHERE work_item_id IN ({JSON_VALUES})""",
            (json_values(chunk),),
        ):
            edges[int(row[0])][int(row[1])] = None if row[2] is None else int(row[2])
    for work_item_id, item in items.items():
        required = edges.get(work_item_id, {})
        item.consumer = Consumer(contract={}, parents=tuple(sorted(required)), required=required)
    wanted = sorted({parent for required in edges.values() for parent in required})
    parents: dict[int, Parent] = {}
    for chunk in chunks(wanted):
        values = (json_values(chunk),)
        recorded: dict[int, set[str]] = defaultdict(set)
        prefixes: dict[int, str | None] = {}
        for query in (
            f"""SELECT work_item_id,scientific_contract_json FROM work_item_execution_payloads
                WHERE work_item_id IN ({JSON_VALUES})""",
            f"""SELECT work_item_id,scientific_contract_json FROM branch_work_items
                WHERE work_item_id IN ({JSON_VALUES})""",
            f"""SELECT work_item_id,contract_json FROM retired_parent_citations
                WHERE work_item_id IN ({JSON_VALUES})""",
        ):
            for work_item_id, text in database.execute(query, values):
                value = json.loads(text)
                recorded[int(work_item_id)].add(fingerprint(value))
                prefixes.setdefault(int(work_item_id), (value.get("output") or {}).get("prefix"))
        for row in database.execute(
            f"""SELECT w.id,w.work_item_key,w.artifact_state,w.current_generation,
                       w.artifact_fingerprint,w.output_prefix,e.logical_key
                FROM work_items w LEFT JOIN work_item_execution e ON e.work_item_id=w.id
                WHERE w.id IN ({JSON_VALUES})""",
            values,
        ):
            work_item_id = int(row[0])
            parents[work_item_id] = Parent(
                key=logical_citation(str(row[6] or row[1])),
                recorded=recorded.get(work_item_id, set()),
                fresh=row[2] == "fresh" and int(row[3]) >= 0,
                generation=int(row[3]),
                artifact_fingerprint=str(row[4]),
                prefix=prefixes.get(work_item_id, row[5]),
            )
    return parents


def run(registry, *, projects: tuple[str, ...], execute: bool) -> HotfixReport:
    """Rewrite receipt parent citations; no work item changes state."""
    selected = tuple(sorted(set(projects)))
    if not selected:
        raise ValueError("Hotfix requires at least one BIDS project")
    missing = [project for project in selected if not (registry.paths.bids_root / project).is_dir()]
    if missing:
        raise ValueError("Unknown BIDS project(s): " + ", ".join(missing))
    with registry.connection() as database:
        items = _items(database, selected)
        parents = _parents(database, items)
    receipts, outcomes, settled = plan_receipts(items, parents)
    if execute:
        with registry.connection(write=True) as database:
            # Receipts first: until its retired forms are removed, a rerun can
            # still recognize a receipt that a partial write did not reach.
            write_receipts(database, receipts, outcomes, settled)
            for chunk in chunks(sorted(settled)):
                database.execute(
                    f"DELETE FROM retired_parent_citations WHERE work_item_id IN ({JSON_VALUES})",
                    (json_values(chunk),),
                )
    left = {name: count for name, count in sorted(outcomes.items()) if name != "rewritten"}
    return HotfixReport(
        identifier=HOTFIX_ID,
        summary=SUMMARY
        + f" Ownership receipts to rewrite: {outcomes['rewritten']}"
        + (" (left alone: " + ", ".join(f"{k} {v}" for k, v in left.items()) + ")" if left else "")
        + ".",
        projects=selected,
        paths=tuple(sorted(receipts)),
        records=outcomes["rewritten"],
        applied=execute,
    )

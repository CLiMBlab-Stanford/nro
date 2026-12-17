"""Restore isc definitions to recorded work-item contracts and completions.

Planning records the scientific values of each isc work item's definition
(matched tasks, stimulus columns, timing resolution) as
``processing.isc_definition``. Until 0.72.3, freshness checks replaced recorded
isc processing with the module defaults, which lack the definition, and saved
the result. The work-item contract, and every completion recorded against it,
therefore lost the definition. The scientific contract that admission compares
kept it, and workers ran with it.

0.72.3 keeps the definition through freshness checks but cannot restore one that
is already gone. Without it, the raw-run check failed ("Could not reassess
selected raw run universe"), and the next replan would see a changed contract
and rerun every isc item.

This hotfix copies the definition from each item's scientific contract into its
work-item contract and into its completion record, and recomputes both
fingerprints. It rewrites a completion only when the completion matches the
work-item contract it was recorded against. An item that a freshness check
marked stale for the missing definition becomes fresh again when its completion
is the current generation, no attempt is active, its published files are
unchanged, and its parents are fresh.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from nro.definitions.store import fingerprint
from nro.orchestration import dependency_state
from nro.orchestration.hotfixes import HotfixReport
from nro.orchestration.registry import utcnow

HOTFIX_ID = "v0724-isc-definitions"
SUMMARY = "Restore isc definitions to recorded work-item contracts and completions."
_MISSING_DEFINITION = "Could not reassess selected raw run universe: 'tasks'"
_RESTORED = "Restored after the isc definition was returned to its contract"


@dataclass
class Plan:
    """The contract rewrites and state restorations one run makes."""

    contracts: dict[int, dict] = field(default_factory=dict)
    completions: dict[int, dict] = field(default_factory=dict)
    restore: list[int] = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)


def _with_definition(contract: dict, definition: dict) -> dict:
    processing = dict(contract.get("processing", {}))
    processing["isc_definition"] = definition
    return {**contract, "processing": processing}


def _files_unchanged(database, work_item_id: int) -> bool:
    from nro.orchestration.freshen import _artifact_rows, _same_file

    rows = _artifact_rows(database, work_item_id)
    return bool(rows) and all(_same_file(row)[0] for row in rows)


def plan(database, projects: tuple[str, ...]) -> Plan:
    """Return the rewrites and restorations for the selected projects."""
    result = Plan()
    placeholders = ",".join("?" for _project in projects)
    fresh = {
        int(row[0])
        for row in database.execute("SELECT id FROM work_items WHERE artifact_state='fresh'")
    }
    active = {
        int(row[0])
        for row in database.execute(
            "SELECT DISTINCT work_item_id FROM attempts "
            "WHERE state IN ('queued','running','cancel_requested')"
        )
    }
    for row in database.execute(
        f"""SELECT w.id,w.artifact_state,w.artifact_reason,w.current_generation,
                   w.artifact_fingerprint,wp.artifact_contract_json,
                   ep.scientific_contract_json
            FROM work_items w
            JOIN work_item_payloads wp ON wp.work_item_id=w.id
            JOIN work_item_execution_payloads ep ON ep.work_item_id=w.id
            WHERE w.module='isc' AND w.project IN ({placeholders})
            ORDER BY w.id""",
        projects,
    ):
        work_item_id = int(row["id"])
        contract = json.loads(row["artifact_contract_json"])
        if "isc_definition" in contract.get("processing", {}):
            result.outcomes["already recorded"] += 1
            continue
        definition = (
            json.loads(row["scientific_contract_json"]).get("processing", {}).get("isc_definition")
        )
        if not isinstance(definition, dict):
            result.outcomes["left alone: the scientific contract has no definition"] += 1
            continue
        result.contracts[work_item_id] = _with_definition(contract, definition)
        completion = database.execute(
            "SELECT generation,artifact_fingerprint,artifact_contract_json "
            "FROM completions WHERE work_item_id=?",
            (work_item_id,),
        ).fetchone()
        current = (
            completion is not None
            and int(completion["generation"]) == int(row["current_generation"])
            and completion["artifact_fingerprint"] == row["artifact_fingerprint"]
        )
        if current:
            recorded = json.loads(completion["artifact_contract_json"])
            result.completions[work_item_id] = _with_definition(recorded, definition)
        if row["artifact_state"] == "fresh":
            continue
        parents = [
            int(parent[0])
            for parent in database.execute(
                "SELECT upstream_work_item_id FROM work_item_dependencies WHERE work_item_id=?",
                (work_item_id,),
            )
        ]
        if row["artifact_reason"] != _MISSING_DEFINITION:
            result.outcomes[f"left {row['artifact_state']}: {row['artifact_reason']}"] += 1
        elif not current:
            result.outcomes["left stale: completion is not the current artifact"] += 1
        elif work_item_id in active:
            result.outcomes["left stale: an attempt is active"] += 1
        elif not all(parent in fresh for parent in parents):
            result.outcomes["left stale: a parent is not fresh"] += 1
        elif not _files_unchanged(database, work_item_id):
            result.outcomes["left stale: published files changed"] += 1
        else:
            result.restore.append(work_item_id)
    return result


def run(registry, *, projects: tuple[str, ...], execute: bool) -> HotfixReport:
    """Restore isc definitions and items stale only because they were missing."""
    selected = tuple(sorted(set(projects)))
    if not selected:
        raise ValueError("Hotfix requires at least one BIDS project")
    missing = [project for project in selected if not (registry.paths.bids_root / project).is_dir()]
    if missing:
        raise ValueError("Unknown BIDS project(s): " + ", ".join(missing))
    with registry.connection(write=execute) as database:
        result = plan(database, selected)
        if execute:
            now = utcnow()
            for work_item_id, contract in sorted(result.contracts.items()):
                database.execute(
                    "UPDATE work_item_payloads SET artifact_contract_json=? WHERE work_item_id=?",
                    (json.dumps(contract, sort_keys=True, separators=(",", ":")), work_item_id),
                )
                database.execute(
                    "UPDATE work_items SET artifact_fingerprint=? WHERE id=?",
                    (fingerprint(contract), work_item_id),
                )
            for work_item_id, contract in sorted(result.completions.items()):
                database.execute(
                    """UPDATE completions SET artifact_contract_json=?,artifact_fingerprint=?
                       WHERE work_item_id=?""",
                    (
                        json.dumps(contract, sort_keys=True, separators=(",", ":")),
                        fingerprint(contract),
                        work_item_id,
                    ),
                )
            database.executemany(
                """UPDATE work_items SET artifact_state='fresh',artifact_reason=?,updated_at=?
                   WHERE id=? AND artifact_state='stale'""",
                [(_RESTORED, now, work_item_id) for work_item_id in result.restore],
            )
            if result.restore:
                dependency_state.synchronize(database, now=now)
    left = ", ".join(f"{name} {count}" for name, count in sorted(result.outcomes.items()))
    return HotfixReport(
        identifier=HOTFIX_ID,
        summary=SUMMARY
        + f" Contracts to restore: {len(result.contracts)}."
        + f" Completions to restore: {len(result.completions)}."
        + f" Stale items to restore: {len(result.restore)}."
        + (f" Other outcomes: {left}." if left else ""),
        projects=selected,
        paths=(),
        records=len(result.contracts) + len(result.completions) + len(result.restore),
        applied=execute,
    )

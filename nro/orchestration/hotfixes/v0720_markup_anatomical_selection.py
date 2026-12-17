"""Adopt existing anatomy under markup-based anatomical selection.

0.72.0 removed the ``selection_strategy`` setting. Markup now selects each
participant's T1w and T2w references, and the anat contract records the
selected images in ``processing.source_markup``. Two consequences reach
recorded anatomy:

* Every anat configuration fingerprint changes, because the setting left the
  schema. Admission compares stored scientific contracts without their
  configuration, so it cannot apply the configuration migration itself and
  would mark every anat item, with its consumers, as changed.
* A participant with several candidate images was built from one of them under
  ``first``, but its contracts list every candidate. Planning now records only
  the selected image, so its contracts change as well.

For each anat item with a completion, this hotfix rewrites the stored
scientific contract to the form current planning records. For a participant
with several candidates, it reads the selection from the published
``desc-preproc_T1w.json`` and ``desc-preproc_T2w.json`` (``Sources`` and
``SelectionStrategy``), pins it in markup, and restricts the scientific,
work-item, and completion contracts to the pinned images. Recorded input
evidence for unselected images is dropped. Completion generations are kept, so
consumers keep citing the same artifact.

Items that an admission already marked stale for this change become fresh
again only when the published ownership receipt, transformed the same way,
equals the stored contract, the completion is the current generation, its
files are unchanged, no attempt is active, and its parents are fresh.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from nro.definitions.store import fingerprint
from nro.orchestration import dependency_state
from nro.orchestration.catalog import canonical_contract
from nro.orchestration.hotfixes import HotfixReport
from nro.orchestration.registry import utcnow

HOTFIX_ID = "v0720-markup-anatomical-selection"
SUMMARY = "Adopt existing anatomy under markup-based anatomical selection."
MODALITIES = ("T1w", "T2w")
_IMAGE = {modality: re.compile(rf"/anat/[^/]*_{modality}\.nii(\.gz)?$") for modality in MODALITIES}
_REASONS = frozenset(
    {
        "Resolved scientific contract changed",
        "Resolved upstream work-item contract changed",
        "Work-item contract changed",
    }
)
_RESTORED = "Restored after adopting markup-based anatomical selection"


class SelectionUnavailable(ValueError):
    """The published anatomy does not identify the images it was built from."""


@dataclass
class Item:
    """The recorded state of one anat item or one of its consumers."""

    id: int
    module: str
    project: str
    participant: str
    state: str
    reason: str | None
    generation: int
    parents: tuple[int, ...]
    active: bool
    scientific: dict | None
    work_item: dict
    completion: dict | None
    outputs: tuple[str, ...] = ()
    output_root: Path | None = None
    receipt_key: str = ""


@dataclass
class Plan:
    """The rewrites, pins, and restorations that one run applies."""

    scientific: dict[int, dict] = field(default_factory=dict)
    work_items: dict[int, dict] = field(default_factory=dict)
    dropped_inputs: dict[int, frozenset[str]] = field(default_factory=dict)
    pins: dict[tuple[str, str], dict[str, list[str]]] = field(default_factory=dict)
    markup_ids: set[str] = field(default_factory=set)
    restore: list[int] = field(default_factory=list)
    receipts: list[int] = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)
    details: list[dict] = field(default_factory=list)


def configuration(completion: dict | None) -> dict | None:
    """Return the resolved configuration recorded with a completion."""
    import yaml

    if completion is None:
        return None
    return {
        "id": completion["config_id"],
        "fingerprint": completion["config_fingerprint"],
        "resolved": yaml.safe_load(completion["resolved_yaml"]) or {},
    }


def _source(entry: object) -> str | None:
    if isinstance(entry, dict) and set(entry) == {"source"}:
        entry = entry["source"]
    return entry if isinstance(entry, str) else None


def anatomical_inputs(contract: dict) -> dict[str, list[str]]:
    """Return the recorded anatomical image inputs per modality, in recorded order."""
    result: dict[str, list[str]] = {modality: [] for modality in MODALITIES}
    for entry in contract.get("inputs", []):
        source = _source(entry)
        for modality in MODALITIES:
            if source is not None and _IMAGE[modality].search(source):
                result[modality].append(source)
    return result


def migrate(contract: dict, completion: dict | None, *, scientific: bool) -> dict:
    """Return a recorded anat contract in its current canonical form."""
    migrated = canonical_contract(json.loads(json.dumps(contract)), configuration(completion))
    if scientific:
        migrated.pop("contract_schema", None)
    return migrated


def restrict(contract: dict, selected: dict[str, list[str]]) -> dict:
    """Limit an anat contract to the selected images.

    Inputs, gradient-unwarping records, and source-metadata records of
    unselected anatomical images are removed, and the markup record names the
    selection. Other fields are unchanged.
    """
    candidates = anatomical_inputs(contract)
    dropped = {
        path
        for modality in MODALITIES
        for path in candidates[modality]
        if path not in selected.get(modality, [])
    }
    result = json.loads(json.dumps(contract))
    result["inputs"] = [
        entry for entry in result.get("inputs", []) if _source(entry) not in dropped
    ]
    processing = result.get("processing", {})
    markup = processing.get("source_markup")
    if isinstance(markup, dict):
        for modality in MODALITIES:
            markup[modality] = list(selected.get(modality, []))
    records = processing.get("gradient_unwarping")
    if isinstance(records, list):
        processing["gradient_unwarping"] = [
            record
            for record in records
            if not (isinstance(record, dict) and record.get("source") in dropped)
        ]
    metadata = processing.get("source_metadata")
    if isinstance(metadata, list):
        processing["source_metadata"] = [
            record
            for record in metadata
            if not (
                isinstance(record, dict)
                and isinstance(record.get("source"), str)
                and any(path.endswith("/" + record["source"]) for path in dropped)
            )
        ]
    return result


def published_selection(outputs: tuple[str, ...], candidates: dict[str, list[str]]) -> dict:
    """Return the images that the published anatomy was built from.

    Each published image's sidecar records ``Sources``, which name copies of the source images, so
    they are matched to the recorded candidates by file name. ``first`` used
    the first source; ``robust_average`` used all of them.
    """
    selected: dict[str, list[str]] = {}
    for modality in MODALITIES:
        if not candidates[modality]:
            selected[modality] = []
            continue
        # The sidecar sits beside the recorded image, which completions list.
        sidecars = [
            path[: -len(".nii.gz")] + ".json"
            for path in outputs
            if path.endswith(f"_desc-preproc_{modality}.nii.gz")
        ]
        if len(sidecars) != 1:
            raise SelectionUnavailable(f"no single published {modality} image")
        try:
            document = json.loads(Path(sidecars[0]).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SelectionUnavailable(f"unreadable {modality} sidecar: {error}") from error
        sources = document.get("Sources")
        strategy = document.get("SelectionStrategy")
        if document.get("Synthetic") is True:
            selected[modality] = []
            continue
        if not isinstance(sources, list) or not sources:
            raise SelectionUnavailable(f"{modality} sidecar records no Sources")
        if strategy == "first":
            sources = sources[:1]
        elif strategy != "robust_average":
            raise SelectionUnavailable(f"{modality} sidecar records strategy {strategy!r}")
        by_name: dict[str, list[str]] = {}
        for path in candidates[modality]:
            by_name.setdefault(Path(path).name, []).append(path)
        chosen = []
        for source in sources:
            matches = by_name.get(Path(str(source).split("::", 1)[-1]).name, [])
            if len(matches) != 1:
                raise SelectionUnavailable(
                    f"{modality} source {source} matches {len(matches)} inputs"
                )
            chosen.append(matches[0])
        selected[modality] = chosen
    return selected


def _scope(database, projects: tuple[str, ...]) -> dict[int, Item]:
    placeholders = ",".join("?" for _project in projects)
    ids = {
        int(row[0])
        for row in database.execute(
            f"""WITH RECURSIVE scope(id) AS (
                    SELECT id FROM work_items WHERE module='anat' AND project IN ({placeholders})
                    UNION
                    SELECT edge.work_item_id FROM work_item_dependencies edge
                    JOIN scope ON edge.upstream_work_item_id=scope.id
                ) SELECT id FROM scope""",
            projects,
        )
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
            "SELECT DISTINCT work_item_id FROM attempts"
            " WHERE state NOT IN ('success','error','cancelled')"
        )
    }
    items: dict[int, Item] = {}
    for row in database.execute(
        """SELECT w.id,w.module,w.project,w.participant,w.artifact_state,w.artifact_reason,
                  w.current_generation,w.output_root,w.work_item_key,e.logical_key,
                  p.scientific_contract_json,wp.artifact_contract_json
           FROM work_items w
           JOIN work_item_payloads wp ON wp.work_item_id=w.id
           LEFT JOIN work_item_execution_payloads p ON p.work_item_id=w.id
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
        outputs = tuple(
            str(value[0])
            for value in database.execute(
                "SELECT path FROM artifacts WHERE work_item_id=? AND direction='output'",
                (work_item_id,),
            )
        )
        items[work_item_id] = Item(
            id=work_item_id,
            module=str(row["module"]),
            project=str(row["project"]),
            participant=str(row["participant"] or ""),
            state=str(row["artifact_state"]),
            reason=row["artifact_reason"],
            generation=int(row["current_generation"]),
            parents=tuple(sorted(parents[work_item_id])),
            active=work_item_id in active,
            scientific=(
                json.loads(row["scientific_contract_json"])
                if row["scientific_contract_json"]
                else None
            ),
            work_item=json.loads(row["artifact_contract_json"]),
            completion=dict(completion) if completion is not None else None,
            outputs=outputs,
            output_root=Path(row["output_root"]) if row["output_root"] else None,
            receipt_key=str(row["logical_key"] or row["work_item_key"]),
        )
    return items


def _markup_id(item: Item) -> str | None:
    resolved = (configuration(item.completion) or {}).get("resolved", {})
    value = resolved.get("markup") if isinstance(resolved, dict) else None
    return value if isinstance(value, str) else None


def _markup_selection(registry, item: Item) -> dict[str, list[str]] | None:
    """Return a selection that markup already records, or None."""
    from nro.definitions.markup import MarkupStore

    markup_id = _markup_id(item)
    if markup_id is None:
        return None
    subject_dir = registry.paths.bids_root / item.project / f"sub-{item.participant}"
    markup = MarkupStore().subject(markup_id, item.project, subject_dir)
    if not markup.t1w and not markup.t2w:
        return None
    return {"T1w": [str(path) for path in markup.t1w], "T2w": [str(path) for path in markup.t2w]}


def _receipt_science(registry, item: Item) -> dict | None:
    """Return the scientific contract that the item's ownership receipt records."""
    from nro.engine.references import resolve_path_values
    from nro.orchestration.ownership import _reference_roots

    if item.output_root is None:
        return None
    digest = item.receipt_key.split(":", 1)[-1]
    for root in (item.output_root, *item.output_root.parents):
        if (root / ".nro/lineage.json").is_file():
            path = root / ".nro/work_items" / item.module / f"{digest}.json"
            if not path.is_file():
                return None
            recorded = json.loads(path.read_text(encoding="utf-8")).get("scientific_contract")
            if not isinstance(recorded, dict):
                return None
            roots = _reference_roots(registry.paths.bids_root / item.project)
            return resolve_path_values(recorded, roots)
    return None


def _completed_current(item: Item) -> bool:
    return item.completion is not None and int(item.completion["generation"]) == item.generation


def _files_unchanged(database, item: Item) -> bool:
    from nro.orchestration.freshen import _artifact_rows, _same_file

    rows = _artifact_rows(database, item.id)
    return bool(rows) and all(_same_file(row)[0] for row in rows)


def _subject_relative(registry, item: Item, path: str) -> str:
    subject_dir = registry.paths.bids_root / item.project / f"sub-{item.participant}"
    return Path(path).relative_to(subject_dir).as_posix()


def _adopt(registry, item: Item, result: Plan) -> dict[str, list[str]] | None:
    """Plan the rewrites of one anat item and return its selection, if any."""
    completion = item.completion
    if completion is None:
        result.outcomes["left alone: never completed"] += 1
        return None
    work_item = migrate(item.work_item, completion, scientific=False)
    candidates = anatomical_inputs(work_item)
    several = any(len(candidates[modality]) > 1 for modality in MODALITIES)
    selection = None
    if several:
        try:
            selection = _markup_selection(registry, item) or published_selection(
                item.outputs, candidates
            )
        except SelectionUnavailable as error:
            result.outcomes["left alone: selection unidentified"] += 1
            result.details.append(
                {"project": item.project, "participant": item.participant, "problem": str(error)}
            )
            return None
        if any(
            path not in candidates[modality]
            for modality in MODALITIES
            for path in selection[modality]
        ):
            result.outcomes["left alone: markup selects an unrecorded image"] += 1
            return None
        markup_id = _markup_id(item)
        if markup_id is None:
            result.outcomes["left alone: the configuration selects no markup"] += 1
            return None
        result.markup_ids.add(markup_id)
        restricted = restrict(work_item, selection)
        if restricted != work_item or restricted != item.work_item:
            result.work_items[item.id] = restricted
            kept = {path for paths in selection.values() for path in paths}
            result.dropped_inputs[item.id] = frozenset(
                path for paths in candidates.values() for path in paths if path not in kept
            )
        result.pins[(item.project, item.participant)] = {
            modality: [_subject_relative(registry, item, path) for path in paths]
            for modality, paths in selection.items()
            if paths
        }
        result.details.append(
            {
                "project": item.project,
                "participant": item.participant,
                "candidates": {key: len(value) for key, value in candidates.items()},
                "pin": result.pins[(item.project, item.participant)],
            }
        )
    if item.scientific is not None:
        target = migrate(item.scientific, completion, scientific=True)
        if selection is not None:
            target = restrict(target, selection)
        if target != item.scientific:
            result.scientific[item.id] = target
    return selection or {}


def plan(database, registry, projects: tuple[str, ...]) -> Plan:
    """Return the rewrites, pins, and restorations for the selected projects."""
    items = _scope(database, projects)
    result = Plan()
    fresh = {
        int(row[0])
        for row in database.execute("SELECT id FROM work_items WHERE artifact_state='fresh'")
    }
    selections: dict[int, dict[str, list[str]]] = {}
    for item in sorted(items.values(), key=lambda value: value.id):
        if item.module != "anat":
            continue
        selection = _adopt(registry, item, result)
        if selection is not None:
            selections[item.id] = selection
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
            if item.state == "fresh" or item.reason not in _REASONS:
                continue
            if item.module == "anat" and not _receipt_matches(
                registry, item, selections.get(work_item_id), result
            ):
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
    result.receipts.extend(sorted(set(result.scientific) | set(result.work_items)))
    result.outcomes["scientific contracts rewritten"] = len(result.scientific)
    result.outcomes["work-item contracts restricted"] = len(result.work_items)
    result.outcomes["participants pinned"] = len(result.pins)
    result.outcomes["restored fresh"] = len(result.restore)
    return result


def _receipt_matches(registry, item: Item, selection, result: Plan) -> bool:
    """Return whether what was built equals the contract stored after this run."""
    if selection is None or item.scientific is None:
        return False
    built = _receipt_science(registry, item)
    if built is None:
        return False
    target = migrate(built, item.completion, scientific=True)
    if selection:
        target = restrict(target, selection)
    stored = result.scientific.get(item.id, item.scientific)
    return fingerprint(target) == fingerprint(stored)


def _write_pins(pins: dict[tuple[str, str], dict[str, list[str]]], markup_ids: set[str]) -> None:
    """Add each participant's recorded selection to markup, keeping existing selections."""
    from nro.definitions.editor import read_definition, save_definition
    from nro.definitions.markup import MarkupStore, compile_markup
    from nro.definitions.markup_pins import pin_markup_text
    from nro.definitions.parsing import parse_mapping
    from nro.definitions.repository import store_validator
    from nro.site.configuration import definitions_root, require_definition_write

    if len(markup_ids) != 1:
        raise ValueError("Pinned participants must share one markup document")
    root = definitions_root()
    path = MarkupStore().path(next(iter(markup_ids)))
    if not path.is_relative_to(root):
        raise ValueError(f"Markup {path} is not in the writable definitions store {root}")
    require_definition_write(path)
    expected = read_definition(path)
    text = expected.decode("utf-8") if expected is not None else ""
    current = compile_markup(parse_mapping(text, source=str(path))) if text.strip() else {}
    for (project, participant), modalities in sorted(pins.items()):
        record = current.get(project, {}).get(participant, {})
        missing = {
            modality: paths for modality, paths in modalities.items() if not record.get(modality)
        }
        if missing:
            text = pin_markup_text(text, project, participant, missing)
    if expected is None or text.encode("utf-8") != expected:
        save_definition(
            path, text, expected=expected, store_root=root, validate_store=store_validator(root)
        )


def run(registry, *, projects: tuple[str, ...], execute: bool) -> HotfixReport:
    """Rewrite anat contracts, pin recorded selections, and restore stale items."""
    from nro.orchestration.ownership import write_work_item_ownership

    selected = tuple(sorted(set(projects)))
    if not selected:
        raise ValueError("Hotfix requires at least one BIDS project")
    missing = [project for project in selected if not (registry.paths.bids_root / project).is_dir()]
    if missing:
        raise ValueError("Unknown BIDS project(s): " + ", ".join(missing))
    with registry.connection() as database:
        result = plan(database, registry, selected)
    if execute and result.pins:
        # Pins precede the registry rewrite: a failed pin leaves both unchanged.
        _write_pins(result.pins, result.markup_ids)
    if execute:
        with registry.connection(write=True) as database:
            now = utcnow()
            for work_item_id, contract in sorted(result.scientific.items()):
                text = json.dumps(contract)
                database.execute(
                    "UPDATE work_item_execution_payloads SET scientific_contract_json=?"
                    " WHERE work_item_id=?",
                    (text, work_item_id),
                )
                database.execute(
                    "UPDATE branch_work_items SET scientific_contract_json=? WHERE work_item_id=?",
                    (text, work_item_id),
                )
            for work_item_id, contract in sorted(result.work_items.items()):
                text = json.dumps(contract, sort_keys=True, separators=(",", ":"))
                value = fingerprint(contract)
                database.execute(
                    "UPDATE work_item_payloads SET artifact_contract_json=?,input_paths_json=?"
                    " WHERE work_item_id=?",
                    (text, json.dumps(contract["inputs"]), work_item_id),
                )
                database.execute(
                    "UPDATE work_items SET artifact_fingerprint=? WHERE id=?",
                    (value, work_item_id),
                )
                database.execute(
                    "UPDATE completions SET artifact_contract_json=?,artifact_fingerprint=?"
                    " WHERE work_item_id=?",
                    (text, value, work_item_id),
                )
                dropped = result.dropped_inputs.get(work_item_id, frozenset())
                for path in dropped | {str(Path(path).resolve()) for path in dropped}:
                    database.execute(
                        "DELETE FROM artifacts WHERE work_item_id=? AND direction='input'"
                        " AND path=?",
                        (work_item_id, path),
                    )
            database.executemany(
                """UPDATE work_items SET artifact_state='fresh',artifact_reason=?,updated_at=?
                   WHERE id=? AND artifact_state='stale'""",
                [(_RESTORED, now, work_item_id) for work_item_id in result.restore],
            )
            if result.restore:
                dependency_state.synchronize(database, now=now)
        with registry.connection() as database:
            attempts = {
                int(row[0]): row[1]
                for row in database.execute("SELECT work_item_id,attempt_id FROM completions")
            }
        for work_item_id in result.receipts:
            write_work_item_ownership(registry, work_item_id, attempt_id=attempts.get(work_item_id))
    left = ", ".join(
        f"{name} {count}"
        for name, count in sorted(result.outcomes.items())
        if name.startswith("left")
    )
    return HotfixReport(
        identifier=HOTFIX_ID,
        summary=SUMMARY
        + f" Scientific contracts to rewrite: {len(result.scientific)}."
        + f" Work-item contracts to restrict: {len(result.work_items)}."
        + f" Participants to pin: {len(result.pins)}."
        + f" Stale items to restore: {len(result.restore)}."
        + (f" Other outcomes: {left}." if left else ""),
        projects=selected,
        paths=(),
        records=len(result.scientific) + len(result.work_items) + len(result.restore),
        applied=execute,
    )

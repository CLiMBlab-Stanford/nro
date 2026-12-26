"""Assess artifact freshness from database completion records and the filesystem.

The orchestration layer validates direct inputs, upstream work-item generations,
and public artifacts below a work item's derivative output root. Private
intermediates can invalidate an artifact when changed, but their absence is
tolerated because a module can recreate them when needed.
"""

from __future__ import annotations

import errno
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Iterable

import yaml

from nro.definitions.store import fingerprint, has_packaged_configuration
from nro.engine.bids import discover_raw_runs, matches_filter
from nro.engine.references import resolve_public_payload
from nro.orchestration.artifact_records import (
    inventories_match,
    inventory,
    is_control_artifact,
    read_json_mapping,
)
from nro.orchestration.assessment import (
    AssessmentConflict,
    AssessmentReport,
    AssessmentSnapshot,
    apply_assessment,
    capture_assessment,
)
from nro.orchestration.contract_migrations import retired_input
from nro.orchestration.ownership import missing_work_item_ownership, write_work_item_ownership
from nro.orchestration.registry import Registry
from nro.site.configuration import with_site_read_cache


def _file_state(record: dict, stat: os.stat_result | None) -> tuple[bool, str | None]:
    path = record["path"]
    if stat is None:
        return False, f"Missing file: {path}"
    if stat.st_size != record.get("size"):
        return False, f"File size changed: {path}"
    if stat.st_mtime_ns != record.get("mtime_ns"):
        return False, f"File modification time changed: {path}"
    return True, None


def _regular_file_stat(path: str) -> os.stat_result | None:
    # One stat per artifact: a thorough update checks tens of thousands of
    # files on a shared filesystem.
    try:
        stat = os.stat(path)
    except OSError as error:
        # The same errors Path.is_file treats as "not a file".
        if error.errno in {errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP}:
            return None
        raise
    return stat if S_ISREG(stat.st_mode) else None


def _same_file(record: dict) -> tuple[bool, str | None]:
    return _file_state(record, _regular_file_stat(str(record["path"])))


def _same_existing_private_file(record: dict) -> tuple[bool, str | None]:
    """Validate a private artifact only when it still exists.

    WORK cleanup is normal and must not schedule a completed derivative.  An
    existing file whose recorded state changes, however, is direct evidence of
    interference and should make the owning work item stale.
    """
    stat = _regular_file_stat(str(record["path"]))
    if stat is None:
        return True, None
    return _file_state(record, stat)


def _current_contract(row: dict, completion: dict | None = None) -> tuple[dict, str, bool]:
    """Overlay the current code-defined processing policy on a stored contract."""
    from nro.orchestration.catalog import canonical_contract, module_descriptor

    configuration = completion.get("configuration") if completion else None
    contract = json.loads(row["artifact_contract_json"])
    try:
        contract = canonical_contract(contract, configuration)
    except (ValueError, TypeError, KeyError):
        return contract, fingerprint(contract), True
    descriptor = module_descriptor(str(row["module"]))
    current = descriptor.processing_for(json.loads(row["entities_json"]))
    recorded_processing = contract.get("processing", {})
    if "source_markup" in recorded_processing:
        current["source_markup"] = recorded_processing["source_markup"]
    for key in descriptor.dynamic_processing_keys:
        if key in recorded_processing:
            current[key] = recorded_processing[key]
    # Compare the code's current policy through the same canonical view as the
    # recorded contract, so fields that migrations remove cannot differ.
    current = canonical_contract({**contract, "processing": current}).get("processing", {})
    changed = contract.get("processing", {}) != current
    if current:
        contract["processing"] = deepcopy(current)
    else:
        contract.pop("processing", None)
    return contract, fingerprint(contract), changed


def _completion_matches_contract(
    completion: dict, expected_fingerprint: str, *, compiled: bool = False
) -> bool:
    """Compare recorded specifications after module-specific normalization."""
    try:
        recorded = completion["artifact_contract"]
        if compiled:
            return (
                completion.get("artifact_fingerprint")
                == fingerprint(recorded)
                == expected_fingerprint
            )
        from nro.orchestration.catalog import canonical_contract

        return (
            completion.get("artifact_fingerprint") == fingerprint(recorded)
            and fingerprint(canonical_contract(recorded, completion.get("configuration")))
            == expected_fingerprint
        )
    except (KeyError, TypeError, ValueError):
        return False


def _shallow_public_output_error(outputs: object) -> tuple[str, str] | None:
    """Check only declaration shape, existence, and nonempty file size."""
    if not isinstance(outputs, list) or not outputs:
        return "missing", "Completion record contains no public artifacts"
    for item in outputs:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return "corrupt", "Completion record has an invalid public artifact entry"
        path = Path(item["path"])
        try:
            present = path.is_file() and path.stat().st_size > 0
        except OSError as error:
            return "stale", f"Could not inspect declared public artifact {path}: {error}"
        if not present:
            return "missing", f"Public artifact is missing or empty: {path}"
    return None


def preview_registry(
    registry: Registry,
    *,
    projects: Iterable[str] | None = None,
    compiled: bool = False,
) -> dict[int, tuple[str, str]]:
    """Project cheap filesystem and current-policy evidence without writing.

    This deliberately does not rediscover source datasets, fingerprint files,
    inspect private WORK artifacts, or promote a nonfresh registry record to
    fresh.  It is a fast warning layer, not an alternative registry assessor.
    """
    work_items = registry.work_item_rows(read_only=True)
    dependencies = registry.work_item_dependencies(read_only=True)
    if projects is not None:
        selected_projects = set(projects)
        selected = {
            int(row["id"]) for row in work_items if str(row["project"]) in selected_projects
        }
        work_items = [row for row in work_items if int(row["id"]) in selected]
        dependencies = [
            (work_item_id, upstream_id)
            for work_item_id, upstream_id in dependencies
            if work_item_id in selected and upstream_id in selected
        ]

    by_id = {int(row["id"]): row for row in work_items}
    from nro.orchestration.completion_records import completion_records

    with registry.connection() as database:
        completions = completion_records(database, tuple(sorted(by_id)))
    upstream: dict[int, list[int]] = {}
    for work_item_id, upstream_id in dependencies:
        upstream.setdefault(work_item_id, []).append(upstream_id)

    states: dict[int, tuple[str, str]] = {}
    remaining = set(by_id)
    while remaining:
        progressed = False
        for work_item_id in tuple(remaining):
            parents = upstream.get(work_item_id, [])
            if any(parent in remaining for parent in parents):
                continue
            row = by_id[work_item_id]
            if compiled:
                current_fingerprint = row["artifact_fingerprint"]
                contract_changed = False
            else:
                _contract, current_fingerprint, contract_changed = _current_contract(
                    row, completions.get(work_item_id)
                )
            if contract_changed:
                state = ("stale", "Current module processing contract changed")
            elif any(states[parent][0] != "fresh" for parent in parents):
                state = ("stale", "An upstream derivative is missing or stale")
            elif row["artifact_state"] != "fresh":
                state = (
                    str(row["artifact_state"]),
                    str(row.get("artifact_reason") or "Registry record is not fresh"),
                )
            else:
                missing_input = next(
                    (
                        Path(value)
                        for value in json.loads(row["input_paths_json"])
                        if not Path(value).is_file()
                    ),
                    None,
                )
                if missing_input is not None:
                    state = ("stale", f"Direct input is missing: {missing_input}")
                else:
                    completion = completions.get(work_item_id)
                    if completion is not None:
                        if not _completion_matches_contract(
                            completion, current_fingerprint, compiled=compiled
                        ):
                            state = ("stale", "Completion record contract changed")
                        else:
                            output_error = _shallow_public_output_error(
                                completion.get("public_outputs")
                            )
                            state = output_error or (
                                "fresh",
                                "Declared public artifacts are present",
                            )
                    else:
                        try:
                            recovered, reason = _public_derivative_completion(
                                row, compiled=compiled
                            )
                        except _PublicDerivativeCorruption as error:
                            state = ("corrupt", str(error))
                        except _PublicDerivativeContractMismatch as error:
                            state = ("stale", str(error))
                        except OSError as error:
                            recovered, reason = None, f"Could not inspect public outputs: {error}"
                            state = ("missing", reason)
                        else:
                            state = (
                                ("missing", reason)
                                if recovered is None
                                else (
                                    "fresh",
                                    "Public derivative outputs are present; deep provenance was not checked",
                                )
                            )
            states[work_item_id] = state
            remaining.remove(work_item_id)
            progressed = True
        if not progressed:
            for work_item_id in remaining:
                states[work_item_id] = ("stale", "Work-item dependency cycle detected")
            break
    return states


@dataclass(frozen=True)
class _PublicDerivativeCompletion:
    evidence: tuple[Path, ...]
    outputs: tuple[Path, ...]

    @property
    def oldest_completion_ns(self) -> int:
        """Return the oldest completion-evidence modification time."""
        return min(path.stat().st_mtime_ns for path in self.evidence)

    @property
    def newest_completion_ns(self) -> int:
        """Return the newest completion-evidence modification time."""
        return max(path.stat().st_mtime_ns for path in self.evidence)


class _PublicDerivativeContractMismatch(ValueError):
    """Public completion evidence does not implement the current output contract."""


class _PublicDerivativeCorruption(_PublicDerivativeContractMismatch):
    """Public completion evidence contradicts the derivative it certifies."""


def _referenced_files(value, *, base: Path) -> tuple[Path, ...]:
    paths: set[Path] = set()

    def visit(item) -> None:
        if isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif isinstance(item, str) and item.strip():
            path = Path(item).expanduser()
            if not path.is_absolute():
                path = base / path
            paths.add(path.resolve())

    visit(value)
    return tuple(sorted(paths))


def _read_yaml_mapping(path: Path) -> dict | None:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, yaml.YAMLError):
        return None
    return value if isinstance(value, dict) else None


def _public_derivative_completion(
    row: dict, *, compiled: bool = False
) -> tuple[_PublicDerivativeCompletion | None, str]:
    """Validate the work item's fixed public derivative contract.

    The expected root manifests are fixed when the work item DAG is constructed.
    Their inventories may describe a variable-cardinality directory product,
    but neither this fallback nor freshness assessment is allowed to discover
    files by walking a derivatives directory.
    """
    module = str(row["module"])
    if not compiled:
        from nro.orchestration.catalog import module_descriptor
    root = Path(row["output_root"]).resolve()
    try:
        evidence = [
            Path(value).expanduser().resolve() for value in json.loads(row["expected_outputs_json"])
        ]
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        return None, f"Public {module} output contract is invalid: {error}"
    if not evidence:
        return None, f"Public {module} output contract is empty"
    outputs: set[Path] = set()
    declared_metadata_contracts: list[object] = []
    completion_inventories: list[tuple[Path, tuple[Path, ...]]] = []

    pending = list(evidence)
    visited: set[Path] = set()
    while pending:
        artifact = pending.pop()
        try:
            artifact.relative_to(root)
        except ValueError:
            return None, f"Public {module} output contract escapes its derivative root: {artifact}"
        if not artifact.is_file() or artifact.stat().st_size <= 0:
            return None, f"Public {module} completion manifest is missing or empty: {artifact}"
        outputs.add(artifact)
        if artifact in visited or not artifact.name.endswith(
            ("_manifest.json", "_manifest.yaml", "_manifest.yml")
        ):
            continue
        visited.add(artifact)
        value = (
            read_json_mapping(artifact)
            if artifact.suffix == ".json"
            else _read_yaml_mapping(artifact)
        )
        if value is None:
            return None, f"Public {module} completion manifest is invalid: {artifact}"
        value = resolve_public_payload(artifact, value)
        if value.get("complete") is False:
            return None, f"Public {module} completion manifest is incomplete: {artifact}"
        if "output_metadata_contract" in value:
            declared_metadata_contracts.append(value["output_metadata_contract"])
        validate_definition = (
            None if compiled else module_descriptor(module).validate_public_definition
        )
        if validate_definition is not None:
            valid, reason = validate_definition(
                value, json.loads(row["artifact_contract_json"]).get("processing", {})
            )
            if not valid:
                raise _PublicDerivativeCorruption(reason)
        inventory_value = value.get("public_outputs")
        referenced = _referenced_files(inventory_value, base=artifact.parent)
        if value.get("complete") is True and "public_outputs" in value:
            completion_inventories.append((artifact, referenced))
        for path in referenced:
            try:
                path.relative_to(root)
            except ValueError:
                # External paths in a public manifest are provenance inputs,
                # never discovered work item outputs.
                continue
            outputs.add(path)
            if path.name.endswith(("_manifest.json", "_manifest.yaml", "_manifest.yml")):
                pending.append(path)

    if not outputs:
        return None, f"Public {module} completion evidence records no derivative outputs"
    missing = [path for path in sorted(outputs) if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        return None, f"Public {module} output is missing or empty: {missing[0]}"
    for completion, inventory_paths in completion_inventories:
        completion_mtime = completion.stat().st_mtime_ns
        changed = next(
            (
                path
                for path in inventory_paths
                if path != completion
                and path.is_relative_to(root)
                and path.stat().st_mtime_ns > completion_mtime
            ),
            None,
        )
        if changed is not None:
            raise _PublicDerivativeCorruption(
                f"Public {module} output changed after its completion manifest: {changed}"
            )
    current_metadata_contract = (
        json.loads(row["artifact_contract_json"]).get("processing", {}).get("output_metadata")
        if compiled
        else module_descriptor(module).processing_contract().get("output_metadata")
    )
    if current_metadata_contract is not None:
        from nro.engine.artifact_metadata import output_markers

        if not declared_metadata_contracts:
            raise _PublicDerivativeContractMismatch(
                f"Public {module} completion evidence does not declare an output metadata contract"
            )
        # Only the layout and method markers decide whether published outputs
        # implement the current contract; manifest field schemas are code.
        if not any(
            output_markers(recorded) == output_markers(current_metadata_contract)
            for recorded in declared_metadata_contracts
        ):
            raise _PublicDerivativeContractMismatch(
                f"Public {module} output metadata does not implement the current contract"
            )
    return _PublicDerivativeCompletion(tuple(sorted(evidence)), tuple(sorted(outputs))), ""


def assess_registry(
    registry: Registry,
    *,
    work_item_ids: Iterable[int] | None = None,
    projects: Iterable[str] | None = None,
    compiled: bool = False,
    recover_public: bool = False,
) -> dict[int, tuple[str, str]]:
    """Assess a consistent graph outside the lock, then publish if it is unchanged.

    Set compiled=True in workers to check registered expectations without
    importing module code or recompiling scientific contracts.
    Set recover_public=True only while rebuilding control state, when public
    completion evidence must be allowed to restore a nonfresh registry record.
    Retry up to three times when concurrent planning or completion changes the
    captured state. Persistent contention raises AssessmentConflict rather than
    overwriting a newer result with an outdated assessment.
    """
    from nro.orchestration import assessment_pool

    work_item_ids = None if work_item_ids is None else tuple(work_item_ids)
    projects = None if projects is None else tuple(projects)
    # A retry re-evaluates only the dependency components whose records changed.
    results = assessment_pool.ComponentResults()
    for attempt in range(3):
        snapshot = capture_assessment(registry, work_item_ids=work_item_ids, projects=projects)
        report = assessment_pool.evaluate(
            snapshot,
            compiled=compiled,
            recover_public=recover_public,
            results=results,
            inline=evaluate_assessment,
        )
        try:
            states = apply_assessment(registry, snapshot, report)
            break
        except AssessmentConflict:
            if attempt == 2:
                raise
    fresh = [work_item_id for work_item_id, (state, _reason) in states.items() if state == "fresh"]
    for work_item_id in missing_work_item_ownership(registry, fresh):
        write_work_item_ownership(registry, work_item_id)
    return states


@dataclass
class _InputAssessmentWorkspace:
    """Caches and pending updates used while reassessing direct source inputs."""

    snapshot: AssessmentSnapshot
    by_id: dict[int, dict]
    config_values: dict[int, dict]
    raw_runs_by_participant: dict[tuple[str, str, str | None], tuple]
    markups: dict[tuple[str, str, str | None], object]
    session_inventories: dict[tuple[Path, bool, str | None], object]
    input_updates: dict[int, str]
    contract_updates: dict[int, tuple[str, str]]
    changed_contracts: set[int]


def _assess_direct_inputs(
    workspace: _InputAssessmentWorkspace,
    row: dict,
    parents: list[int],
    *,
    registered_only: bool,
) -> tuple[str | None, str | None]:
    """Compare one work item's selected source universe with its compiled graph.

    A project-scope work item or a study analysis selects no raw source files,
    so there is nothing to compare.
    """
    from nro.orchestration.contracts import is_project_scope

    if registered_only or is_project_scope(row) or row["module"] == "analyses":
        return None, None

    from nro.definitions.hardware import gradient_unwarping_records
    from nro.definitions.markup import MarkupStore
    from nro.engine.source_metadata import semantic_metadata_snapshot
    from nro.modules.anat.planning import (
        raw_anatomical_images,
        raw_anatomical_inputs,
        resolve_msmall_calibration,
    )
    from nro.modules.clean.planning import clean_direct_inputs
    from nro.modules.func.contract import final_resampling_contract
    from nro.modules.func.planning import load_session_inventory, resolved_func_inputs
    from nro.orchestration.catalog import module_descriptor
    from nro.orchestration.dependencies import primary_dependency

    work_item_id = int(row["id"])
    project = str(row["project"])
    participant = str(row["participant"])
    subject_dir = workspace.snapshot.paths.bids_root / project / f"sub-{participant}"
    config = workspace.config_values[int(row["module_lineage_id"])]
    module_config = config[row["module"]] if isinstance(config.get(row["module"]), dict) else config
    markup_key = (project, participant, module_config.get("markup"))
    if markup_key not in workspace.markups:
        workspace.markups[markup_key] = MarkupStore().subject(
            module_config.get("markup"), project, subject_dir
        )
    source_markup = workspace.markups[markup_key]
    command = [str(value) for value in json.loads(row["command_json"])]
    descriptor = module_descriptor(row["module"])
    aggregate_source = primary_dependency(row["module"], module_config)
    managed_direct_inputs = bool(descriptor.execution_module in command)
    expected_paths: tuple[Path, ...] | set[str] = ()
    metadata_images: list[Path] | None = None
    expected_msmall = None
    direct_universe_error: str | None = None
    matched_run = None

    if managed_direct_inputs and row["module"] in {"func", "clean"}:
        try:
            if markup_key not in workspace.raw_runs_by_participant:
                workspace.raw_runs_by_participant[markup_key] = discover_raw_runs(
                    subject_dir, markup=source_markup
                )
            runs = workspace.raw_runs_by_participant[markup_key]
            entities = json.loads(row["entities_json"])
            source_entities = {
                key: value for key, value in entities.items() if key not in {"space", "smoothing"}
            }
            matches = [run for run in runs if dict(run.entities) == source_entities]
            if len(matches) != 1:
                raise ValueError(f"expected one raw run for {entities}, found {len(matches)}")
            matched_run = matches[0]
            if row["module"] == "func":
                sdc_from_sbref_pair = bool(module_config["sdc_from_sbref_pair"])
                inventory_key = (
                    matched_run.path.parent.parent.resolve(),
                    not sdc_from_sbref_pair,
                    module_config.get("markup"),
                )
                if inventory_key not in workspace.session_inventories:
                    workspace.session_inventories[inventory_key] = load_session_inventory(
                        matched_run, markup=source_markup
                    )
                expected_paths = resolved_func_inputs(
                    matched_run,
                    sdc_from_sbref_pair=sdc_from_sbref_pair,
                    session_inventory=workspace.session_inventories[inventory_key],
                    markup=source_markup,
                )
            else:
                expected_paths = clean_direct_inputs(
                    matched_run, module_config, markup=source_markup
                )
            recorded_paths = {
                str(Path(value).resolve()) for value in json.loads(row["input_paths_json"])
            }
            current_paths = {str(Path(value).resolve()) for value in expected_paths}
            if current_paths != recorded_paths:
                workspace.input_updates[work_item_id] = json.dumps(sorted(current_paths))
                direct_universe_error = (
                    "Selected direct input set changed: expected "
                    f"{len(current_paths)} file(s), work item records {len(recorded_paths)}"
                )
        except (KeyError, OSError, ValueError) as error:
            direct_universe_error = f"Could not reassess selected direct inputs: {error}"
    elif managed_direct_inputs and row["module"] == "anat":
        try:
            anatomical_images = raw_anatomical_images(subject_dir, source_markup)
            metadata_images = list(anatomical_images)
            direct_inputs = raw_anatomical_inputs(subject_dir, source_markup)
            t1w = tuple(
                path
                for path in anatomical_images
                if path.name.endswith(("_T1w.nii", "_T1w.nii.gz"))
            )
            t2w = tuple(
                path
                for path in anatomical_images
                if path.name.endswith(("_T2w.nii", "_T2w.nii.gz"))
            )
            expected_msmall = (
                resolve_msmall_calibration(
                    markup=source_markup,
                    t1w=t1w,
                    t2w=t2w,
                    parameters=module_config["msmall"],
                    surface_engine=str(module_config["surface_reconstruction_engine"]),
                )
                if t1w
                else None
            )
            if expected_msmall is not None:
                direct_inputs = tuple(dict.fromkeys((*direct_inputs, *expected_msmall.input_paths)))
            expected_paths = {str(path.resolve()) for path in direct_inputs}
            recorded_paths = {
                str(Path(value).resolve()) for value in json.loads(row["input_paths_json"])
            }
            if expected_paths != recorded_paths:
                workspace.input_updates[work_item_id] = json.dumps(sorted(expected_paths))
                direct_universe_error = (
                    "Selected anatomical input set changed: expected "
                    f"{len(expected_paths)} file(s), work item records {len(recorded_paths)}"
                )
        except (KeyError, OSError, ValueError) as error:
            direct_universe_error = f"Could not reassess selected anatomical inputs: {error}"

    if managed_direct_inputs and expected_paths and row["module"] in {"anat", "func"}:
        images = metadata_images or [
            Path(path) for path in expected_paths if Path(path).name.endswith((".nii", ".nii.gz"))
        ]
        records, resolutions = gradient_unwarping_records(
            images,
            mode=str(module_config.get("gradient_unwarping", "off")),
            markup=source_markup,
        )
        expected_dynamic = {
            "gradient_unwarping": records,
            "source_metadata": semantic_metadata_snapshot(
                images,
                module=str(row["module"]),
                markup=source_markup,
            ),
        }
        if row["module"] == "func" and matched_run is not None:
            bold_path = matched_run.path.expanduser().absolute()
            bold_resolution = resolutions.get(bold_path)
            expected_dynamic["final_resampling"] = final_resampling_contract(
                gradient_unwarping=bool(bold_resolution and bold_resolution.applied)
            )
        if row["module"] == "anat" and expected_msmall is not None:
            expected_dynamic["msmall"] = expected_msmall.contract(subject_dir)
        contract = json.loads(row["artifact_contract_json"])
        processing = dict(contract.get("processing", {}))
        if any(processing.get(key) != value for key, value in expected_dynamic.items()):
            processing.update(expected_dynamic)
            contract["processing"] = processing
            current_fingerprint = fingerprint(contract)
            row["artifact_contract_json"] = json.dumps(
                contract, sort_keys=True, separators=(",", ":")
            )
            row["artifact_fingerprint"] = current_fingerprint
            workspace.contract_updates[work_item_id] = (
                row["artifact_contract_json"],
                current_fingerprint,
            )
            workspace.changed_contracts.add(work_item_id)

    if descriptor.direct_inputs is not None and descriptor.execution_module in command:
        try:
            if markup_key not in workspace.raw_runs_by_participant:
                workspace.raw_runs_by_participant[markup_key] = discover_raw_runs(
                    subject_dir, markup=source_markup
                )
            paths = descriptor.direct_inputs(
                workspace.raw_runs_by_participant[markup_key],
                module_config,
                participant,
                json.loads(row["entities_json"]),
                markup=source_markup,
            )
            current_paths = {str(path.resolve()) for path in paths}
            recorded_paths = {
                str(Path(path).resolve()) for path in json.loads(row["input_paths_json"])
            }
            if current_paths != recorded_paths:
                workspace.input_updates[work_item_id] = json.dumps(sorted(current_paths))
                direct_universe_error = "Selected direct input set changed"
        except (KeyError, OSError, ValueError) as error:
            direct_universe_error = f"Could not reassess selected direct inputs: {error}"

    multirun_error: str | None = None
    if (
        row["module"] in {"dynconn", "microparcellation", "isc", "tsnr"}
        or descriptor.select_runs is not None
    ):
        try:
            if markup_key not in workspace.raw_runs_by_participant:
                workspace.raw_runs_by_participant[markup_key] = discover_raw_runs(
                    subject_dir, markup=source_markup
                )
            expected_runs = workspace.raw_runs_by_participant[markup_key]
            if descriptor.select_runs is not None:
                expected_runs = descriptor.select_runs(
                    expected_runs,
                    module_config,
                    row["participant"],
                    entities=json.loads(row["entities_json"]),
                )
            if row["module"] == "isc":
                # The matched tasks come from the isc definition that the work
                # item names, which planning records in the contract; the module
                # configuration does not list them.
                definition = (
                    json.loads(row["artifact_contract_json"])
                    .get("processing", {})
                    .get("isc_definition")
                )
                if definition is None:
                    # 0.72.2 dropped the definition from stored contracts; read
                    # the one the work item names from the definitions store.
                    name = json.loads(row["entities_json"])["isc"]
                    definition = descriptor.select_isc_definitions((name,), ())[name]
                tasks = set(definition["tasks"])
                expected_runs = tuple(
                    run for run in expected_runs if run.entities.get("task") in tasks
                )
            input_filter = module_config.get("input_filter", {})
            expected_entities = {
                json.dumps(dict(run.entities), sort_keys=True)
                for run in expected_runs
                if matches_filter(run.entities, input_filter)
            }
            recorded_entities = {
                json.dumps(
                    {
                        key: value
                        for key, value in json.loads(
                            workspace.by_id[parent]["entities_json"]
                        ).items()
                        if key not in {"space", "smoothing"}
                    },
                    sort_keys=True,
                )
                for parent in parents
                if workspace.by_id[parent]["module"] == aggregate_source
            }
            if expected_entities != recorded_entities:
                multirun_error = (
                    "Selected raw run universe changed: expected "
                    f"{len(expected_entities)} run(s), dependency graph records "
                    f"{len(recorded_entities)}; submit python -m nro.bin.run to plan the "
                    "new upstream work item set"
                )
        except (KeyError, OSError, ValueError) as error:
            multirun_error = f"Could not reassess selected raw run universe: {error}"
    return direct_universe_error, multirun_error


@with_site_read_cache
def evaluate_assessment(
    snapshot: AssessmentSnapshot, *, compiled: bool = False, recover_public: bool = False
) -> AssessmentReport:
    """Validate filesystem evidence against current or already compiled contracts.

    Branch-side callers may refresh their scientific expectations. Workers use
    compiled=True and never import a scientific catalog. Neither mode opens a
    registry or writes ownership receipts. Source provenance is not evidence of
    freshness.
    """
    if not compiled:
        from nro.orchestration.catalog import module_descriptor
    work_items = deepcopy(snapshot.work_items)
    dependencies = [
        (edge["work_item_id"], edge["upstream_work_item_id"]) for edge in snapshot.dependencies
    ]
    registry = snapshot
    by_id = {int(row["id"]): row for row in work_items}
    completions = {int(record["work_item_id"]): record for record in snapshot.completions}
    contract_updates: dict[int, tuple[str, str]] = {}
    changed_contracts: set[int] = set()
    command_updates: dict[int, str] = {}

    def uses_registered_contract(row: dict) -> bool:
        recovered = bool(row.get("branch_owned")) and row.get("execution_branch") is None
        return compiled or recovered or row.get("execution_branch") not in (None, "main")

    for work_item_id, row in by_id.items():
        if uses_registered_contract(row):
            continue
        contract, current_fingerprint, changed = _current_contract(
            row, completions.get(work_item_id)
        )
        if changed:
            changed_contracts.add(work_item_id)
        if changed or fingerprint(json.loads(row["artifact_contract_json"])) != current_fingerprint:
            row["artifact_contract_json"] = json.dumps(
                contract, sort_keys=True, separators=(",", ":")
            )
            row["artifact_fingerprint"] = current_fingerprint
            contract_updates[work_item_id] = (row["artifact_contract_json"], current_fingerprint)
            refresh_command = module_descriptor(row["module"]).refresh_command
            if changed and refresh_command is not None:
                row["command_json"] = json.dumps(
                    refresh_command(tuple(json.loads(row["command_json"])), contract["processing"])
                )
                command_updates[work_item_id] = row["command_json"]
    config_records = {int(row["id"]): dict(row) for row in snapshot.configurations}
    rows_by_lineage = {int(row["module_lineage_id"]): row for row in by_id.values()}
    config_values = {}
    for lineage_id, record in config_records.items():
        values = yaml.safe_load(record["resolved_yaml"]) or {}
        representative = rows_by_lineage.get(lineage_id)
        if representative is not None and not uses_registered_contract(representative):
            from nro.orchestration.contract_migrations import migrate_contract

            _, migrated = migrate_contract(
                json.loads(representative["artifact_contract_json"]), values
            )
            if migrated is not None:
                values = migrated
        config_values[lineage_id] = values
    upstream: dict[int, list[int]] = {}
    for work_item_id, upstream_id in dependencies:
        upstream.setdefault(work_item_id, []).append(upstream_id)

    states: dict[int, tuple[str, str]] = {}
    input_updates: dict[int, str] = {}
    raw_runs_by_participant: dict[tuple[str, str, str | None], tuple] = {}
    markups: dict[tuple[str, str, str | None], object] = {}
    session_inventories: dict[tuple[Path, bool, str | None], object] = {}
    completion_bounds: dict[int, tuple[int, int]] = {}
    input_workspace = _InputAssessmentWorkspace(
        snapshot,
        by_id,
        config_values,
        raw_runs_by_participant,
        markups,
        session_inventories,
        input_updates,
        contract_updates,
        changed_contracts,
    )
    remaining = set(by_id)
    while remaining:
        progressed = False
        for work_item_id in tuple(remaining):
            parents = upstream.get(work_item_id, [])
            if any(parent in remaining for parent in parents):
                continue
            row = by_id[work_item_id]
            registered_only = uses_registered_contract(row)
            direct_universe_error, multirun_error = _assess_direct_inputs(
                input_workspace,
                row,
                parents,
                registered_only=registered_only,
            )
            manifest = completions.get(work_item_id)
            recorded_output_bounds: tuple[int, int] | None = None
            if work_item_id in changed_contracts:
                state = ("stale", "Current module processing contract changed")
            elif manifest is None:
                if registered_only and not recover_public and row["artifact_state"] != "fresh":
                    state = (row["artifact_state"], row["artifact_reason"])
                elif direct_universe_error:
                    state = ("stale", direct_universe_error)
                elif multirun_error:
                    state = ("stale", multirun_error)
                elif any(states[parent][0] != "fresh" for parent in parents):
                    state = ("stale", "An upstream derivative is missing or stale")
                else:
                    public_contract_mismatch = False
                    public_corruption = False
                    try:
                        recovered, recovery_error = _public_derivative_completion(
                            row, compiled=registered_only
                        )
                    except _PublicDerivativeCorruption as error:
                        recovered, recovery_error = None, str(error)
                        public_corruption = True
                    except _PublicDerivativeContractMismatch as error:
                        recovered, recovery_error = None, str(error)
                        public_contract_mismatch = True
                    if recovered is None:
                        state = (
                            (
                                "corrupt"
                                if public_corruption
                                else "stale"
                                if public_contract_mismatch
                                else "missing"
                            ),
                            recovery_error,
                        )
                    else:
                        try:
                            direct_paths = [
                                Path(value).resolve()
                                for value in json.loads(row["input_paths_json"])
                            ]
                            missing_input = next(
                                (path for path in direct_paths if not path.is_file()), None
                            )
                            if missing_input is not None:
                                state = ("stale", f"Direct input is missing: {missing_input}")
                            else:
                                newest_direct = max(
                                    (path.stat().st_mtime_ns for path in direct_paths),
                                    default=0,
                                )
                                newest_upstream = max(
                                    (completion_bounds[parent][1] for parent in parents),
                                    default=0,
                                )
                                if newest_direct > recovered.oldest_completion_ns:
                                    state = (
                                        "stale",
                                        "A direct input is newer than the public completion evidence",
                                    )
                                elif newest_upstream > recovered.oldest_completion_ns:
                                    state = (
                                        "stale",
                                        "An upstream derivative is newer than the public completion evidence",
                                    )
                                else:
                                    state = (
                                        "fresh",
                                        "Public derivative outputs validate; private orchestration provenance is unavailable",
                                    )
                                    completion_bounds[work_item_id] = (
                                        recovered.oldest_completion_ns,
                                        recovered.newest_completion_ns,
                                    )
                        except (OSError, ValueError) as error:
                            state = (
                                "stale",
                                f"Could not validate direct input timestamps: {error}",
                            )
            else:
                # The work item key binds the module, entities, and immutable
                # work-item-level configuration. Implementation hashes
                # are retained as provenance only: editing the scheduler,
                # runner, or code after a derivative completed is not direct
                # evidence that the derivative on disk is stale.  Direct
                # inputs, upstream generations, and artifact fingerprints
                # below remain the authoritative freshness contract.
                configuration_compatible = (manifest.get("configuration") or {}).get(
                    "fingerprint"
                ) == config_records[int(row["module_lineage_id"])]["config_fingerprint"]
                recorded_configuration = manifest.get("configuration") or {}
                descriptor = (
                    None
                    if registered_only
                    or not isinstance(recorded_configuration.get("resolved"), dict)
                    else module_descriptor(row["module"])
                )
                # Study analyses run as work items but have no module configuration.
                if descriptor is not None and has_packaged_configuration(
                    descriptor.configuration_class
                ):
                    from nro.definitions.store import configuration_fingerprint

                    try:
                        current_values = config_values[int(row["module_lineage_id"])]
                        identifier = recorded_configuration["id"]
                        configuration_compatible = configuration_fingerprint(
                            descriptor.configuration_class,
                            identifier,
                            recorded_configuration["resolved"],
                            scientific=True,
                        ) == configuration_fingerprint(
                            descriptor.configuration_class,
                            identifier,
                            current_values,
                            scientific=True,
                        )
                    except (ValueError, KeyError, TypeError):
                        configuration_compatible = False
                if not _completion_matches_contract(
                    manifest, row["artifact_fingerprint"], compiled=registered_only
                ):
                    state = ("stale", "Work-item contract changed")
                elif (
                    manifest.get("revision_fingerprint") != row["revision_fingerprint"]
                    and not configuration_compatible
                ):
                    state = ("stale", "Work-item contract or resolved configuration changed")
                # The runtime snapshot is orchestration metadata, not a derivative
                # input.  A missing snapshot must not make otherwise valid public
                # derivatives stale.  A present-but-changed snapshot is covered by
                # the work item/configuration revision check above.
                elif direct_universe_error:
                    state = ("stale", direct_universe_error)
                elif multirun_error:
                    state = ("stale", multirun_error)
                elif any(states[parent][0] != "fresh" for parent in parents):
                    state = ("stale", "An upstream derivative is missing or stale")
                else:
                    recorded_upstream = {
                        int(item["work_item_id"]): int(item["generation"])
                        for item in manifest.get("upstream", [])
                    }
                    current_upstream = {
                        parent: int(by_id[parent]["current_generation"]) for parent in parents
                    }
                    if recorded_upstream != current_upstream:
                        state = ("stale", "Upstream derivative set or generation changed")
                    else:
                        input_error: str | None = None
                        try:
                            current_inputs = inventory(json.loads(row["input_paths_json"]))
                        except (OSError, ValueError) as error:
                            current_inputs = []
                            input_error = f"Direct input is missing or unreadable: {error}"
                        recorded_inputs = [
                            record
                            for record in manifest.get("inputs", [])
                            if not (
                                isinstance(record, dict)
                                and retired_input(str(row["module"]), str(record.get("path", "")))
                            )
                        ]
                        if input_error:
                            state = ("stale", input_error)
                        elif not inventories_match(current_inputs, recorded_inputs):
                            state = ("stale", "Direct input set or fingerprint changed")
                        else:
                            public_outputs = manifest.get("public_outputs", [])
                            if not public_outputs:
                                state = (
                                    "missing",
                                    "Completion record contains no public artifacts",
                                )
                            else:
                                output_error = next(
                                    (
                                        reason
                                        for okay, reason in (
                                            _same_file(item) for item in public_outputs
                                        )
                                        if not okay
                                    ),
                                    None,
                                )
                                private_error = next(
                                    (
                                        reason
                                        for okay, reason in (
                                            _same_existing_private_file(item)
                                            for item in manifest.get("private_artifacts", [])
                                            if not is_control_artifact(
                                                Path(str(item.get("path", ""))),
                                                registry.paths.control,
                                            )
                                        )
                                        if not okay
                                    ),
                                    None,
                                )
                                if output_error:
                                    state = ("stale", output_error)
                                elif private_error:
                                    state = ("stale", f"Private artifact changed: {private_error}")
                                else:
                                    state = ("fresh", "Completion record artifacts validate")
                                    # The recorded public artifacts have
                                    # just been stat'ed/validated.  Their live
                                    # mtimes are the completion bounds needed
                                    # by descendants, so do not recursively
                                    # rescan the public derivative tree.
                                    output_mtimes = [
                                        Path(str(item["path"])).stat().st_mtime_ns
                                        for item in public_outputs
                                    ]
                                    recorded_output_bounds = (
                                        min(output_mtimes),
                                        max(output_mtimes),
                                    )
            if state[0] == "fresh" and work_item_id not in completion_bounds:
                if recorded_output_bounds is not None:
                    completion_bounds[work_item_id] = recorded_output_bounds
                else:
                    try:
                        recovered, _recovery_error = _public_derivative_completion(
                            row, compiled=registered_only
                        )
                    except _PublicDerivativeContractMismatch:
                        recovered = None
                    if recovered is not None:
                        completion_bounds[work_item_id] = (
                            recovered.oldest_completion_ns,
                            recovered.newest_completion_ns,
                        )
            states[work_item_id] = state
            remaining.remove(work_item_id)
            progressed = True
        if not progressed:
            for work_item_id in remaining:
                states[work_item_id] = ("stale", "Work-item dependency cycle detected")
            break

    return AssessmentReport(
        snapshot.fingerprint,
        tuple(
            {
                "id": work_item_id,
                "state": state,
                "reason": reason,
                "contract": json.loads(contract_updates[work_item_id][0])
                if work_item_id in contract_updates
                else None,
                "command": json.loads(command_updates[work_item_id])
                if work_item_id in command_updates
                else None,
                "inputs": json.loads(input_updates[work_item_id])
                if work_item_id in input_updates
                else None,
            }
            for work_item_id, (state, reason) in sorted(states.items())
        ),
    )

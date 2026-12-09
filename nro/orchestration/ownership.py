"""Durable ownership records stored with nro derivatives."""

from __future__ import annotations

import json
import sys
from collections import abc
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Mapping

import yaml

from nro.definitions.store import CONFIGURATION_CLASSES, fingerprint
from nro.engine.io import atomic_write_json, atomic_write_text
from nro.engine.paths import module_artifact_root, module_namespace_root
from nro.engine.references import (
    ReferenceRoots,
    absolute_path_values,
    configured_reference_roots,
    encode_path_values,
    ensure_derivative_dataset,
    nro_derivative_root,
    omit_private_path_values,
    resolve_path_values,
)
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.dependencies import lineage_identity, lineage_parents
from nro.orchestration.planning_context import work_item_key
from nro.orchestration.sql_values import JSON_VALUES, chunks, json_values
from nro.orchestration.work_item_payloads import read_execution
from nro.orchestration.workflow_registry import (
    lineage_directory_label,
    unbound_lineage_fingerprint,
)
from nro.site.configuration import with_site_read_cache
from nro.versioning import application_version

if TYPE_CHECKING:
    from nro.orchestration.registry import Registry


OWNERSHIP_VERSION = 5
LEGACY_OWNERSHIP_VERSION = 4
OWNERSHIP_DIRECTORY = ".nro"
LINEAGE_RECORD_NAME = "lineage.json"
ANALYSES_CLASS = "analyses"
_SITE_SETTING = "$nro_site_setting"
_CONTAINER_RESOURCE = "$nro_container"


def _portable_configuration_values(value: object, roots: ReferenceRoots) -> object:
    """Replace host execution settings before encoding public paths."""

    from nro.site.configuration import CONTAINER_VERSIONS

    container_paths = {
        path: {"name": name, "version": version}
        for name, version in CONTAINER_VERSIONS.items()
        if (path := roots.site.get(name)) is not None
    }

    def replace_site_settings(item: object) -> object:
        if isinstance(item, (str, Path)) and Path(item).is_absolute():
            identity = container_paths.get(Path(item).expanduser().absolute())
            if identity is not None:
                return {_CONTAINER_RESOURCE: identity}
        if isinstance(item, Mapping):
            converted = {key: replace_site_settings(member) for key, member in item.items()}
            if "engine" in item and "bind" in item:
                converted["engine"] = {_SITE_SETTING: "runtime"}
                converted["bind"] = {_SITE_SETTING: "binds"}
            return converted
        if isinstance(item, (list, tuple)):
            return [replace_site_settings(member) for member in item]
        return item

    return encode_path_values(
        omit_private_path_values(replace_site_settings(value), roots), roots, public=True
    )


def _resolve_configuration_values(value: object) -> object:
    """Expand site-setting references for local execution and recovery."""
    current: dict | None = None

    def site_values() -> dict:
        nonlocal current
        if current is None:
            from nro.site.configuration import settings

            current = settings()[0]
        return current

    def resolve(item: object) -> object:
        # Records come from JSON, so abc checks match; typing aliases are slow.
        if isinstance(item, abc.Mapping):
            if len(item) == 1 and _CONTAINER_RESOURCE in item:
                identity = item[_CONTAINER_RESOURCE]
                if not isinstance(identity, abc.Mapping) or set(identity) != {"name", "version"}:
                    raise ValueError("Invalid portable container identity")
                name = str(identity["name"])
                version = str(identity["version"])
                from nro.site.configuration import CONTAINER_VERSIONS

                if CONTAINER_VERSIONS.get(name) != version:
                    raise ValueError(f"Unsupported container identity {name!r} version {version!r}")
                if name not in site_values():
                    raise ValueError(f"Container resource {name!r} is not configured")
                return str(site_values()[name])
            if len(item) == 1 and _SITE_SETTING in item:
                name = item[_SITE_SETTING]
                if name not in {"binds", "runtime"}:
                    raise ValueError(f"Unknown portable site setting {name!r}")
                if name == "binds":
                    return list(site_values().get("binds", ()))
                return str(site_values()["runtime"])
            return {key: resolve(member) for key, member in item.items()}
        if isinstance(item, list):
            return [resolve(member) for member in item]
        return item

    return resolve(value)


def _reference_roots(
    project_root: Path,
    *,
    source_project_root: Path | None = None,
) -> ReferenceRoots:
    """Return explicit raw, derivative, and site roots for one public tree."""
    return configured_reference_roots(
        source_project_root or project_root,
        derivative_root=nro_derivative_root(project_root),
    )


def _portable_configuration(
    configuration_class: str,
    configuration: Mapping[str, object],
    roots: ReferenceRoots,
) -> dict:
    """Encode a resolved configuration without changing its scientific fingerprint."""
    resolved = _portable_configuration_values(configuration["resolved"], roots)
    return {
        "id": configuration["id"],
        "fingerprint": configuration["fingerprint"],
        "resolved": resolved,
        "portable_fingerprint": fingerprint(
            {
                "module": configuration_class,
                "config_id": configuration["id"],
                "values": resolved,
            }
        ),
    }


def normalize_portable_ownership_record(
    record: Mapping[str, object],
    *,
    roots: ReferenceRoots,
    configuration_class: str | None = None,
) -> dict:
    """Normalize a version-5 ownership document to the current portable form."""
    if record.get("record_version") != OWNERSHIP_VERSION or record.get("owner") != "nro":
        raise ValueError("unsupported ownership record")
    converted = deepcopy(dict(record))
    configuration = converted.get("configuration")
    if isinstance(configuration, Mapping):
        if configuration_class is None:
            configuration_class = str(converted.get("configuration_class") or "")
        converted["configuration"] = _portable_configuration(
            configuration_class, configuration, roots
        )
    for field in ("artifact_contract", "scientific_contract", "implementation"):
        if field in converted:
            converted[field] = encode_path_values(
                omit_private_path_values(converted[field], roots), roots, public=True
            )
    execution = converted.get("execution")
    if isinstance(execution, Mapping) and "runtime_configuration" in execution:
        converted_execution = dict(execution)
        converted_execution["runtime_configuration"] = _portable_configuration_values(
            converted_execution["runtime_configuration"], roots
        )
        converted["execution"] = converted_execution
    converted["record_fingerprint"] = ownership_record_fingerprint(converted)
    return converted


def _module_argv(command: Iterable[object]) -> list[str]:
    """Remove interpreter and source-snapshot paths from a Python module command."""
    values = [str(value) for value in command]
    if len(values) >= 3 and values[1] == "-m" and values[2].startswith("nro."):
        return values[2:]
    if len(values) >= 6 and Path(values[1]).name == "source_launcher.py":
        for index in range(2, len(values)):
            if values[index].startswith("nro."):
                return values[index:]
    raise ValueError("Ownership recovery requires a Python -m nro command")


def ownership_record_fingerprint(record: Mapping[str, object]) -> str:
    """Hash stable record content while excluding bookkeeping timestamps."""
    selected = {
        key: value
        for key, value in record.items()
        if key not in {"record_fingerprint", "recorded_at", "updated_at"}
    }
    return fingerprint(selected)


def convert_legacy_ownership_record(
    record: Mapping[str, object],
    *,
    roots: ReferenceRoots,
    configuration_class: str | None = None,
) -> dict:
    """Convert one version-4 ownership document to portable version 5."""
    if record.get("record_version") == OWNERSHIP_VERSION:
        return deepcopy(dict(record))
    if record.get("record_version") != LEGACY_OWNERSHIP_VERSION or record.get("owner") != "nro":
        raise ValueError("unsupported ownership record")
    converted = deepcopy(dict(record))
    converted["record_version"] = OWNERSHIP_VERSION
    configuration = converted.get("configuration")
    if isinstance(configuration, Mapping):
        if configuration_class is None:
            configuration_class = str(converted.get("configuration_class") or "")
        converted["configuration"] = _portable_configuration(
            configuration_class, configuration, roots
        )
    for field in ("artifact_contract", "scientific_contract", "implementation"):
        if field in converted:
            converted[field] = encode_path_values(
                omit_private_path_values(converted[field], roots), roots, public=True
            )
    execution = converted.get("execution")
    if isinstance(execution, Mapping):
        converted_execution = dict(execution)
        command = converted_execution.pop("command", None)
        if command is not None:
            converted_execution["module_argv"] = _module_argv(command)
        if "runtime_configuration" in converted_execution:
            converted_execution["runtime_configuration"] = encode_path_values(
                omit_private_path_values(converted_execution["runtime_configuration"], roots),
                roots,
                public=True,
            )
        converted["execution"] = converted_execution
    converted["record_fingerprint"] = ownership_record_fingerprint(converted)
    return normalize_portable_ownership_record(
        converted, roots=roots, configuration_class=configuration_class
    )


def lineage_root(project_root: Path, configuration_class: str, directory_label: str) -> Path:
    """Return the public root assigned to one module lineage."""
    return module_artifact_root(project_root, configuration_class, directory_label)


def analysis_ownership_root(output_root: Path) -> Path:
    """Return the per-project results directory that owns a study analysis's receipts.

    Participant work items write to ``.../analyses/NAME/project-P/sub-S`` and
    project-scope work items to ``.../analyses/NAME/project-P``, outside any
    project's derivatives, so their records live in ``project-P``.
    """
    root = Path(output_root)
    if not root.name.startswith("project-"):
        root = root.parent
    if not root.name.startswith("project-"):
        raise ValueError(f"Study-analysis output root is not below a project directory: {root}")
    return root


def lineage_record_path(
    project_root: Path,
    configuration_class: str,
    directory_label: str,
    *,
    root: Path | None = None,
) -> Path:
    """Return the ownership record for one module lineage.

    ``root`` replaces the derivative lineage root for study analyses.
    """
    base = (
        root
        if root is not None
        else lineage_root(project_root, configuration_class, directory_label)
    )
    return base / OWNERSHIP_DIRECTORY / LINEAGE_RECORD_NAME


def work_item_record_path(
    project_root: Path,
    configuration_class: str,
    directory_label: str,
    module: str,
    key: str,
    *,
    root: Path | None = None,
) -> Path:
    """Return the ownership receipt path for one work item."""
    digest = key.split(":", 1)[-1]
    base = (
        root
        if root is not None
        else lineage_root(project_root, configuration_class, directory_label)
    )
    return base / OWNERSHIP_DIRECTORY / "work_items" / module / f"{digest}.json"


def remove_empty_ownership_root(
    project_root: Path, configuration_class: str, directory_label: str
) -> None:
    """Remove empty ownership and lineage directories after their final receipt."""
    lineage = lineage_root(project_root, configuration_class, directory_label)
    control = lineage / OWNERSHIP_DIRECTORY
    work_items = control / "work_items"
    if work_items.is_dir():
        for module_directory in work_items.iterdir():
            if module_directory.is_dir():
                try:
                    module_directory.rmdir()
                except OSError:
                    pass
        try:
            work_items.rmdir()
        except OSError:
            return
    elif any((control / "work_items").glob("*")):
        return
    (control / LINEAGE_RECORD_NAME).unlink(missing_ok=True)
    try:
        control.rmdir()
    except OSError:
        return
    boundary = module_namespace_root(project_root, configuration_class)
    current = lineage
    while current != boundary:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _lineage_rows(registry: "Registry", lineage_id: int) -> tuple[dict, list[dict]]:
    with registry.connection() as db:
        lineage = dict(
            db.execute("SELECT * FROM module_lineages WHERE id=?", (lineage_id,)).fetchone()
        )
        upstream = [
            dict(row)
            for row in db.execute(
                """
                SELECT dependency.role, parent.configuration_class,
                       parent.config_id, parent.lineage_fingerprint,
                       parent.directory_label
                FROM module_lineage_dependencies dependency
                JOIN module_lineages parent
                  ON parent.id=dependency.upstream_module_lineage_id
                WHERE dependency.module_lineage_id=?
                ORDER BY dependency.role, parent.configuration_class
                """,
                (lineage_id,),
            )
        ]
    return lineage, upstream


@dataclass(frozen=True)
class WorkItemOwnership:
    """Ownership records for one work item and the paths that store them."""

    project_root: Path
    owner_root: Path | None
    root_path: Path
    root_record: dict
    receipt_path: Path
    receipt: dict


_VOLATILE_RECEIPT_FIELDS = frozenset({"recorded_at", "record_fingerprint"})


def write_work_item_ownership(
    registry: "Registry", work_item_id: int, *, attempt_id: int | None = None
) -> Path:
    """Store enough public metadata to recover a work item after registry repair."""
    records = build_work_item_ownership(registry, work_item_id, attempt_id=attempt_id)
    if records.owner_root is None:
        ensure_derivative_dataset(records.project_root, version=application_version())
    records.root_path.parent.mkdir(parents=True, exist_ok=True, mode=0o2775)
    atomic_write_json(
        records.root_path, records.root_record, sort_keys=True, mode=0o664, durable=True
    )
    records.receipt_path.parent.mkdir(parents=True, exist_ok=True, mode=0o2775)
    atomic_write_json(
        records.receipt_path, records.receipt, sort_keys=True, mode=0o664, durable=True
    )
    return records.receipt_path


def work_item_ownership_current(
    registry: "Registry", work_item_id: int, *, attempt_id: int | None = None
) -> bool:
    """Return whether a stored receipt matches what the writer would record now.

    Timestamps and the record fingerprint that covers them are ignored.
    """
    records = build_work_item_ownership(registry, work_item_id, attempt_id=attempt_id)
    try:
        stored = json.loads(records.receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(stored, dict):
        return False

    def stable(record: Mapping) -> dict:
        return {key: value for key, value in record.items() if key not in _VOLATILE_RECEIPT_FIELDS}

    # Compare through JSON so tuples and lists in the built record match storage.
    return stable(stored) == stable(json.loads(json.dumps(records.receipt)))


def build_work_item_ownership(
    registry: "Registry", work_item_id: int, *, attempt_id: int | None = None
) -> WorkItemOwnership:
    """Return the ownership records the writer would store, without writing them."""
    with registry.connection() as db:
        work_item = dict(
            db.execute(
                """
                SELECT item.*, payload.artifact_contract_json, payload.command_json,
                       payload.input_paths_json, lineage.configuration_class, lineage.config_id,
                       lineage.config_fingerprint, lineage.lineage_fingerprint,
                       lineage.resolved_yaml, lineage.directory_label
                FROM work_items item
                JOIN work_item_payloads payload ON payload.work_item_id=item.id
                JOIN module_lineages lineage
                  ON lineage.id=item.module_lineage_id
                WHERE item.id=?
                """,
                (work_item_id,),
            ).fetchone()
        )
        logical_dependencies = [
            str(row[0])
            for row in db.execute(
                """SELECT COALESCE(execution.logical_key, upstream.work_item_key)
                   FROM work_item_dependencies dependency
                   JOIN work_items upstream ON upstream.id=dependency.upstream_work_item_id
                   LEFT JOIN work_item_execution execution
                     ON execution.work_item_id=upstream.id
                   WHERE dependency.work_item_id=?
                   ORDER BY COALESCE(execution.logical_key, upstream.work_item_key)""",
                (work_item_id,),
            )
        ]
    lineage, upstream = _lineage_rows(registry, int(work_item["module_lineage_id"]))
    project_root = registry.paths.bids_root / str(work_item["project"])
    provenance = None
    with registry.connection() as db:
        if attempt_id is None:
            execution = read_execution(db, work_item_id)
        else:
            execution = db.execute(
                """SELECT e.context_json,e.provenance_json
                   FROM attempt_execution e
                JOIN attempts a ON a.id=e.attempt_id WHERE e.attempt_id=? AND a.work_item_id=?""",
                (attempt_id, work_item_id),
            ).fetchone()
            if execution is not None:
                current = db.execute(
                    """SELECT e.logical_key,payload.scientific_contract_json,e.branch
                       FROM work_item_execution e
                       JOIN work_item_execution_payloads payload
                         ON payload.work_item_id=e.work_item_id
                       WHERE e.work_item_id=?""",
                    (work_item_id,),
                ).fetchone()
                execution = dict(execution)
                if current is not None:
                    execution.update(dict(current))
    if execution is not None and not isinstance(execution, dict):
        execution = dict(execution)
    owner_root = None
    if execution is not None:
        from nro.orchestration.execution_context import ExecutionContext

        context = ExecutionContext.from_dict(json.loads(execution["context_json"]))
        project_root = context.paths.output_project(str(work_item["project"]))
        context.require_output(Path(work_item["output_root"]))
        if work_item["configuration_class"] == "analyses":
            owner_root = analysis_ownership_root(Path(work_item["output_root"]))
        provenance = json.loads(execution["provenance_json"])
        from nro.orchestration.branch_store import BranchStore

        scientific = BranchStore(registry.paths.control).registry(str(execution["branch"]))
        with scientific.connection() as db:
            local = db.execute(
                """SELECT id FROM module_lineages
                   WHERE configuration_class=? AND directory_label=?""",
                (work_item["configuration_class"], work_item["directory_label"]),
            ).fetchone()
        if local is None:
            raise ValueError("Branch scientific registry lacks the completed module lineage")
        lineage, upstream = _lineage_rows(scientific, int(local["id"]))
        source_project_root = context.paths.source_project(str(work_item["project"]))
    else:
        source_project_root = registry.paths.bids_root / str(work_item["project"])
    if work_item["configuration_class"] == "analyses" and owner_root is None:
        owner_root = analysis_ownership_root(Path(work_item["output_root"]))
    roots = _reference_roots(project_root, source_project_root=source_project_root)
    now = datetime.now(timezone.utc).isoformat()
    configuration = {
        "id": lineage["config_id"],
        "fingerprint": lineage["config_fingerprint"],
        "resolved": yaml.safe_load(lineage["resolved_yaml"]) or {},
    }
    root_record = {
        "record_version": OWNERSHIP_VERSION,
        "owner": "nro",
        "configuration_class": lineage["configuration_class"],
        "directory_label": lineage["directory_label"],
        "configuration": _portable_configuration(
            str(lineage["configuration_class"]), configuration, roots
        ),
        "lineage_fingerprint": lineage["lineage_fingerprint"],
        "upstream": upstream,
        "updated_at": now,
    }
    if provenance is not None:
        root_record["implementation"] = encode_path_values(
            omit_private_path_values(provenance, roots), roots, public=True
        )
    root_record["record_fingerprint"] = ownership_record_fingerprint(root_record)
    root_path = lineage_record_path(
        project_root,
        str(lineage["configuration_class"]),
        str(lineage["directory_label"]),
        root=owner_root,
    )

    runtime_path = Path(work_item["runtime_config_path"])
    runtime_configuration = yaml.safe_load(runtime_path.read_text(encoding="utf-8")) or {}
    logical_key = str(
        (execution.get("logical_key") if execution is not None else None)
        or work_item["work_item_key"]
    )
    artifact_contract = json.loads(work_item["artifact_contract_json"])
    artifact_contract["dependencies"] = logical_dependencies
    scientific_contract = (
        json.loads(execution["scientific_contract_json"])
        if execution is not None and execution.get("scientific_contract_json") is not None
        else {
            "project": work_item["project"],
            "participant": work_item["participant"],
            **artifact_contract,
        }
    )
    receipt = {
        "record_version": OWNERSHIP_VERSION,
        "owner": "nro",
        "work_item_key": logical_key,
        "module": work_item["module"],
        "project": work_item["project"],
        "participant": work_item["participant"],
        "entities": json.loads(work_item["entities_json"]),
        "scope": work_item["scope"],
        "lineage_fingerprint": lineage["lineage_fingerprint"],
        "directory_label": lineage["directory_label"],
        "artifact_contract": encode_path_values(
            omit_private_path_values(artifact_contract, roots), roots, public=True
        ),
        "scientific_contract": encode_path_values(
            omit_private_path_values(scientific_contract, roots), roots, public=True
        ),
        "execution": {
            # An analysis's specification path is private; recovery rewrites it.
            "module_argv": (
                ["nro.modules.analyses"]
                if work_item["module"] == ANALYSES_CLASS
                else _module_argv(json.loads(work_item["command_json"]))
            ),
            "runtime_configuration": _portable_configuration_values(runtime_configuration, roots),
        },
        "resources": {
            "resource_class": work_item["resource_class"],
            "memory_gb": int(work_item["memory_gb"]),
            "max_memory_gb": int(work_item["max_memory_gb"]),
        },
        "recorded_at": now,
    }
    if provenance is not None:
        receipt["implementation"] = encode_path_values(
            omit_private_path_values(provenance, roots), roots, public=True
        )
    receipt["record_fingerprint"] = ownership_record_fingerprint(receipt)
    receipt_path = work_item_record_path(
        project_root,
        str(lineage["configuration_class"]),
        str(lineage["directory_label"]),
        str(work_item["module"]),
        logical_key,
        root=owner_root,
    )
    return WorkItemOwnership(
        project_root=project_root,
        owner_root=owner_root,
        root_path=root_path,
        root_record=root_record,
        receipt_path=receipt_path,
        receipt=receipt,
    )


def missing_work_item_ownership(
    registry: "Registry", work_item_ids: Iterable[int]
) -> tuple[int, ...]:
    """Return fresh work items whose public recovery records are incomplete."""
    selected = tuple(sorted(set(work_item_ids)))
    if not selected:
        return ()
    rows = []
    with registry.connection() as db:
        for batch in chunks(selected):
            rows.extend(
                dict(row)
                for row in db.execute(
                    f"""SELECT i.id,i.work_item_key,i.module,i.project,i.output_root,
                               c.configuration_class,c.directory_label,ep.context_json,
                               e.logical_key
                        FROM work_items i
                        JOIN module_lineages c ON c.id=i.module_lineage_id
                        LEFT JOIN work_item_execution e ON e.work_item_id=i.id
                        LEFT JOIN work_item_execution_payloads ep ON ep.work_item_id=i.id
                        WHERE i.id IN ({JSON_VALUES})""",
                    (json_values(batch),),
                )
            )
    missing = []
    lineages: dict[Path, bool] = {}
    for row in rows:
        project_root = registry.paths.bids_root / row["project"]
        if row["context_json"]:
            from nro.orchestration.execution_context import ExecutionContext

            context = ExecutionContext.from_dict(json.loads(row["context_json"]))
            project_root = context.paths.output_project(row["project"])
        owner_root = (
            analysis_ownership_root(Path(row["output_root"]))
            if row["configuration_class"] == "analyses"
            else None
        )
        lineage = lineage_record_path(
            project_root, row["configuration_class"], row["directory_label"], root=owner_root
        )
        logical_key = str(row["logical_key"] or row["work_item_key"])
        receipt = work_item_record_path(
            project_root,
            row["configuration_class"],
            row["directory_label"],
            row["module"],
            logical_key,
            root=owner_root,
        )
        lineage_exists = lineages.get(lineage)
        if lineage_exists is None:
            lineage_exists = lineage.is_file()
            lineages[lineage] = lineage_exists
        if not lineage_exists or not receipt.is_file():
            missing.append(row["id"])
    return tuple(missing)


# Work-item record files are small, so reading them is bound by shared
# filesystem latency. A few threads overlap those round trips.
OWNERSHIP_READ_THREADS = 16
OWNERSHIP_READ_CHUNK = 512


def _read_record_text(path: Path) -> str | OSError:
    """Return one record file's text, or the error that prevented reading it."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        return error


@with_site_read_cache
def read_ownership_records(
    bids_root: Path,
    projects: Iterable[str],
    *,
    source_bids_root: Path | None = None,
    studies_root: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict], list[tuple[dict, Path]], list[str]]:
    """Read and resolve ownership records from the selected derivative trees.

    ``studies_root`` also reads study-analysis records below
    ``STUDY/analyses/NAME/project-P``. Site settings are read once for the
    whole scan, not once per record.

    Record files are read concurrently, because on a shared filesystem each
    small file costs several network round trips. Records are still validated
    one at a time, in sorted order. ``progress`` receives the number of work-item
    records handled so far and the total, once after each record.
    """
    lineages: dict[tuple[str, str], dict] = {}
    ambiguous: set[tuple[str, str]] = set()
    work_items: list[tuple[dict, Path]] = []
    errors: list[str] = []

    def read_lineage(
        marker_path: Path,
        configuration_class: str,
        project: str,
        roots,
        receipts: Iterable[tuple[Path, str | OSError]],
    ) -> None:
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            marker = _validate_lineage_record(marker, marker_path, configuration_class, roots=roots)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            errors.append(f"{marker_path}: {error}")
            for _receipt in receipts:
                advance()
            return
        identity = (configuration_class, str(marker["lineage_fingerprint"]))
        previous = lineages.get(identity)
        if previous is not None and str(previous["directory_label"]) != str(
            marker["directory_label"]
        ):
            errors.append(
                "Stored lineage "
                f"{marker['lineage_fingerprint']} has conflicting derivative roots: "
                f"{previous['directory_label']} and {marker['directory_label']}"
            )
            ambiguous.add(identity)
            lineages.pop(identity, None)
        elif identity not in ambiguous and (
            previous is None or str(marker["updated_at"]) > str(previous["updated_at"])
        ):
            lineages[identity] = marker
        for receipt_path, text in receipts:
            try:
                if isinstance(text, OSError):
                    raise text
                receipt = json.loads(text)
                receipt = _validate_work_item_record(
                    receipt,
                    receipt_path,
                    project=project,
                    configuration_class=configuration_class,
                    marker=marker,
                    roots=roots,
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                errors.append(f"{receipt_path}: {error}")
                continue
            finally:
                advance()
            work_items.append((receipt, receipt_path))

    targets: list[tuple[Path, str, str, object]] = []
    for project in projects:
        project_root = Path(bids_root) / project
        source_project_root = Path(source_bids_root or bids_root) / project
        roots = _reference_roots(project_root, source_project_root=source_project_root)
        for configuration_class in CONFIGURATION_CLASSES:
            class_root = module_namespace_root(project_root, configuration_class)
            for marker_path in sorted(
                class_root.glob(f"*/{OWNERSHIP_DIRECTORY}/{LINEAGE_RECORD_NAME}")
            ):
                targets.append((marker_path, configuration_class, project, roots))
        if studies_root is not None:
            for marker_path in sorted(
                Path(studies_root).glob(
                    f"*/analyses/*/project-{project}/{OWNERSHIP_DIRECTORY}/{LINEAGE_RECORD_NAME}"
                )
            ):
                targets.append((marker_path, ANALYSES_CLASS, project, roots))
    receipt_paths = [
        sorted((marker_path.parent / "work_items").glob("*/*.json"))
        for marker_path, *_rest in targets
    ]
    total = sum(len(paths) for paths in receipt_paths)
    handled = 0

    def advance() -> None:
        nonlocal handled
        handled += 1
        if progress is not None:
            progress(handled, total)

    with ThreadPoolExecutor(
        max_workers=OWNERSHIP_READ_THREADS, thread_name_prefix="nro-ownership-read"
    ) as pool:

        def receipts(paths: list[Path]) -> Iterator[tuple[Path, str | OSError]]:
            for start in range(0, len(paths), OWNERSHIP_READ_CHUNK):
                chunk = paths[start : start + OWNERSHIP_READ_CHUNK]
                yield from zip(chunk, pool.map(_read_record_text, chunk))

        for target, paths in zip(targets, receipt_paths, strict=True):
            read_lineage(*target, receipts(paths))
    return list(lineages.values()), work_items, errors


def complete_ownership_records(
    lineage_records: list[dict],
    work_item_records: list[tuple[dict, Path]],
) -> tuple[list[dict], list[tuple[dict, Path]], list[str]]:
    """Select complete lineage roots and their matching work-item receipts."""
    selected_directories = {
        str(record["lineage_fingerprint"]): str(record["directory_label"])
        for record in lineage_records
    }
    known = {str(record["lineage_fingerprint"]) for record in lineage_records}
    incomplete = {
        str(record["lineage_fingerprint"])
        for record in lineage_records
        if any(str(parent["lineage_fingerprint"]) not in known for parent in record["upstream"])
    }
    while True:
        downstream = {
            str(record["lineage_fingerprint"])
            for record in lineage_records
            if str(record["lineage_fingerprint"]) not in incomplete
            and any(
                str(parent["lineage_fingerprint"]) in incomplete for parent in record["upstream"]
            )
        }
        if not downstream:
            break
        incomplete.update(downstream)
    errors = [
        f"Stored lineage {value} lacks a complete upstream lineage chain"
        for value in sorted(incomplete)
    ]
    return (
        [
            record
            for record in lineage_records
            if str(record["lineage_fingerprint"]) not in incomplete
        ],
        [
            record
            for record in work_item_records
            if str(record[0]["lineage_fingerprint"]) in selected_directories
            and str(record[0]["lineage_fingerprint"]) not in incomplete
            and str(record[0]["directory_label"])
            == selected_directories[str(record[0]["lineage_fingerprint"])]
        ],
        errors,
    )


def _validate_lineage_record(
    record: Mapping[str, object],
    path: Path,
    configuration_class: str,
    *,
    roots: ReferenceRoots,
) -> dict:
    version = record.get("record_version")
    if version not in {LEGACY_OWNERSHIP_VERSION, OWNERSHIP_VERSION} or record.get("owner") != "nro":
        raise ValueError("unsupported ownership record")
    if version == OWNERSHIP_VERSION:
        portable_record = record
        if absolute_path_values(record):
            raise ValueError("portable ownership record contains an absolute host path")
        portable_configuration = record.get("configuration")
        if not isinstance(portable_configuration, Mapping):
            raise ValueError("configuration snapshot is missing")
        expected_portable = fingerprint(
            {
                "module": configuration_class,
                "config_id": portable_configuration.get("id"),
                "values": portable_configuration.get("resolved"),
            }
        )
        if portable_configuration.get("portable_fingerprint") != expected_portable:
            raise ValueError("portable configuration fingerprint does not match its snapshot")
        decoded = _resolve_configuration_values(resolve_path_values(deepcopy(dict(record)), roots))
    else:
        portable_record = None
        decoded = deepcopy(dict(record))
    record = decoded
    if record.get("configuration_class") != configuration_class:
        raise ValueError("configuration class does not match its directory")
    if configuration_class == ANALYSES_CLASS:
        return _validate_analysis_lineage(record, path, decoded, portable_record)
    if record.get("directory_label") != path.parent.parent.name:
        raise ValueError("directory label does not match its directory")
    configuration = record.get("configuration")
    if not isinstance(configuration, Mapping) or not isinstance(
        configuration.get("resolved"), Mapping
    ):
        raise ValueError("configuration snapshot is missing")
    if version == LEGACY_OWNERSHIP_VERSION:
        expected_configuration = fingerprint(
            {
                "module": configuration_class,
                "config_id": configuration.get("id"),
                "values": configuration.get("resolved"),
            }
        )
        if configuration.get("fingerprint") != expected_configuration:
            raise ValueError("configuration fingerprint does not match its snapshot")
    elif not isinstance(configuration.get("fingerprint"), str):
        raise ValueError("historical configuration fingerprint is missing")
    upstream = record.get("upstream")
    if not isinstance(upstream, list):
        raise ValueError("upstream lineage list is missing")
    expected_parents = lineage_parents(configuration_class, configuration["resolved"])
    if not all(isinstance(item, Mapping) for item in upstream):
        raise ValueError("upstream lineage entries must be mappings")
    declared = {}
    for parent in upstream:
        if parent.get("configuration_class") != parent.get("role"):
            raise ValueError("upstream lineage has the wrong class or role")
        declared[str(parent.get("configuration_class"))] = str(parent.get("lineage_fingerprint"))
    if not expected_parents and declared:
        raise ValueError("root lineage unexpectedly declares an upstream lineage")
    if len(declared) != len(upstream) or set(declared) != set(expected_parents):
        if len(expected_parents) == 1 and len(upstream) != 1:
            raise ValueError("lineage must declare exactly one upstream lineage")
        raise ValueError("upstream lineage has the wrong class or role")
    expected = fingerprint(
        lineage_identity(configuration_class, str(configuration.get("id")), declared)
    )
    if record.get("lineage_fingerprint") != expected:
        raise ValueError("lineage fingerprint does not match its semantic identity")
    expected_directory = lineage_directory_label(str(configuration.get("id")), expected)
    if record.get("directory_label") != expected_directory:
        raise ValueError(f"lineage directory is nondeterministic; expected {expected_directory}")
    if version == OWNERSHIP_VERSION and portable_record.get(
        "record_fingerprint"
    ) != ownership_record_fingerprint(portable_record):
        raise ValueError("ownership record fingerprint does not match its content")
    return decoded


def _validate_analysis_lineage(
    record: dict,
    path: Path,
    decoded: dict,
    portable_record: Mapping[str, object] | None,
) -> dict:
    """Validate a study analysis's unbound lineage record.

    The record lives in ``STUDY/analyses/NAME/project-P/.nro``, and its
    configuration ID must be ``STUDY/NAME``.
    """
    configuration = record.get("configuration")
    if not isinstance(configuration, Mapping) or not isinstance(
        configuration.get("resolved"), Mapping
    ):
        raise ValueError("configuration snapshot is missing")
    config_id = f"{path.parents[4].name}/{path.parents[2].name}"
    if configuration.get("id") != config_id or path.parents[3].name != "analyses":
        raise ValueError(f"analysis lineage does not match its directory; expected {config_id}")
    if record.get("upstream") != []:
        raise ValueError("analysis lineages have no upstream lineage")
    expected = unbound_lineage_fingerprint(ANALYSES_CLASS, config_id)
    if record.get("lineage_fingerprint") != expected:
        raise ValueError("lineage fingerprint does not match its semantic identity")
    expected_directory = lineage_directory_label(config_id, expected)
    if record.get("directory_label") != expected_directory:
        raise ValueError(f"lineage directory is nondeterministic; expected {expected_directory}")
    if portable_record is not None and portable_record.get(
        "record_fingerprint"
    ) != ownership_record_fingerprint(portable_record):
        raise ValueError("ownership record fingerprint does not match its content")
    return decoded


def _validate_work_item_record(
    record: Mapping[str, object],
    path: Path,
    *,
    project: str,
    configuration_class: str,
    marker: Mapping[str, object],
    roots: ReferenceRoots,
) -> dict:
    version = record.get("record_version")
    if version not in {LEGACY_OWNERSHIP_VERSION, OWNERSHIP_VERSION} or record.get("owner") != "nro":
        raise ValueError("unsupported work-item ownership record")
    if version == OWNERSHIP_VERSION:
        portable_record = record
        if absolute_path_values(record):
            raise ValueError("portable ownership record contains an absolute host path")
        decoded = _resolve_configuration_values(resolve_path_values(deepcopy(dict(record)), roots))
    else:
        decoded = deepcopy(dict(record))
    record = decoded
    if record.get("project") != project:
        raise ValueError("project does not match its derivative tree")
    module = str(record.get("module"))
    from nro.orchestration.catalog import module_descriptor

    if module_descriptor(module).configuration_class != configuration_class:
        raise ValueError("module does not match the recorded configuration class")
    if record.get("lineage_fingerprint") != marker.get("lineage_fingerprint"):
        raise ValueError("work-item and root lineage fingerprints differ")
    entities = record.get("entities")
    if not isinstance(entities, Mapping):
        raise ValueError("work-item entities are missing")
    contract = record.get("artifact_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("artifact contract is missing")
    scientific_contract = record.get("scientific_contract")
    if not isinstance(scientific_contract, Mapping):
        raise ValueError("scientific contract is missing")
    identity_fingerprint = str(record["lineage_fingerprint"])
    expected_key = work_item_key(
        project,
        module,
        identity_fingerprint,
        str(record.get("participant")),
        {str(key): str(value) for key, value in entities.items()},
    )
    if record.get("work_item_key") != expected_key:
        raise ValueError("work-item key does not match its semantic identity")
    if path.stem != expected_key.split(":", 1)[-1]:
        raise ValueError("work-item record filename does not match its key")
    if contract.get("module") != module or contract.get("entities") != dict(
        sorted(entities.items())
    ):
        raise ValueError("artifact contract does not match the work-item identity")
    if (
        scientific_contract.get("module") != module
        or scientific_contract.get("project") != project
        or scientific_contract.get("participant") != record.get("participant")
        or scientific_contract.get("entities") != dict(sorted(entities.items()))
    ):
        raise ValueError("scientific contract does not match the work-item identity")
    output = contract.get("output")
    if not isinstance(output, Mapping):
        raise ValueError("artifact output contract is missing")
    root = Path(str(output.get("root", ""))).resolve()
    configuration_root = path.parents[3].resolve()
    try:
        root.relative_to(configuration_root)
    except ValueError as error:
        raise ValueError("artifact output root lies outside its lineage root") from error
    if not isinstance(record.get("execution"), Mapping):
        raise ValueError("execution snapshot is missing")
    if not isinstance(record.get("resources"), Mapping):
        raise ValueError("resource request is missing")
    if version == OWNERSHIP_VERSION and portable_record.get(
        "record_fingerprint"
    ) != ownership_record_fingerprint(portable_record):
        raise ValueError("ownership record fingerprint does not match its content")
    return decoded


def materialize_work_item_specs(
    registry: "Registry",
    records: Iterable[tuple[dict, Path]],
    lineage_ids: Mapping[str, int],
    *,
    namespace: str | None = None,
) -> tuple[list[WorkItemSpec], list[str]]:
    """Recreate work-item specifications without the originating workflow.

    Namespace recovered runtime snapshots when records belong to a development
    branch. Module-lineage identity excludes mutable configuration content, so
    separate branches cannot safely share that private execution path.
    """
    specs: list[WorkItemSpec] = []
    errors: list[str] = []
    for record, source in records:
        try:
            lineage_fingerprint = str(record["lineage_fingerprint"])
            lineage_id = lineage_ids[lineage_fingerprint]
            contract = record["artifact_contract"]
            output = contract["output"]
            execution = record["execution"]
            resources = record["resources"]
            runtime_path = (
                registry.paths.snapshots
                / "owned-configurations"
                / (namespace or "main")
                / lineage_fingerprint[:16]
                / f"{contract['configuration']}.yml"
            )
            runtime_path.parent.mkdir(parents=True, exist_ok=True, mode=0o2775)
            module_argv = [str(value) for value in execution.get("module_argv", ())]
            if record["module"] == ANALYSES_CLASS:
                # The analysis step reads its specification as JSON and takes
                # the path on its command line.
                runtime_path = runtime_path.with_suffix(".json")
                atomic_write_text(
                    runtime_path,
                    json.dumps(execution["runtime_configuration"], indent=2, sort_keys=True) + "\n",
                    mode=0o664,
                    durable=True,
                )
                module_argv = ["nro.modules.analyses", "--specification", str(runtime_path)]
            else:
                atomic_write_text(
                    runtime_path,
                    yaml.safe_dump(execution["runtime_configuration"], sort_keys=False),
                    mode=0o664,
                    durable=True,
                )
            specs.append(
                WorkItemSpec.create(
                    key=str(record["work_item_key"]),
                    module=str(record["module"]),
                    project=str(record["project"]),
                    participant=str(record["participant"]),
                    entities={str(key): str(value) for key, value in record["entities"].items()},
                    scope=str(record["scope"]),
                    module_lineage_id=lineage_id,
                    config_fingerprint=str(contract["configuration"]),
                    directory_label=str(record["directory_label"]),
                    runtime_config=runtime_path,
                    command=(
                        tuple(str(value) for value in execution["command"])
                        if "command" in execution
                        else (sys.executable, "-m", *module_argv)
                    ),
                    dependencies=tuple(str(value) for value in contract.get("dependencies", ())),
                    input_paths=tuple(Path(value) for value in contract.get("inputs", ())),
                    output_root=Path(output["root"]),
                    output_prefix=output.get("prefix"),
                    expected_outputs=tuple(Path(value) for value in output.get("expected", ())),
                    output_format=str(output["format"]),
                    resource_class=str(resources["resource_class"]),
                    memory_gb=int(resources["memory_gb"]),
                    max_memory_gb=int(resources["max_memory_gb"]),
                    processing=contract.get("processing", {}),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"{source}: {error}")
    return specs, errors

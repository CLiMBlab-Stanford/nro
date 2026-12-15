"""Content-address compiled plans without weakening artifact freshness checks."""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
from typing import Mapping

from nro.definitions.store import fingerprint

PLANNER_CACHE_VERSION = 1
_SOURCE_SUFFIXES = (".json", ".tsv", ".bval", ".bvec", ".nii", ".nii.gz")


def _kind(path: Path) -> str | None:
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        return "nifti-header"
    if name.endswith(_SOURCE_SUFFIXES):
        return "content"
    return None


def _digest(path: Path, kind: str) -> str:
    if kind == "content":
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    opener = gzip.open if path.name.lower().endswith(".nii.gz") else open
    try:
        with opener(path, "rb") as stream:
            header = stream.read(560)
    except (OSError, EOFError):
        with path.open("rb") as stream:
            header = stream.read(560)
    return hashlib.sha256(header).hexdigest()


def _source_files(project_root: Path, subject_dir: Path) -> tuple[Path, ...]:
    """List source files without following directory links or entering derivatives.

    Directory entries report their type from the listing itself, which avoids
    one NFS ``stat`` per file. As before, file links count when they resolve
    to a file, and unreadable subdirectories are skipped.
    """
    files = [path for path in project_root.iterdir() if path.is_file() and _kind(path)]
    pending = [str(subject_dir)]
    while pending:
        try:
            entries = list(os.scandir(pending.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir():
                    if (
                        not entry.is_symlink()
                        and not entry.name.startswith(".")
                        and entry.name != "derivatives"
                    ):
                        pending.append(entry.path)
                elif entry.is_file() and _kind(path := Path(entry.path)):
                    files.append(path)
            except OSError:
                continue
    return tuple(sorted(set(files)))


def _signature(path: Path, kind: str) -> tuple[int, int, int, str, str]:
    for _attempt in range(3):
        before = path.stat()
        digest = _digest(path, kind)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return before.st_size, before.st_mtime_ns, before.st_ctime_ns, kind, digest
    raise RuntimeError(f"Source BIDS file changed while planning: {path}")


def participant_source_manifest(registry, project_root: Path, subject_dir: Path) -> str:
    """Fingerprint source structure, metadata contents, and image headers.

    Cached size and nanosecond modification time avoid reopening unchanged files.
    New or changed metadata are checksummed in full; new or changed images use their
    headers. Workers still assess the concrete artifact inputs independently.
    """
    files = _source_files(project_root, subject_dir)
    read_records = getattr(registry, "planning_file_records", None)
    write_records = getattr(registry, "record_planning_files", None)
    absolute_paths = tuple(str(path.absolute()) for path in files)
    cached = read_records(absolute_paths) if read_records is not None else {}
    records: dict[str, tuple[int, int, int, str, str]] = {}
    changed: dict[str, tuple[int, int, int, str, str]] = {}
    for path, absolute in zip(files, absolute_paths, strict=True):
        kind = _kind(path)
        assert kind is not None
        stat = path.stat()
        existing = cached.get(absolute)
        if existing is not None and existing[:4] == (
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
            kind,
        ):
            record = existing
        else:
            record = _signature(path, kind)
            if record != existing:
                changed[absolute] = record
        records[absolute] = record
    if write_records is not None:
        write_records(changed)
    payload = [
        {
            "path": str(Path(path).relative_to(project_root)),
            "size": record[0],
            "mtime_ns": record[1],
            "ctime_ns": record[2],
            "kind": record[3],
            "digest": record[4],
        }
        for path, record in sorted(records.items())
    ]
    return fingerprint(payload)


def plan_scope_key(
    *,
    project: str,
    participant: str,
    target: str,
    workflow_id: str,
    selected_runs: tuple[str, ...],
    target_pairs: tuple[tuple[str, int], ...],
    analysis_models: tuple[str, ...],
    memory_gb: int,
    max_memory_gb: int,
    froi_definitions: tuple[str, ...] = (),
    isc_definitions: tuple[str, ...] = (),
) -> str:
    """Identify one user-visible participant-planning request."""
    return fingerprint(
        {
            "project": project,
            "participant": participant,
            "target": target,
            "workflow": workflow_id,
            "runs": selected_runs,
            "target_pairs": target_pairs,
            "analysis_models": analysis_models,
            "memory_gb": memory_gb,
            "max_memory_gb": max_memory_gb,
            **({"froi_definitions": froi_definitions} if froi_definitions else {}),
            **({"isc_definitions": isc_definitions} if isc_definitions else {}),
        }
    )


def plan_cache_key(*, scope_key: str, scientific_inputs: Mapping) -> str:
    """Bind a request scope to every input that can change its compiled graph."""
    return fingerprint(
        {
            "planner_cache": PLANNER_CACHE_VERSION,
            "scope": scope_key,
            "scientific_inputs": scientific_inputs,
        }
    )

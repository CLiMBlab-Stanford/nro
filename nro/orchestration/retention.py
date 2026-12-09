"""Resolve run-time retention levels for private WORK intermediates.

A retention level is a non-negative integer. Level 0 keeps no intermediates,
and each higher level keeps a superset of the level below it. ``all`` resolves
to the highest level and keeps every intermediate. Levels never enter a step's
scientific contract, so changing this table changes only which files are kept.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RetentionLevel:
    """One level above 0, defined relative to the level below it.

    The level decides only the step directories that the level below drops.
    With ``mode="keep"`` it keeps the listed steps among them; with
    ``mode="drop"`` it keeps all of them except the listed steps. Steps are
    named by (module, step key).
    """

    mode: Literal["keep", "drop"]
    steps: frozenset[tuple[str, str]]
    description: str


def _steps(module: str, *keys: str) -> frozenset[tuple[str, str]]:
    return frozenset((module, key) for key in keys)


LEVELS: tuple[RetentionLevel, ...] = (
    RetentionLevel(
        mode="keep",
        steps=_steps("func", "marss", "pe-ants", "reg-syn", "synbold-synthesis")
        | _steps("anat", "ants_mni_", "fastsurfer-segmentation", "lesion_synthsr"),
        description=(
            "Keep only intermediates that take tens of minutes or a GPU to recompute."
        ),
    ),
    RetentionLevel(
        mode="drop",
        steps=_steps(
            "func",
            "resample-t1w",
            "resample-mni",
            "ica-aroma-t1w-install",
            "ica-aroma-mni-install",
            "ica-cicada-t1w-install",
            "ica-cicada-mni-install",
            "reg-ref-in-t1-linear",
            "reg-ref-in-t1-affine",
            "sdc-bold-warp",
            "sdc-reference-warp",
            "sdc-fieldmap-hz",
        )
        | _steps("clean", "smooth", "smooth-hemi-L", "smooth-hemi-R"),
        description=(
            "Drop intermediates whose only output a publication step copies to the "
            "public derivatives, and the smoothed inputs of cleaning."
        ),
    ),
)
"""Levels 1 and up, in order. Level ``len(LEVELS) + 1`` keeps everything."""

HIGHEST_LEVEL = len(LEVELS) + 1

DEFAULT_LEVEL = 1
"""The level of a request that names none."""


def parse_retention_level(value: str) -> int:
    """Return the level named by a command-line value.

    ``all`` and integers above the highest level both resolve to the highest
    level. Raise ValueError for anything else.
    """
    text = str(value).strip().lower()
    if text == "all":
        return HIGHEST_LEVEL
    try:
        level = int(text)
    except ValueError:
        raise ValueError(f"Retention level must be a non-negative integer or 'all': {value}")
    if level < 0:
        raise ValueError(f"Retention level must be a non-negative integer or 'all': {value}")
    return min(level, HIGHEST_LEVEL)


def keeps_all(level: int) -> bool:
    """Return whether a level keeps every intermediate."""
    return level >= HIGHEST_LEVEL


def retention_level_from_environment() -> int:
    """Return the level the worker passed in ``NRO_RETENTION_LEVEL``.

    An unset or empty variable means the request named no level, so every
    intermediate is kept.
    """
    value = os.environ.get("NRO_RETENTION_LEVEL", "").strip()
    return parse_retention_level(value) if value else HIGHEST_LEVEL


def keeps_step(module: str, step_key: str | None, level: int) -> bool:
    """Return whether ``level`` keeps the intermediates of one step.

    A step without a step key writes no intermediates of its own, so there is
    nothing to remove.
    """
    if step_key is None or level >= HIGHEST_LEVEL:
        return True
    step = (module, step_key)
    kept = False
    for definition in LEVELS[:level]:
        if not kept:
            listed = step in definition.steps
            kept = listed if definition.mode == "keep" else not listed
    return kept


def removable_work_paths(module: str, work_paths: list[Path], level: int) -> list[Path]:
    """Return the WORK paths of one work item that ``level`` does not keep.

    Level 0 keeps nothing, so every path is returned. Between 0 and the highest
    level, only the step directories that the level drops are returned. Each
    directory is judged by its name as a step key, so a directory left by an
    older layout counts as a step that no level lists. Loose files are kept.
    """
    if level <= 0:
        return list(work_paths)
    if level >= HIGHEST_LEVEL:
        return []
    return [
        child
        for root in work_paths
        if root.is_dir() and not root.is_symlink()
        for child in sorted(root.iterdir())
        if child.is_dir() and not child.is_symlink() and not keeps_step(module, child.name, level)
    ]

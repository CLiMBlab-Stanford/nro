"""Resolve run-time retention levels for private WORK intermediates.

A retention level is a non-negative integer. Level 0 keeps no intermediates,
and each higher level keeps a superset of the level below it. ``all`` resolves
to the highest level and keeps every intermediate. Levels never enter a step's
scientific contract, so changing this table changes only which files are kept.
"""

from __future__ import annotations

POLICY: dict[tuple[str, str], int] = {}
"""Map (module, step key) to the lowest level that keeps that step's files.

Steps that are not listed are kept only at the highest level.
"""

HIGHEST_LEVEL = max(POLICY.values(), default=0) + 1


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

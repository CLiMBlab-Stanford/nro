"""Map the older flat dynconn WORK layout to per-step work directories.

Dynamic connectivity once wrote every intermediate directly into the work
directory. Each step now writes into its own directory, named by step key.
``move`` maps a path relative to the work directory under the flat layout to
its current path, so saved runner contracts keep matching after the move.
"""

from __future__ import annotations

_KEYS = {
    "initialized.complete": "initialize",
    "module-config.json": "configuration",
    "run-eligibility.json": "run-eligibility",
    "low-rank-summary.json": "concatenation",
}


def move(relative: str) -> str:
    """Return the current path of a flat-layout path below the work directory."""
    key = _KEYS.get(relative)
    return relative if key is None else f"{key}/{relative}"

"""Name and classify the columns of nro's functional confounds table.

``nro.modules.func.confounds`` writes these columns, and the cleaning and
first-level modules select from them with regular expressions. Methods
reporting uses the same grammar to translate a selection into prose.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

MOTION_PARAMETERS = tuple(f"trans_{axis}" for axis in "xyz") + tuple(
    f"rot_{axis}" for axis in "xyz"
)
MEAN_SIGNALS = ("white_matter", "csf", "global_signal", "global_gm_signal")
# Suffixes appended to each motion parameter and mean signal, in table order.
EXPANSIONS = ("", "_derivative1", "_power2", "_derivative1_power2")
ACOMPCOR_PREFIX = "a_comp_cor_"
COSINE_PREFIX = "cosine"
SUMMARY_COLUMNS = ("framewise_displacement", "dvars", "dvars_p_value", "dvars_delta_percent")
SPIKE_PREFIXES = (
    "non_steady_state_outlier",
    "extreme_fd_outlier",
    "dvars_outlier",
    "motion_outlier",
)

_EXPANDED = re.compile(
    r"\A(?P<base>"
    + "|".join(MOTION_PARAMETERS + MEAN_SIGNALS)
    + r")(?P<expansion>_derivative1_power2|_derivative1|_power2)?\Z"
)
_INDEXED = re.compile(
    r"\A(?P<prefix>"
    + "|".join(re.escape(p) for p in (ACOMPCOR_PREFIX, COSINE_PREFIX, *SPIKE_PREFIXES))
    + r")(?P<index>\d{2,})\Z"
)


@dataclass(frozen=True)
class ConfoundColumn:
    """The meaning of one confounds-table column.

    ``family`` is ``motion``, ``mean_signal``, ``acompcor``, ``cosine``,
    ``summary``, ``spike``, or ``unknown``. ``base`` names the motion parameter,
    mean signal, summary measure, or spike prefix. ``expansion`` is one of
    ``EXPANSIONS`` for motion and mean-signal columns, and ``index`` numbers
    indexed columns.
    """

    name: str
    family: str
    base: str
    expansion: str = ""
    index: int | None = None


def classify(name: str) -> ConfoundColumn:
    """Return the meaning of a column name, with family ``unknown`` when nro does not write it."""
    if match := _EXPANDED.match(name):
        base = match["base"]
        family = "motion" if base in MOTION_PARAMETERS else "mean_signal"
        return ConfoundColumn(name, family, base, match["expansion"] or "")
    if match := _INDEXED.match(name):
        prefix, index = match["prefix"], int(match["index"])
        family = {ACOMPCOR_PREFIX: "acompcor", COSINE_PREFIX: "cosine"}.get(prefix, "spike")
        return ConfoundColumn(name, family, prefix, index=index)
    if name in SUMMARY_COLUMNS:
        return ConfoundColumn(name, "summary", name)
    return ConfoundColumn(name, "unknown", name)


def column_vocabulary(*, n_acompcor: int, n_cosine: int = 1, n_spikes: int = 1) -> list[str]:
    """Return the confounds-table columns in table order.

    The number of cosine and spike columns depends on each run's duration and
    outliers, so callers choose how many representatives to include.
    """
    columns = [base + suffix for base in MOTION_PARAMETERS + MEAN_SIGNALS for suffix in EXPANSIONS]
    columns += [f"{ACOMPCOR_PREFIX}{i:02d}" for i in range(n_acompcor)]
    columns += [f"{COSINE_PREFIX}{i:02d}" for i in range(n_cosine)]
    columns += list(SUMMARY_COLUMNS)
    columns += [f"{prefix}{i:02d}" for prefix in SPIKE_PREFIXES for i in range(n_spikes)]
    return columns


def select_columns(pattern: str, columns: Iterable[str]) -> list[str]:
    """Return the columns that ``pattern`` matches anywhere in the name, as pandas ``filter`` does."""
    compiled = re.compile(pattern)
    return [name for name in columns if compiled.search(name)]

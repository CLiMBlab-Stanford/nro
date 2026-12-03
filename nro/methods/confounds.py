"""Describe selected confounds-table columns in methods prose.

Columns are grouped by family, and parameters that share the same expansions
are described together. For example, the six motion parameters with their
derivatives and quadratic terms become one phrase instead of 24 names.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from nro.engine.confound_columns import (
    MEAN_SIGNALS,
    MOTION_PARAMETERS,
    SPIKE_PREFIXES,
    classify,
    column_vocabulary,
    select_columns,
)

_NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_SIGNAL_LABELS = {
    "white_matter": "white-matter",
    "csf": "cerebrospinal-fluid",
    "global_signal": "whole-brain",
}
_SUMMARY_LABELS = {
    "framewise_displacement": "framewise displacement [@power2012spurious]",
    "dvars": "DVARS [@afyouni2018dvars]",
    "dvars_p_value": "DVARS p-values [@afyouni2018dvars]",
    "dvars_delta_percent": "DVARS percent signal change [@afyouni2018dvars]",
}
_SPIKE_LABELS = {
    "non_steady_state_outlier": "non-steady-state",
    "extreme_fd_outlier": "extreme framewise-displacement",
    "dvars_outlier": "DVARS",
    "motion_outlier": "motion (extreme framewise-displacement or DVARS)",
}


def _number(count: int) -> str:
    return _NUMBERS[count] if count < len(_NUMBERS) else str(count)


def _join(items: Sequence[str], conjunction: str = "and") -> str:
    if len(items) <= 2:
        return f" {conjunction} ".join(items)
    return ", ".join(items[:-1]) + f", {conjunction} " + items[-1]


def _with_expansions(noun: str, expansions: frozenset[str], *, plural: bool = True) -> str:
    """Attach derivative and quadratic expansions to a noun phrase."""
    their = "their" if plural else "its"
    derivative = "_derivative1" in expansions
    square = "_power2" in expansions
    square_derivative = "_derivative1_power2" in expansions
    if "" not in expansions:
        parts = []
        if derivative:
            parts.append("first temporal derivatives")
        if square:
            parts.append("squares")
        if square_derivative:
            parts.append("squared first temporal derivatives")
        return f"the {_join(parts)} of {noun}"
    parts = []
    if derivative:
        parts.append(
            f"{their} first temporal derivatives" if plural else "its first temporal derivative"
        )
    if square and square_derivative and derivative:
        parts.append("the squares of these terms" if plural else "the squares of both")
    else:
        if square:
            parts.append(f"{their} squares" if plural else "its square")
        if square_derivative:
            parts.append(
                f"the squares of {their} first temporal derivatives"
                if plural
                else "the square of its first temporal derivative"
            )
    return noun if not parts else f"{noun} together with {_join(parts)}"


def _motion_noun(bases: Sequence[str]) -> str:
    chosen = set(bases)
    translations = [b for b in MOTION_PARAMETERS[:3] if b in chosen]
    rotations = [b for b in MOTION_PARAMETERS[3:] if b in chosen]
    if len(chosen) == 6:
        return "the six rigid-body head-motion parameters"
    if len(chosen) == 1:
        (base,) = chosen
        kind = "translation along" if base.startswith("trans") else "rotation about"
        return f"the head-motion parameter for {kind} the {base[-1]} axis"
    parts = []
    for kind, members in (("translation along", translations), ("rotation about", rotations)):
        if members:
            axes = _join([member[-1] for member in members])
            parts.append(f"{kind} the {axes} {'axis' if len(members) == 1 else 'axes'}")
    return "the head-motion parameters for " + _join(parts)


def _signal_noun(bases: Sequence[str]) -> list[str]:
    phrases = []
    plain = [_SIGNAL_LABELS[b] for b in MEAN_SIGNALS if b in bases and b in _SIGNAL_LABELS]
    if plain:
        noun = "signal" if len(plain) == 1 else "signals"
        phrases.append(f"the mean {_join(plain)} {noun}")
    if "global_gm_signal" in bases:
        phrases.append(
            "the mean cerebral-cortex signal (the average over FreeSurfer cortical voxels, "
            "each scaled to unit variance)"
        )
    return phrases


def _grouped(columns: Sequence[Any], family: str) -> list[tuple[list[str], frozenset[str]]]:
    """Group a family's bases by their set of expansions, in table order."""
    expansions: dict[str, set[str]] = {}
    for column in columns:
        if column.family == family:
            expansions.setdefault(column.base, set()).add(column.expansion)
    order = MOTION_PARAMETERS if family == "motion" else MEAN_SIGNALS
    groups: dict[frozenset[str], list[str]] = {}
    for base in order:
        if base in expansions:
            groups.setdefault(frozenset(expansions[base]), []).append(base)
    return [(bases, key) for key, bases in groups.items()]


def describe_regressors(
    names: Iterable[str], *, cosine_high_pass_hz: float | None = None
) -> list[str]:
    """Return one noun phrase per confound family among ``names``, in table order.

    Phrases may contain citation markup for the methods templates. Columns
    that nro does not write are named literally.
    """
    columns = [classify(name) for name in dict.fromkeys(names)]
    phrases: list[str] = []
    for bases, expansions in _grouped(columns, "motion"):
        phrases.append(_with_expansions(_motion_noun(bases), expansions, plural=len(bases) > 1))
    for bases, expansions in _grouped(columns, "mean_signal"):
        for noun in _signal_noun(bases):
            plural = noun.endswith("signals")
            phrases.append(_with_expansions(noun, expansions, plural=plural))
    components = sorted(c.index for c in columns if c.family == "acompcor")
    if components:
        count = len(components)
        leading = components == list(range(count))
        noun = "component" if count == 1 else "components"
        phrases.append(
            f"the {'first ' if leading else ''}{_number(count)} anatomical CompCor {noun} "
            "[@behzadi2007compcor]"
        )
    if any(c.family == "cosine" for c in columns):
        cutoff = "" if cosine_high_pass_hz is None else f" below {cosine_high_pass_hz:g} Hz"
        phrases.append(f"discrete cosine basis regressors modeling drift{cutoff}")
    phrases.extend(_SUMMARY_LABELS[c.base] for c in columns if c.family == "summary")
    spikes = [p for p in SPIKE_PREFIXES if any(c.base == p for c in columns)]
    if spikes:
        phrases.append(
            "one-hot regressors for "
            + _join([_SPIKE_LABELS[p] for p in spikes])
            + " outlier frames"
        )
    unknown = [c.name for c in columns if c.family == "unknown"]
    if unknown:
        noun = "column" if len(unknown) == 1 else "columns"
        phrases.append(f"the confound {noun} {_join(unknown)}")
    return phrases


def describe_outliers(names: Iterable[str]) -> list[str]:
    """Return adjectives for the outlier kinds among ``names``, such as ``non-steady-state``.

    Motion outliers are the union of extreme framewise-displacement and DVARS
    outliers, so they are named only when one of those two is absent.
    """
    bases = {classify(name).base for name in names}
    if {"extreme_fd_outlier", "dvars_outlier"} <= bases:
        bases.discard("motion_outlier")
    return [_SPIKE_LABELS[prefix] for prefix in SPIKE_PREFIXES if prefix in bases]


def _functional_confounds(workflow: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return dict(workflow.get("func", {}).get("confounds") or {})


def _selection(
    regressors: Iterable[str],
    mask: Iterable[str],
    workflow: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    masked = list(dict.fromkeys(mask))
    cutoff = _functional_confounds(workflow).get("cosine_high_pass_hz")
    return {
        "regressors": describe_regressors(
            [name for name in regressors if name not in set(masked)],
            cosine_high_pass_hz=None if cutoff is None else float(cutoff),
        ),
        "outliers": describe_outliers(masked),
    }


def recorded_selection(
    regressors: Iterable[str],
    mask: Iterable[str],
    workflow: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Describe confound columns that derivatives record as selected.

    ``regressors`` and ``mask`` pool the recorded nuisance and temporal-mask
    columns across runs. Columns in the mask censor frames and are left out of
    the regressors, because they are zero on every retained frame.
    """
    return _selection(list(dict.fromkeys(regressors)), mask, workflow)


def configured_selection(
    confounds_regex: str,
    temporal_mask_regex: str,
    workflow: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Describe the columns that a module's patterns would select from nro's confounds table.

    Used when no derivative records its selection, as in a preview. The
    table's columns are fixed by the functional configuration, apart from the
    number of cosine and spike columns, which does not change the description.
    """
    vocabulary = column_vocabulary(
        n_acompcor=int(_functional_confounds(workflow).get("n_acompcor", 0))
    )
    return _selection(
        select_columns(confounds_regex, vocabulary),
        select_columns(temporal_mask_regex, vocabulary),
        workflow,
    )

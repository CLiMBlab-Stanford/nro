"""Default group statistics over participant fROI values.

Each test family is one evaluation map or one declared comparison, tested in
every parcel. Corrections adjust p across the parcels of a family.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats

from .inference import adjust_p

STATISTICS_COLUMNS = (
    "parcel",
    "test",
    "kind",
    "n",
    "mean",
    "sd",
    "sem",
    "t",
    "dof",
    "p",
    "p_corrected",
    "correction",
)


def _one_sample(values: list[float]) -> dict:
    array = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    n = int(array.size)
    mean = float(array.mean()) if n else math.nan
    sd = float(array.std(ddof=1)) if n > 1 else math.nan
    sem = sd / math.sqrt(n) if n > 1 else math.nan
    if n > 1 and sd > 0:
        t = mean / sem
        p = float(2 * stats.t.sf(abs(t), n - 1))
    else:
        t, p = math.nan, math.nan
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "t": t,
        "dof": n - 1 if n > 1 else math.nan,
        "p": p,
    }


def group_statistics(rows: list[dict], comparisons: list[dict], correction: str) -> list[dict]:
    """Return one-sample and paired t-test rows for each parcel.

    ``rows`` holds participant values with ``participant``, ``parcel``,
    ``evaluation``, and ``value`` keys. A participant with a NaN value is left
    out of that test. A paired comparison uses participants with finite values
    for both maps. Tests are two-sided against zero.
    """
    values: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    parcels: list[str] = []
    evaluations: list[str] = []
    for row in rows:
        values[(row["parcel"], row["evaluation"])][row["participant"]] = float(row["value"])
        parcels.append(row["parcel"])
        evaluations.append(row["evaluation"])
    parcels = list(dict.fromkeys(parcels))
    evaluations = list(dict.fromkeys(evaluations))
    families: list[tuple[str, str, str, list[float]]] = []
    for label in evaluations:
        for parcel in parcels:
            families.append((parcel, label, "evaluation", list(values[(parcel, label)].values())))
    for comparison in comparisons:
        for parcel in parcels:
            first = values[(parcel, comparison["first"])]
            second = values[(parcel, comparison["second"])]
            differences = [
                first[participant] - second[participant]
                for participant in first
                if participant in second
                and math.isfinite(first[participant])
                and math.isfinite(second[participant])
            ]
            families.append((parcel, comparison["name"], "comparison", differences))
    result = []
    for parcel, test, kind, sample in families:
        result.append({"parcel": parcel, "test": test, "kind": kind, **_one_sample(sample)})
    for key in dict.fromkeys((row["kind"], row["test"]) for row in result):
        family = [row for row in result if (row["kind"], row["test"]) == key]
        adjusted = adjust_p(np.array([row["p"] for row in family]), correction)
        for row, value in zip(family, adjusted, strict=True):
            row["p_corrected"] = float(value)
            row["correction"] = correction
    return result

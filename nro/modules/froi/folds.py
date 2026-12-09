"""Plan cross-validation folds and rebuild contrast maps over a subset of runs.

`contrasts` records, for each published summary, a recipe over its run fits and
the run fits themselves. Both are keyed by the BIDS run stem, so two models fit
to the same run share a key. A fold leaves out one run: its selection map pools
every other run with the `contrasts` recipe, and evaluation maps that read the
same runs use only the left-out run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nro.engine.linear_estimates import evaluate_maps, recipe_runs, restrict_recipe


class FoldError(ValueError):
    """Cross-validation is impossible for this participant's runs."""


@dataclass(frozen=True)
class Fold:
    """One selection/evaluation split.

    ``held_out`` is None for the single fold of an analysis without
    cross-validation. Then both sides use every run.
    """

    held_out: str | None
    selection_runs: frozenset[str]

    def evaluation_runs(self, runs: frozenset[str]) -> frozenset[str]:
        """Return the runs an evaluation map built from ``runs`` uses in this fold.

        The result excludes every selection run, so it is empty when the map
        cannot be evaluated independently in this fold.
        """
        if self.held_out is None:
            return runs
        return runs - self.selection_runs


def plan_folds(
    selection: frozenset[str], evaluations: list[frozenset[str]], crossvalidate: str
) -> tuple[Fold, ...]:
    """Return the folds for one participant.

    ``selection`` holds the runs behind the selection map, and ``evaluations``
    the runs behind each contrast evaluation map. Network maps have no runs and
    are left out. ``auto`` uses leave-one-run-out when selection and any
    evaluation map share a run, and one fold over all runs otherwise.

    Raises:
        FoldError: Leave-one-run-out was needed or requested but the selection
            map has fewer than two runs.
    """
    shared = selection & frozenset().union(*evaluations) if evaluations else frozenset()
    if crossvalidate == "none" or (crossvalidate == "auto" and not shared):
        return (Fold(None, selection),)
    if len(selection) < 2:
        raise FoldError("Leave-one-run-out selection needs at least two runs")
    held_out = sorted(shared) if shared else sorted(selection)
    return tuple(Fold(run, selection - {run}) for run in held_out)


def evaluate_subset(
    recipe: dict, sources: dict, runs: frozenset[str], *, block_size: int
) -> dict[str, np.ndarray] | None:
    """Evaluate a contrast recipe as if only ``runs`` had been fitted.

    Returns effect, variance, t, and DOF maps, or None when the remaining runs
    cannot estimate the contrast.
    """
    restricted = restrict_recipe(recipe, runs)
    if restricted is None:
        return None
    used = {key: sources[key] for key in recipe_runs(restricted)}
    return evaluate_maps(restricted, used, block_size=block_size)


def record_runs(record: dict) -> frozenset[str]:
    """Return the run keys behind one published `contrasts` record."""
    return recipe_runs(record["recipe"])


def find_record(manifest: dict, contrast: str) -> dict | None:
    """Return the summary record for ``contrast`` in a `contrasts` node manifest."""
    matches = [record for record in manifest.get("records", []) if record["name"] == contrast]
    if len(matches) > 1:
        raise ValueError(f"Contrast {contrast} has several records in one node manifest")
    return matches[0] if matches else None

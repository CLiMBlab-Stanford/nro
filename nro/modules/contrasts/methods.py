"""Methods-report context for first-level task models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nro.engine.io import read_public_json
from nro.engine.targets import is_surface_space
from nro.methods.confounds import configured_selection, recorded_selection
from nro.methods.context import ManifestRecord, ModuleMethods, lookup, participants

TITLE = "First-level models"
CONTEXT_VERSION = 1

CONTEXT_FIELDS = {
    "observed": "boolean",
    "participants": "integer",
    "models": "string_list",
    "spaces": "string_list",
    "smoothing_mm": "string_list",
    "surface_smoothing": "boolean",
    "volume_smoothing": "boolean",
    "hrfs": "string_list",
    "runs": "integer",
    "omitted_runs": "integer",
    "input_filter": "boolean",
    "confound_regressors": "string_list",
    "outlier_kinds": "string_list",
    "nuisance_variance_explained": "number",
    "minimum_temporal_rank": "integer",
    "minimum_temporal_rank_fraction": "number",
    "precision_weighting": "boolean",
    "ar1": "boolean",
    "ar_grid": "string_list",
}

CONFIGURATION_FIELDS = {
    "input_filter": "input_filter",
    "confounds_regex": "confound_regressors",
    "temporal_mask_regex": "outlier_kinds",
    "nuisance_variance_explained": "nuisance_variance_explained",
    "minimum_temporal_rank": "minimum_temporal_rank",
    "minimum_temporal_rank_fraction": "minimum_temporal_rank_fraction",
    "aggregation_weighting": "precision_weighting",
    "noise_model": "ar1",
    "ar_grid": "ar_grid",
}

_EXECUTION = "Execution environment; images are listed in the software table."
METHODS_SILENT = {
    "markup": "Selects source markup; its effects are reported through observed counts.",
    "wb_command": "Execution environment.",
    "container.image": "Reported in the software table.",
    **{
        f"container.{name}": _EXECUTION
        for name in ("bind", "cleanenv", "home", "inner_setup", "no_container")
    },
}

_HRF_NAMES = {"spm": "SPM", "glover": "Glover"}


def _hrfs(document: Mapping[str, Any]) -> set[str]:
    nodes = document.get("Nodes") or ()
    if not nodes:
        return set()
    rules = lookup(nodes[0], "Model.Software.nro", {}) or {}
    values = {rules.get("default_hrf"), *dict(rules.get("hrf_overrides") or {}).values()}
    return {_HRF_NAMES[value] for value in values if value in _HRF_NAMES}


def _recorded_confounds(manifests: Sequence[ManifestRecord]) -> tuple[list[str], list[str]] | None:
    """Pool the nuisance and temporal-mask columns recorded by fitted runs.

    Each completion manifest lists its run-level node manifests among its public
    outputs, and each fitted run records its columns in ``design_metadata``.
    Returns None when no readable run manifest records them.
    """
    nuisance: list[str] = []
    mask: list[str] = []
    found = False
    read: set[str] = set()
    for record in manifests:
        for path in record.data.get("public_outputs") or ():
            path = str(path)
            if path in read or not path.endswith("_manifest.json"):
                continue
            read.add(path)
            try:
                design = read_public_json(Path(path)).get("design_metadata")
            except (OSError, ValueError):
                continue
            if not isinstance(design, Mapping) or "NuisanceCandidates" not in design:
                continue
            found = True
            nuisance.extend(str(name) for name in design.get("NuisanceCandidates") or ())
            mask.extend(str(name) for name in design.get("TemporalMaskColumns") or ())
    return (nuisance, mask) if found else None


def methods(
    configuration: Mapping[str, Any],
    manifests: Sequence[ManifestRecord],
    *,
    workflow: Mapping[str, Mapping[str, Any]],
) -> ModuleMethods:
    """Summarize the estimator configuration and fresh work-item completion manifests.

    A run counts once per participant even when several models, spaces, or
    smoothing levels fit it. A run omitted in one target and fitted in another
    counts as fitted.
    """
    models: set[str] = set()
    spaces: set[str] = set()
    smoothing: set[float] = set()
    hrfs: set[str] = set()
    runs: set[tuple[str, str, str]] = set()
    omitted: set[tuple[str, str, str]] = set()
    fitted: set[tuple[str, str, str]] = set()
    smoothed: set[str] = set()
    for record in manifests:
        data = record.data
        owner = (record.entities.get("project", ""), record.entities.get("participant", ""))
        if data.get("model"):
            models.add(str(data["model"]))
        if data.get("space"):
            spaces.add(str(data["space"]))
        if data.get("smoothing") is not None:
            smoothing.add(float(data["smoothing"]))
            if float(data["smoothing"]) > 0 and data.get("space"):
                smoothed.add(str(data["space"]))
        hrfs |= _hrfs(data.get("model_document") or {})
        recorded = {str(run) for run in dict(lookup(data, "input_denoising.runs", {}) or {})}
        whole = {
            str(item["run"])
            for item in data.get("omissions") or ()
            if item.get("contrast") is None and item.get("run")
        }
        runs |= {(*owner, run) for run in recorded | whole}
        omitted |= {(*owner, run) for run in whole}
        fitted |= {(*owner, run) for run in recorded - whole}
    recorded = _recorded_confounds(manifests)
    selection = (
        recorded_selection(*recorded, workflow)
        if recorded is not None
        else configured_selection(
            str(configuration["confounds_regex"]),
            str(configuration["temporal_mask_regex"]),
            workflow,
        )
    )
    context = {
        "observed": bool(manifests),
        "participants": participants(manifests),
        "models": sorted(models),
        "spaces": sorted(spaces),
        "smoothing_mm": [f"{value:g}" for value in sorted(smoothing)],
        "surface_smoothing": any(is_surface_space(space) for space in smoothed),
        "volume_smoothing": any(not is_surface_space(space) for space in smoothed),
        "hrfs": sorted(hrfs),
        "runs": len(runs),
        "omitted_runs": len(omitted - fitted),
        "input_filter": bool(configuration.get("input_filter")),
        "confound_regressors": selection["regressors"],
        "outlier_kinds": selection["outliers"],
        "nuisance_variance_explained": float(configuration["nuisance_variance_explained"]),
        "minimum_temporal_rank": int(configuration["minimum_temporal_rank"]),
        "minimum_temporal_rank_fraction": float(configuration["minimum_temporal_rank_fraction"]),
        "precision_weighting": configuration["aggregation_weighting"] == "precision",
        "ar1": configuration["noise_model"] == "ar1",
        "ar_grid": [f"{float(value):g}" for value in configuration["ar_grid"]],
    }
    # Workbench surface smoothing runs in the QuNex image; a preview cannot rule it out.
    images = ("qunex",) if context["surface_smoothing"] or not manifests else ()
    return ModuleMethods(context=context, images=images)

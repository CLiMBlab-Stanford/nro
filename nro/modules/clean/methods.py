"""Methods-report context for nuisance regression and temporal filtering."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nro.engine.io import read_public_json
from nro.methods.confounds import configured_selection, recorded_selection
from nro.methods.context import ManifestRecord, ModuleMethods, participants

TITLE = "Denoising"
CONTEXT_VERSION = 2

CONTEXT_FIELDS = {
    "observed": "boolean",
    "runs": "integer",
    "participants": "integer",
    "spaces": "string_list",
    "smoothing_mm": "string_list",
    "confound_regressors": "string_list",
    "outlier_kinds": "string_list",
    "min_trs": "integer",
    "gm_mask_threshold": "number",
    "high_pass_hz": "number",
    "low_pass_hz": "number",
    "detrend": "boolean",
    "standardize": "boolean",
    "regress_out_task": "boolean",
    "task_annotation": "string",
    "nuisance_variance_explained": "number",
    "minimum_temporal_rank": "integer",
    "minimum_temporal_rank_fraction": "number",
}

CONFIGURATION_FIELDS = {
    "confounds_regex": "confound_regressors",
    "temporal_mask_regex": "outlier_kinds",
    "min_trs": "min_trs",
    "gm_mask_threshold": "gm_mask_threshold",
    "high_pass": "high_pass_hz",
    "low_pass": "low_pass_hz",
    "detrend": "detrend",
    "standardize": "standardize",
    "regress_out_task": "regress_out_task",
    "task_annotation": "task_annotation",
    "nuisance_variance_explained": "nuisance_variance_explained",
    "minimum_temporal_rank": "minimum_temporal_rank",
    "minimum_temporal_rank_fraction": "minimum_temporal_rank_fraction",
}

METHODS_SILENT = {
    **{
        f"container.{name}": "Execution environment; images are listed in the software table."
        for name in ("bind", "cleanenv", "home", "image", "inner_setup", "no_container")
    },
    "markup": "Selects source markup; its effects are reported through observed counts.",
    "wb_command": "Workbench executable name inside the container.",
}


_CONFOUNDS_SIDECAR = "_desc-confounds_timeseries.json"


def _recorded_confounds(manifests: Sequence[ManifestRecord]) -> tuple[list[str], list[str]] | None:
    """Pool the nuisance and temporal-mask columns that cleaned runs published.

    Each run publishes the confounds it used with a JSON sidecar. Newer sidecars
    name the two sets in ``TemporalMask.NuisanceColumns`` and
    ``TemporalMask.TemporalMaskColumns``. Older ones list every published
    column in ``Columns``, so the run's recorded patterns split them, as
    cleaning itself selected them. Returns None when no sidecar is readable.
    """
    nuisance: list[str] = []
    mask: list[str] = []
    found = False
    for record in manifests:
        configuration = record.data.get("configuration") or {}
        for path in record.data.get("public_outputs") or ():
            if not str(path).endswith(_CONFOUNDS_SIDECAR):
                continue
            try:
                sidecar = read_public_json(Path(str(path)))
            except (OSError, ValueError):
                continue
            temporal = sidecar.get("TemporalMask") or {}
            if temporal.get("NuisanceColumns") is not None:
                nuisance.extend(map(str, temporal["NuisanceColumns"]))
                mask.extend(map(str, temporal.get("TemporalMaskColumns") or ()))
            elif isinstance(sidecar.get("Columns"), list) and configuration:
                columns = [str(name) for name in sidecar["Columns"]]
                confounds = re.compile(str(configuration["confounds_regex"]))
                outliers = re.compile(str(configuration["temporal_mask_regex"]))
                nuisance.extend(name for name in columns if confounds.search(name))
                mask.extend(name for name in columns if outliers.search(name))
            else:
                continue
            found = True
    return (nuisance, mask) if found else None


def methods(
    configuration: Mapping[str, Any],
    manifests: Sequence[ManifestRecord],
    *,
    workflow: Mapping[str, Mapping[str, Any]],
) -> ModuleMethods:
    """Summarize the cleaning configuration and its fresh run manifests."""
    spaces = sorted(
        {str(record.data.get("space")) for record in manifests if record.data.get("space")}
    )
    smoothing = [
        f"{value:g}"
        for value in sorted(
            {
                float(record.data["smoothing_fwhm_mm"])
                for record in manifests
                if record.data.get("smoothing_fwhm_mm") is not None
            }
        )
    ]
    runs = {
        (
            record.entities.get("project"),
            record.entities.get("participant"),
            record.data.get("run_stem"),
        )
        for record in manifests
    }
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
        "runs": len(runs),
        "participants": participants(manifests),
        "spaces": spaces,
        "smoothing_mm": smoothing,
        "confound_regressors": selection["regressors"],
        "outlier_kinds": selection["outliers"],
        "min_trs": int(configuration["min_trs"]),
        "gm_mask_threshold": float(configuration["gm_mask_threshold"]),
        "high_pass_hz": float(configuration["high_pass"]),
        "low_pass_hz": float(configuration["low_pass"]),
        "detrend": bool(configuration["detrend"]),
        "standardize": bool(configuration["standardize"]),
        "regress_out_task": bool(configuration["regress_out_task"]),
        "task_annotation": str(configuration.get("task_annotation", "none")),
        "nuisance_variance_explained": float(configuration["nuisance_variance_explained"]),
        "minimum_temporal_rank": int(configuration["minimum_temporal_rank"]),
        "minimum_temporal_rank_fraction": float(configuration["minimum_temporal_rank_fraction"]),
    }
    return ModuleMethods(context=context, images=("qunex",))

"""Methods-report context for functional regions of interest."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nro.methods.context import ManifestRecord, ModuleMethods, participants

from .definitions import parse_source

TITLE = "Functional regions of interest"
CONTEXT_VERSION = 1

CONTEXT_FIELDS = {
    "observed": "boolean",
    "participants": "integer",
    "spaces": "string_list",
    "smoothing_mm": "string_list",
    "analyses": "list",
}

CONFIGURATION_FIELDS: dict[str, str] = {}

METHODS_SILENT = {
    "markup": "Selects source markup; its effects are reported through observed counts.",
}

_PARCEL_SETS = {
    "language": "the EvLab language parcels",
    "md": "the EvLab multiple-demand parcels",
    "tom": "the Saxe lab theory-of-mind regions",
}


def _source_phrase(text: str) -> str:
    source = parse_source(text)
    if source.module == "networks":
        return f"the participant's {source.network} network map"
    node = "" if source.node == "subject" else f" at the {source.node} level"
    return f"the {source.contrast} contrast of model {source.model}{node}"


def _criterion(criterion: Mapping[str, Any], statistic: str, sign: str) -> str:
    """Describe how locations were selected, in words for one sentence."""
    score = {"positive": statistic, "negative": f"negative {statistic}"}.get(
        sign, f"absolute {statistic}"
    )
    ((kind, setting),) = criterion.items()
    if kind == "top_percent":
        return f"the top {setting:g}% of locations by {score}"
    if kind == "top_count":
        return f"the {setting} locations with the highest {score}"
    if kind == "p":
        correction = {
            "fdr": "FDR-corrected ",
            "holm": "Holm-corrected ",
            "bonferroni": "Bonferroni-corrected ",
        }
        return (
            f"locations with {correction.get(setting['correction'], 'uncorrected ')}"
            f"p < {setting['value']:g} for {score}"
        )
    text = f"locations whose {score} exceeded {setting['value']:g}"
    floors = []
    if "minimum_percent" in setting:
        floors.append(f"{setting['minimum_percent']:g}% of the region")
    if "minimum_count" in setting:
        floors.append(f"{setting['minimum_count']} locations")
    if floors:
        text += (
            ", relaxed when necessary to keep the top-scoring "
            + " or ".join(floors)
            + (", whichever was larger" if len(floors) == 2 else "")
        )
    return text


def _analysis(identifier: str, definition: Mapping[str, Any]) -> dict[str, Any]:
    select = definition["select"]
    parcels = definition.get("parcels")
    statistic = {"membership": "membership value", "effect": "effect"}.get(
        select["statistic"], f"{select['statistic']} statistic"
    )
    return {
        "id": identifier,
        "selection": _source_phrase(select["source"]),
        "network_selection": parse_source(select["source"]).module == "networks",
        "criterion": _criterion(select["criterion"], statistic, select["sign"]),
        "crossvalidate": select["crossvalidate"],
        "parcels": _PARCEL_SETS.get(parcels, "") if parcels else "",
        "parcel_set": parcels or "",
        "continuous": definition["weighting"] == "continuous",
        "evaluations": [_source_phrase(e["source"]) for e in definition["evaluate"]],
        "comparisons": list(definition.get("compare") or ()),
        "correction": definition["correction"],
    }


def methods(
    configuration: Mapping[str, Any],
    manifests: Sequence[ManifestRecord],
    *,
    workflow: Mapping[str, Mapping[str, Any]],
) -> ModuleMethods:
    """Describe each fROI definition recorded by fresh participant manifests.

    Analyses come from the definitions recorded in the manifests, so a preview
    without manifests reports none.
    """
    del configuration, workflow
    subject = [record for record in manifests if record.entities.get("participant")]
    definitions: dict[str, Mapping[str, Any]] = {}
    for record in manifests:
        if record.data.get("froi") and isinstance(record.data.get("definition"), Mapping):
            definitions.setdefault(str(record.data["froi"]), record.data["definition"])
    contributing = [record for record in subject if record.data.get("participants")]
    context = {
        "observed": bool(contributing),
        "participants": participants(contributing),
        "spaces": sorted({str(r.data["space"]) for r in subject if r.data.get("space")}),
        "smoothing_mm": [
            f"{value:g}"
            for value in sorted(
                {
                    float(r.data["smoothing_fwhm_mm"])
                    for r in subject
                    if r.data.get("smoothing_fwhm_mm") is not None
                }
            )
        ],
        "analyses": [_analysis(key, definitions[key]) for key in sorted(definitions)],
    }
    return ModuleMethods(context=context)

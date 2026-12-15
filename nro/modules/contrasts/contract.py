"""Semantic publication requirements for first-level statistics."""

from copy import deepcopy
from pathlib import Path

from nro.definitions.schema import scientific_values
from nro.definitions.store import fingerprint
from nro.engine.artifact_metadata import (
    metadata_contract_compatible,
    validate_metadata_fields,
)
from nro.engine.cifti import (
    INDEXED_CIFTI_SCHEMA,
    indexed_cifti_sidecar,
    validate_indexed_cifti_sidecar,
)


def definition_fingerprint(definition: dict) -> str:
    """Hash a model/configuration snapshot and, for summaries, its selected runs."""
    result = fingerprint({"model": definition["model"], "config": definition["config"]})
    if "runs" in definition:
        result = fingerprint({"definition": result, "runs": definition["runs"]})
    return result


def estimation_fingerprint(model: dict, config: dict) -> str:
    """Identify the temporal GLM independently of requested contrasts."""
    model = deepcopy(model)
    run = model["Nodes"][0]
    run.pop("Contrasts", None)
    rules = run["Model"]["Software"]["nro"]
    rules.pop("internal_contrasts", None)
    rules.pop("aggregation_weighting", None)
    model["Nodes"] = [run]
    model["Edges"] = []
    fit_config = dict(scientific_values("contrasts", config))
    fit_config.pop("aggregation_weighting", None)
    return fingerprint({"model": model, "config": fit_config})


def response_scaling_metadata() -> dict:
    """Describe response and HRF scaling used by every first-level fit."""

    return {
        "ResponseScaling": {
            "Method": "temporal-mean-percent-signal-change",
            "ReferenceFrames": "retained",
            "TargetMean": 100,
            "Centered": True,
            "EffectAndStandardErrorUnits": "percentage points per source-predictor unit",
            "VarianceUnits": "squared percentage points per squared source-predictor unit",
        },
        "HRFNormalization": {
            "CanonicalKernel": "discrete-unit-sum",
            "ZeroDurationEvents": "unit-area impulse",
        },
    }


def _matches_definition(manifest: dict, expected: dict) -> bool:
    from .compiler import canonical_model_document

    recorded = {
        **expected,
        "model": manifest["model_document"],
        "config": manifest["configuration"],
    }
    # Verify the saved fingerprint before normalization. For summaries this
    # also checks that the expected run selection matches the recorded fit.
    if definition_fingerprint(recorded) != manifest["definition_fingerprint"]:
        return False
    recorded["model"] = canonical_model_document(recorded["model"])
    expected = {**expected, "model": canonical_model_document(expected["model"])}
    recorded["config"] = scientific_values("contrasts", recorded["config"])
    expected["config"] = scientific_values("contrasts", expected["config"])
    return definition_fingerprint(recorded) == definition_fingerprint(expected)


def contrasts_output_contract() -> dict:
    """Describe the substantive estimator, covariance and omission contracts."""
    return {
        "layout": "subject-task-level-model-target-v5",
        "temporal_filtering": "none",
        "response_scaling": "retained-frame-temporal-mean-percent-signal-change",
        "hrf_normalization": "discrete-unit-sum-with-unit-area-impulses",
        "design_export": "compiled-task-model-and-retained-acquisition-rows",
        "statistics": ["effect", "variance", "t", "dof"],
        "statistic_files": "one-indexed-dscalar-per-statistic",
        "map_index_metadata": INDEXED_CIFTI_SCHEMA,
        "covariance": "original-run-grouped-gls",
        "degrees_of_freedom": "run-conditional-satterthwaite",
        "input_denoising": "shared-policy-and-per-run-upstream-func-output",
        "missing_conditions": "omit-maps-record-reason",
        "required_manifest_fields": {
            "complete": "boolean",
            "model": "string",
            "node": "string",
            "configuration": "mapping",
            "definition_fingerprint": "string",
            "input_denoising": "mapping",
            "public_outputs": "string_list",
            "omissions": "list",
            "records": "list",
            "source_fits": "mapping",
        },
    }


def validate_completion(path: Path, *, definition: dict | None = None) -> tuple[bool, str]:
    """Validate declared outputs, including compact covariance and node metadata."""
    try:
        from nro.engine.io import read_public_json

        value = read_public_json(Path(path))
        expected = contrasts_output_contract()
        if not metadata_contract_compatible(value.get("output_metadata_contract"), expected):
            return False, "Contrasts publication contract differs"
        validate_metadata_fields(
            value,
            expected["required_manifest_fields"],
            label="Contrasts publication manifest",
        )
        if value["complete"] is not True:
            return False, "Contrasts publication is incomplete"
        if definition is not None and not _matches_definition(value, definition):
            return False, "Contrasts model or configuration changed"
        if not isinstance(value["records"], list) or not isinstance(value["omissions"], list):
            return False, "Invalid contrast or omission inventory"
        if value["node"] != "module" and value["records"]:
            geometry = value["geometry"]
            fields = (
                {"counts"}
                if geometry["domain"] == "surface"
                else {"shape", "affine", "reference_path"}
            )
            if not fields <= set(geometry):
                return False, "Missing contrasts spatial correspondence metadata"
        for source in value["source_fits"].values():
            if source["dof"] <= 0 or set(source["arrays"]) != {
                "beta",
                "residual_variance",
                "groups",
                "covariance",
                "ar_coefficients",
            }:
                return False, "Invalid compact covariance inventory"
            for output in source["arrays"].values():
                if not Path(output).is_file() or not Path(output).stat().st_size:
                    return False, f"Missing compact fit: {output}"
        for output in value["public_outputs"]:
            item = Path(output)
            if not item.is_file() or not item.stat().st_size:
                return False, f"Missing contrasts output: {output}"
            if item.name.endswith(".dscalar.nii"):
                if indexed_cifti_sidecar(item) not in {
                    Path(candidate) for candidate in value["public_outputs"]
                }:
                    return False, f"Missing indexed CIFTI sidecar inventory: {item}"
                validate_indexed_cifti_sidecar(item)
        return True, "complete"
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return False, str(error)


def validate_public_definition(manifest: dict, processing: dict) -> tuple[bool, str]:
    """Check scientific task identity when adopting public outputs after repair."""
    expected = processing.get("task_model")
    from .task_models import scientific_model

    try:
        matches = expected is not None and scientific_model(
            manifest.get("task_model")
        ) == scientific_model(expected)
    except (ValueError, TypeError, KeyError):
        matches = False
    if not matches:
        return False, "Public contrasts definition differs from the current one"
    return True, "Contrasts definition matches"


def completion_manifest_path(
    project_root: Path, config_id: str, participant: str, model: str, space: str, smoothing: int
) -> Path:
    """Return the fixed completion manifest of one contrasts work item.

    Downstream modules read node manifests through the ``public_outputs`` it lists.
    """
    from .paths import artifact_root, completion_path, work_item_prefix

    root = artifact_root(project_root, config_id, participant)
    return completion_path(root, work_item_prefix(participant, model, space, smoothing))

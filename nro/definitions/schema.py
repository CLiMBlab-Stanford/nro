"""Typed configuration rules for packaged defaults and site overrides."""

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache

from .annotation_levels import ANNOTATION_LEVELS
from .network_references import LABELING_ASSIGNMENTS, REFERENCE_IDENTIFIERS
from .parsing import DefinitionError


@dataclass(frozen=True)
class Field:
    """Validate one setting and identify whether it affects scientific output.

    Numeric types accept equivalent integral/real YAML spellings, but never
    booleans or numeric strings. Lists remain ordered. Bounds are inclusive
    unless their corresponding exclusive flag is set. No field supplies a
    default value.
    """

    kind: str
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    exclusive_maximum: bool = False
    choices: tuple = ()
    item: "Field | None" = None
    nonempty: bool = False
    execution: bool = False

    def normalize(self, value, location: str):
        """Return a canonical value or raise a field-specific DefinitionError."""

        def fail(message):
            raise DefinitionError(f"{location}: {message}")

        if value is None:
            if self.nullable:
                return None
            fail("null is not allowed")
        if self.kind in {"int", "float"}:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                fail(f"must be a finite {self.kind}")
            if self.kind == "int" and int(value) != value:
                fail("must be an integer")
            value = int(value) if self.kind == "int" else float(value)
            if self.minimum is not None and (
                value < self.minimum or (self.exclusive_minimum and value == self.minimum)
            ):
                fail(f"must be {'>' if self.exclusive_minimum else '>='} {self.minimum}")
            if self.maximum is not None and (
                value > self.maximum or (self.exclusive_maximum and value == self.maximum)
            ):
                fail(f"must be {'<' if self.exclusive_maximum else '<='} {self.maximum}")
            if value == 0:
                value = 0 if self.kind == "int" else 0.0
        elif self.kind == "bool":
            if not isinstance(value, bool):
                fail("must be a boolean")
        elif self.kind in {"str", "regex"}:
            if not isinstance(value, str) or (self.nonempty and not value.strip()):
                fail("must be a nonempty string")
            if self.kind == "regex":
                try:
                    re.compile(value)
                except re.error as error:
                    fail(f"invalid regular expression: {error}")
        elif self.kind == "list":
            if not isinstance(value, list) or (self.nonempty and not value):
                fail("must be a nonempty list" if self.nonempty else "must be a list")
            value = [
                self.item.normalize(item, f"{location}[{index}]")
                for index, item in enumerate(value)
            ]
        elif self.kind == "filter":
            if not isinstance(value, dict) or any(
                not isinstance(key, str) or not key for key in value
            ):
                fail("must map BIDS entity names to values")
            normalized = {}
            for key, selected in value.items():
                if selected is None:
                    normalized[key] = None
                    continue
                items = selected if isinstance(selected, list) else [selected]
                if any(
                    isinstance(item, bool) or not isinstance(item, (str, int)) for item in items
                ):
                    fail(f"{key} must select a string, integer, list of these, or null")
                normalized[key] = sorted({str(item) for item in items})
            value = normalized
        else:
            raise RuntimeError(f"Unknown schema field kind: {self.kind}")
        if self.choices and value not in self.choices:
            fail(f"must be one of {self.choices}")
        return value


BOOL = Field("bool")
TEXT = Field("str", nonempty=True)
OPTIONAL_TEXT = Field("str", nullable=True, nonempty=True)
OPTIONAL_SEED = Field("int", minimum=0, nullable=True)
SETUP = Field("str", nullable=True)
COUNT = Field("int", minimum=1)
NONNEGATIVE_INT = Field("int", minimum=0)
POSITIVE = Field("float", minimum=0, exclusive_minimum=True)
NONNEGATIVE = Field("float", minimum=0)
FRACTION = Field("float", minimum=0, maximum=1)
POSITIVE_FRACTION = Field("float", minimum=0, maximum=1, exclusive_minimum=True)
STRINGS = Field("list", item=TEXT)
EXEC_BOOL = Field("bool", execution=True)
EXEC_COUNT = Field("int", minimum=1, execution=True)


def enum(*values):
    """Declare a string option with a closed vocabulary."""
    return Field("str", choices=values)


DENOISING = {
    "confounds_regex": Field("regex"),
    "temporal_mask_regex": Field("regex"),
    "nuisance_variance_explained": POSITIVE_FRACTION,
    "minimum_temporal_rank": NONNEGATIVE_INT,
    "minimum_temporal_rank_fraction": FRACTION,
}
CONTAINER = {
    "image": OPTIONAL_TEXT,
    "engine": Field("str", nonempty=True, execution=True),
    "cleanenv": BOOL,
    "bind": STRINGS,
    "home": OPTIONAL_TEXT,
    "inner_setup": SETUP,
    "no_container": BOOL,
}
EXECUTION_CONTROLS = {
    "overwrite": EXEC_BOOL,
    "verbose": EXEC_BOOL,
}

SCHEMAS = {
    "anat": {
        "markup": OPTIONAL_TEXT,
        "gradient_unwarping": enum("auto", "off"),
        "fsaverage_template": enum("fsaverage", "fsaverage6"),
        "container": CONTAINER,
        **EXECUTION_CONTROLS,
        "t1w_fallback": enum("synthesize_from_t2w", "skip"),
        "surface_reconstruction_engine": enum("freesurfer", "fastsurfer"),
        "mni_template": TEXT,
        "synthstrip_container": TEXT,
        "freesurfer_container": Field("str", nonempty=True, execution=True),
        "fastsurfer_container": Field("str", nonempty=True, execution=True),
        "lesion": {
            "masker_command": Field("str", nullable=True, nonempty=True, execution=True),
        },
        "msmall": {
            # These scientific values enter only an enabled MSMAll branch's
            # explicit processing contract. Excluding them from the module-wide
            # fingerprint preserves ordinary anatomical lineages.
            "enabled": Field("bool", execution=True),
            "high_resolution_mesh": Field("int", minimum=1, execution=True),
            "low_resolution_mesh": Field("int", minimum=1, execution=True),
            "grayordinates_resolution_mm": Field(
                "float", minimum=0, exclusive_minimum=True, execution=True
            ),
            "functional_resolution_mm": Field(
                "float", minimum=0, exclusive_minimum=True, execution=True
            ),
            "surface_smoothing_fwhm_mm": Field("float", minimum=0, execution=True),
            "input_registration": Field("str", choices=("MSMSulc",), execution=True),
            "output_registration": Field("str", choices=("MSMAll",), execution=True),
            "iteration_modes": Field("str", nonempty=True, execution=True),
            "method": Field("str", choices=("WRN",), execution=True),
            "ica_dimension": Field("int", minimum=1, execution=True),
            "high_pass_seconds": Field("float", minimum=0, execution=True),
            "fix_threshold": Field("float", minimum=0, execution=True),
            "fix_training_model": Field(
                "str",
                choices=("HCP_Style_Single_Multirun_Dedrift",),
                execution=True,
            ),
            "matlab_run_mode": Field("str", choices=("octave",), execution=True),
        },
        "freesurfer_subjects_dir": OPTIONAL_TEXT,
        "fs_subject": OPTIONAL_TEXT,
    },
    "func": {
        "markup": OPTIONAL_TEXT,
        "gradient_unwarping": enum("auto", "off"),
        "container": CONTAINER,
        **EXECUTION_CONTROLS,
        "sdc_method": enum("syn", "synbold_disco"),
        "synbold_disco_image": TEXT,
        "synbold_disco_license": TEXT,
        "bbregister_surf": enum("white", "pial"),
        "bbregister_init": enum("coreg", "fsl", "header", "rr"),
        "bbregister_dof": Field("int", choices=(6, 9, 12)),
        "output_grid": enum("t1_native", "t1_epi_vox"),
        "topup_config": TEXT,
        "ica_aroma_cmd": OPTIONAL_TEXT,
        "ica_classifier": enum("none", "ica_aroma", "cicada"),
        "ica_regression": enum("aggressive", "nonaggressive"),
        "cicada_tolerance": NONNEGATIVE_INT,
        "cicada_smoothing_retention_mode": enum("revised", "historical"),
        "use_jacobian": BOOL,
        "fieldmap_syn_refine": BOOL,
        "synbold_overlap_erosion_voxels": NONNEGATIVE_INT,
        "synbold_min_overlap_voxels": COUNT,
        "synbold_max_rigid_translation_mm": POSITIVE,
        "synbold_max_rigid_rotation_degrees": POSITIVE,
        "sbref_max_rigid_displacement_mm": POSITIVE,
        "sbref_max_rigid_rotation_degrees": POSITIVE,
        "sbref_min_support_overlap": FRACTION,
        "sbref_min_intensity_correlation": Field("float", minimum=-1, maximum=1),
        **{
            f"syn_{stage}_{key}": TEXT
            for stage in ("base", "refine")
            for key in ("transform", "convergence", "shrink_factors", "smoothing_sigmas")
        },
        "marss_mode": enum("off", "diagnose", "auto"),
        "marss_min_multiband_factor": Field("int", minimum=2),
        "sdc_from_sbref_pair": BOOL,
        "debug_first_nvols": NONNEGATIVE_INT,
        "io_chunk_vols": EXEC_COUNT,
        "confounds": {
            "aseg_in_epi": OPTIONAL_TEXT,
            "brain_mask_in_epi": OPTIONAL_TEXT,
            "n_acompcor": NONNEGATIVE_INT,
            "acompcor_max_voxels": COUNT,
            "cosine_high_pass_hz": POSITIVE,
            "fd_radius_mm": POSITIVE,
            "motion_outlier_fd_thresh": POSITIVE,
            "dvars_statistical_alpha": FRACTION,
            "dvars_practical_threshold_percent": POSITIVE,
            "dvars_power": POSITIVE,
            "nonsteady_max_vols": NONNEGATIVE_INT,
            "nonsteady_rel_thresh": FRACTION,
            "nonsteady_stable_run": COUNT,
        },
    },
    "clean": {
        "markup": OPTIONAL_TEXT,
        **DENOISING,
        "min_trs": COUNT,
        "gm_mask_threshold": FRACTION,
        "standardize": BOOL,
        "detrend": BOOL,
        "regress_out_task": BOOL,
        "task_annotation": enum("none", *ANNOTATION_LEVELS),
        "low_pass": Field("float", nullable=True, minimum=0, exclusive_minimum=True),
        "high_pass": Field("float", nullable=True, minimum=0),
        "overwrite": EXEC_BOOL,
        "verbose": EXEC_BOOL,
        "container": CONTAINER,
        "wb_command": TEXT,
    },
    "contrasts": {
        "markup": OPTIONAL_TEXT,
        "input_filter": Field("filter"),
        "container": CONTAINER,
        **DENOISING,
        "aggregation_weighting": enum("equal", "precision"),
        "noise_model": enum("ols", "ar1"),
        "ar_grid": Field(
            "list",
            item=Field(
                "float", minimum=-1, maximum=1, exclusive_minimum=True, exclusive_maximum=True
            ),
            nonempty=True,
        ),
        "spatial_block_size": EXEC_COUNT,
        "overwrite": EXEC_BOOL,
        "wb_command": TEXT,
    },
    "microparcellation": {
        "markup": OPTIONAL_TEXT,
        "input_filter": Field("filter"),
        "surface": enum("pial", "midthickness", "white", "inflated"),
        "mask": OPTIONAL_TEXT,
        "mask_threshold": Field("float", minimum=0, maximum=1, exclusive_maximum=True),
        "volume_connectivity": Field("int", choices=(6, 18, 26)),
        "overwrite": EXEC_BOOL,
        "coarsening": {
            "target_vertices": Field("int", minimum=2),
            "iterations": COUNT,
            "exponential_temperature": POSITIVE,
            "eigenvectors": Field("int", minimum=2),
            "max_levels": COUNT,
            "eigensolver_tolerance": NONNEGATIVE,
        },
        "connectivity": {
            "minimum_retained_frames": Field("int", minimum=2),
            "minimum_retained_fraction": FRACTION,
            "minimum_residual_design_dof": NONNEGATIVE_INT,
            "minimum_participation_effective_rank": NONNEGATIVE,
            "maximum_dominant_temporal_variance_fraction": FRACTION,
            "minimum_usable_runs": COUNT,
            "minimum_aggregate_retained_frames": Field("int", minimum=2),
            "temporal_block_size": EXEC_COUNT,
            "weighting": enum("precision", "equal"),
            "global_signal_regression": BOOL,
        },
        "quality": {
            "split_half_block_frames": COUNT,
            "null_parcellations": COUNT,
            "random_seed": NONNEGATIVE_INT,
            "region_growing_attempts": COUNT,
            "connectome_power_iterations": COUNT,
        },
    },
    "dynconn": {
        "markup": OPTIONAL_TEXT,
        "input_filter": Field("filter"),
        "overwrite": EXEC_BOOL,
        "weighting": enum("precision", "equal"),
        "low_rank": BOOL,
        "low_rank_options": {
            "dimensions": COUNT,
            "oversampling": NONNEGATIVE_INT,
            "power_iterations": NONNEGATIVE_INT,
        },
        "inclusion": {
            "minimum_retained_frames": Field("int", minimum=2),
            "minimum_retained_fraction": FRACTION,
            "minimum_residual_design_dof": NONNEGATIVE_INT,
            "minimum_participation_effective_rank": NONNEGATIVE,
            "maximum_dominant_temporal_variance_fraction": FRACTION,
            "minimum_usable_runs": COUNT,
            "minimum_aggregate_retained_frames": Field("int", minimum=2),
        },
    },
    "networks": {
        "markup": OPTIONAL_TEXT,
        "overwrite": EXEC_BOOL,
        "connectivity_source": enum("microparcellation", "dynconn"),
        "parcellation_strategy": enum("ica", "ica_correlation", "clustering", "oslom"),
        "feature_reduction": {
            "maximum_dimensions": COUNT,
            "oversampling": NONNEGATIVE_INT,
            "power_iterations": NONNEGATIVE_INT,
            "random_seed": OPTIONAL_SEED,
        },
        "connectivity": {
            "transform": enum("clip_positive", "absolute", "square"),
            "minimum_weight": NONNEGATIVE,
            "percentile_cutoff": Field("float", nullable=True, minimum=0, maximum=100),
        },
        "ica": {
            "n_networks": Field("int", minimum=2),
            "random_seed": OPTIONAL_SEED,
            "max_iterations": COUNT,
            "tolerance": POSITIVE,
            "upper_quantile": POSITIVE_FRACTION,
        },
        "clustering": {
            "n_networks": Field("int", minimum=2),
            "repetitions": COUNT,
            "random_seed": OPTIONAL_SEED,
            "n_init": COUNT,
            "max_iterations": COUNT,
            "batch_size": COUNT,
            "max_no_improvement": Field("int", nullable=True, minimum=1),
            "reassignment_ratio": FRACTION,
        },
        "oslom": {
            "executable": OPTIONAL_TEXT,
            "initialization": enum("none", "leiden", "file"),
            "initial_partition": OPTIONAL_TEXT,
            "leiden_resolution": POSITIVE,
            "leiden_iterations": COUNT,
            "leiden_seed": OPTIONAL_SEED,
            "weighted": BOOL,
            "directed": Field("bool", choices=(False,)),
            "significance": Field(
                "float", minimum=0, maximum=1, exclusive_minimum=True, exclusive_maximum=True
            ),
            "repetitions": COUNT,
            "internal_runs": COUNT,
            "hierarchical_runs": NONNEGATIVE_INT,
            "extra_args": STRINGS,
            "timeout_seconds": Field(
                "float", nullable=True, minimum=0, exclusive_minimum=True, execution=True
            ),
        },
        "consensus": {
            "assignment_threshold": FRACTION,
            "homeless_threshold": FRACTION,
            "minimum_match_jaccard": FRACTION,
        },
        "labeling": {
            "enabled": BOOL,
            "assignment": enum(*LABELING_ASSIGNMENTS),
            "candidates_per_reference": COUNT,
            "references": Field("list", item=enum(*REFERENCE_IDENTIFIERS), nonempty=True),
        },
    },
    "froi": {
        "markup": OPTIONAL_TEXT,
        "spatial_block_size": EXEC_COUNT,
        "overwrite": EXEC_BOOL,
    },
    "isc": {
        "markup": OPTIONAL_TEXT,
        "overwrite": EXEC_BOOL,
        "weighting": enum("precision", "equal"),
        "low_rank_options": {
            "dimensions": COUNT,
            "oversampling": NONNEGATIVE_INT,
            "power_iterations": NONNEGATIVE_INT,
        },
        "inclusion": {
            "minimum_retained_frames": Field("int", minimum=2),
            "minimum_retained_fraction": FRACTION,
            "minimum_residual_design_dof": NONNEGATIVE_INT,
            "minimum_participation_effective_rank": NONNEGATIVE,
            "maximum_dominant_temporal_variance_fraction": FRACTION,
            "minimum_usable_runs": COUNT,
            "minimum_aggregate_retained_frames": Field("int", minimum=2),
        },
    },
    "fcgradients": {
        "markup": OPTIONAL_TEXT,
        "overwrite": EXEC_BOOL,
        "backend": enum("workbench_correlation_gradient"),
        "surface_mesh": enum("fsLR32k", "target"),
        "mask": OPTIONAL_TEXT,
        "mask_threshold": Field("float", minimum=0, maximum=1, exclusive_maximum=True),
        "workbench": {
            "fisher_z": BOOL,
            "double_correlation": BOOL,
            "fisher_z_first": BOOL,
            "presmooth_fwhm_mm": NONNEGATIVE,
            "surface_exclude_mm": NONNEGATIVE,
            "volume_exclude_mm": NONNEGATIVE,
            "memory_limit_gb": Field("float", minimum=0, nullable=True, execution=True),
        },
        "wb_command": Field("str", nonempty=True, execution=True),
    },
    "tsnr": {
        "markup": OPTIONAL_TEXT,
        "input_filter": Field("filter"),
        "temporal_mask_regex": OPTIONAL_TEXT,
        "detrend_order": NONNEGATIVE_INT,
        "minimum_retained_frames": Field("int", minimum=3),
        "overwrite": EXEC_BOOL,
        "container": CONTAINER,
        "wb_command": TEXT,
    },
}

RUNTIME_FIELDS = {
    "anat": {},
    "func": {"anat_directory": TEXT, "fsaverage_template": enum("fsaverage", "fsaverage6")},
    "clean": {"func_directory": TEXT, "anat_directory": TEXT},
    "contrasts": {
        "func_directory": TEXT,
        "anat_directory": TEXT,
    },
    "microparcellation": {"anat_directory": TEXT, "clean_directory": TEXT},
    "dynconn": {"anat_directory": TEXT, "clean_directory": TEXT},
    "networks": {"anat_directory": TEXT, "source_directory": TEXT},
    "fcgradients": {"anat_directory": TEXT, "dynconn_directory": TEXT},
    "froi": {"anat_directory": TEXT, "contrasts_directory": TEXT, "networks_directory": TEXT},
    "isc": {"anat_directory": TEXT, "clean_directory": TEXT},
    "tsnr": {"func_directory": TEXT, "anat_directory": TEXT},
}


def normalize_fields(
    schema: dict, values: dict, *, location: str = "configuration", complete: bool = True
) -> dict:
    """Validate nested fields, requiring all fields for complete configurations."""
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise DefinitionError(f"{location}: must be a mapping with string keys")
    unknown = set(values) - set(schema)
    if unknown:
        raise DefinitionError(
            f"{location}: Unknown configuration option: {', '.join(sorted(unknown))}"
        )
    missing = set(schema) - set(values)
    if complete and missing:
        raise DefinitionError(f"{location}: missing keys: {', '.join(sorted(missing))}")
    result = {}
    for key, value in values.items():
        rule = schema[key]
        name = f"{location}.{key}"
        result[key] = (
            normalize_fields(rule, value, location=name, complete=complete)
            if isinstance(rule, dict)
            else rule.normalize(value, name)
        )
    return result


def _relationships(kind: str, values: dict) -> None:
    if kind == "clean":
        low, high = values["low_pass"], values["high_pass"]
        if low is not None and high is not None and high >= low:
            raise DefinitionError("clean.high_pass must be below clean.low_pass")
    elif kind == "contrasts":
        if len(set(values["ar_grid"])) != len(values["ar_grid"]):
            raise DefinitionError("contrasts.ar_grid must contain distinct coefficients")
    elif kind == "networks":
        oslom = values["oslom"]
        if (
            values["connectivity_source"] == "dynconn"
            and values["parcellation_strategy"] == "oslom"
        ):
            raise DefinitionError(
                "networks.parcellation_strategy=oslom requires "
                "networks.connectivity_source=microparcellation"
            )
        if (
            values["parcellation_strategy"] == "oslom"
            and oslom["initialization"] == "file"
            and oslom["initial_partition"] is None
        ):
            raise DefinitionError(
                "oslom.initial_partition is required when oslom.initialization is file"
            )


def validate_parameters(kind: str, values: dict) -> None:
    """Check module API parameter groups using the configuration field rules.

    Callers supply all groups needed by that module's cross-field checks, but
    omit data inputs and output locations. Paths and tuples are serialized as
    they are in runtime snapshots. This function performs no filesystem checks.
    """
    values = json.loads(json.dumps(values, default=str))
    normalized = normalize_fields(SCHEMAS[kind], values, location=kind, complete=False)
    _relationships(kind, normalized)


@lru_cache(maxsize=256)
def _compile(kind: str, serialized: str, runtime: bool) -> dict:
    schema = SCHEMAS[kind]
    if runtime:
        schema = {**schema, **RUNTIME_FIELDS[kind]}
    result = normalize_fields(schema, json.loads(serialized), location=kind)
    _relationships(kind, result)
    return result


def compile_configuration(kind: str, values: dict, *, runtime: bool = False) -> dict:
    """Validate resolved settings without reading data or applying defaults.

    The bounded cache is keyed by content, not paths or timestamps. Each caller
    receives an independent copy. Runtime snapshots require workflow-injected
    upstream fields; author-written configurations cannot supply them.
    """
    if kind not in SCHEMAS:
        raise DefinitionError(f"Unknown configuration class: {kind}")
    try:
        return deepcopy(_compile(kind, json.dumps(values, sort_keys=True), runtime))
    except (TypeError, ValueError) as error:
        raise DefinitionError(f"{kind}: {error}") from error


def scientific_values(kind: str, values: dict) -> dict:
    """Return settings that define the module-wide scientific lineage.

    Remove execution settings. Preserve unknown fields and ordered lists. This also
    accepts module runtime snapshots whose input/output structure differs from
    author-written configs.
    """

    def select(schema, mapping):
        result = {}
        for key, value in mapping.items():
            rule = schema.get(key)
            if isinstance(rule, Field) and rule.execution:
                continue
            if isinstance(rule, dict) and isinstance(value, dict):
                nested = select(rule, value)
                if nested:
                    result[key] = nested
            else:
                result[key] = deepcopy(value)
        return result

    schema = SCHEMAS[kind]
    if kind in {"dynconn", "microparcellation", "networks", "fcgradients", "isc"}:
        schema = {
            **schema,
            "output": {"overwrite": EXEC_BOOL, "work_directory": Field("str", execution=True)},
        }
    result = select(schema, values)
    if kind == "func":
        # Runtime selection never changes the scientific operation. Discard the
        # legacy snapshot field so existing functional steps remain reusable.
        result.pop("synbold_disco_engine", None)
        classifier = result.get("ica_classifier")
        if classifier == "none":
            result.pop("ica_regression", None)
            result.pop("ica_aroma_cmd", None)
            result.pop("cicada_tolerance", None)
            result.pop("cicada_smoothing_retention_mode", None)
        elif classifier == "ica_aroma":
            result.pop("cicada_tolerance", None)
            result.pop("cicada_smoothing_retention_mode", None)
        elif classifier == "cicada":
            result.pop("ica_aroma_cmd", None)
        if result.get("marss_mode") == "off":
            result.pop("marss_mode", None)
        if result.get("marss_mode") != "auto":
            result.pop("marss_min_multiband_factor", None)
    if kind == "dynconn" and result.get("low_rank") is False:
        result.pop("low_rank_options", None)
    if kind == "fcgradients":
        workbench = result.get("workbench")
        if isinstance(workbench, dict) and workbench.get("double_correlation") is False:
            workbench.pop("fisher_z_first", None)
    if kind == "networks":
        source = result.get("connectivity_source")
        strategy = result.get("parcellation_strategy")
        if source != "microparcellation":
            result.pop("connectivity", None)
        if strategy == "oslom":
            result.pop("feature_reduction", None)
            result.pop("ica", None)
            result.pop("clustering", None)
        else:
            result.pop("oslom", None)
            result.pop("consensus", None)
            result.pop("ica" if strategy == "clustering" else "clustering", None)
    return result

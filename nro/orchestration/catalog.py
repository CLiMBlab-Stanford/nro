"""Closed catalog of scientific modules understood by the planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Mapping

from nro.definitions.network_references import LABELING_REFERENCES_VERSION
from nro.engine.artifact_metadata import output_markers
from nro.modules import MODULE_NAMES
from nro.modules.anat.contract import (
    anatomical_output_contract,
    bias_correction_contract,
    pose_normalization_contract,
    surface_reconstruction_contract,
)
from nro.modules.anat.planning import plan_work_items as plan_anat_work_items
from nro.modules.clean.contract import clean_output_contract
from nro.modules.clean.planning import plan_work_items as plan_clean_work_items
from nro.modules.contrasts.contract import contrasts_output_contract, validate_public_definition
from nro.modules.contrasts.planning import direct_inputs as contrasts_direct_inputs
from nro.modules.contrasts.planning import plan_work_items as plan_contrasts_work_items
from nro.modules.contrasts.planning import refresh_command as refresh_contrasts_command
from nro.modules.contrasts.planning import select_model_runs
from nro.modules.contrasts.task_models import (
    canonical_processing,
    model_contract,
    select_models,
    source_tasks,
)
from nro.modules.dynconn.contract import dynconn_output_contract
from nro.modules.dynconn.planning import plan_work_items as plan_dynconn_work_items
from nro.modules.fcgradients.contract import fcgradients_output_contract
from nro.modules.fcgradients.planning import plan_work_items as plan_fcgradients_work_items
from nro.modules.froi.contract import froi_output_contract
from nro.modules.froi.planning import (
    plan_dataset_items,
    referenced_models,
    select_froi_definitions,
)
from nro.modules.froi.planning import plan_work_items as plan_froi_work_items
from nro.modules.func.contract import final_resampling_contract, functional_output_contract
from nro.modules.func.planning import plan_work_items as plan_func_work_items
from nro.modules.isc.contract import isc_output_contract
from nro.modules.isc.planning import plan_work_items as plan_isc_work_items
from nro.modules.isc.planning import select_request_definitions as select_isc_definitions
from nro.modules.microparcellation.contract import microparcellation_output_contract
from nro.modules.microparcellation.planning import (
    plan_work_items as plan_microparcellation_work_items,
)
from nro.modules.networks.contract import networks_output_contract
from nro.modules.networks.planning import plan_work_items as plan_networks_work_items
from nro.modules.tsnr.contract import tsnr_output_contract
from nro.modules.tsnr.planning import plan_work_items as plan_tsnr_work_items
from nro.orchestration.dependencies import direct_dependencies

if TYPE_CHECKING:
    from nro.orchestration.contracts import WorkItemSpec
    from nro.orchestration.planning_context import SubjectPlanningContext


PlanFunction = Callable[
    ["SubjectPlanningContext", Mapping[str, tuple["WorkItemSpec", ...]], "ModuleDescriptor"],
    tuple["WorkItemSpec", ...],
]
ProcessingContractFunction = Callable[[], Mapping[str, object]]


# Processing contracts record each module's output layout and method markers,
# not the field-by-field manifest schemas that module code defines.


def _anat_processing_contract() -> Mapping[str, object]:
    return {
        "bias_correction": bias_correction_contract(),
        "output_metadata": output_markers(anatomical_output_contract()),
        "pose_normalization": pose_normalization_contract(),
        "surface_reconstruction": surface_reconstruction_contract(),
    }


def _func_processing_contract() -> Mapping[str, object]:
    return {
        "final_resampling": final_resampling_contract(),
        "output_metadata": output_markers(functional_output_contract()),
    }


def _clean_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(clean_output_contract())}


def _dynconn_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(dynconn_output_contract())}


def _microparcellation_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(microparcellation_output_contract())}


def _networks_processing_contract() -> Mapping[str, object]:
    # Packaged reference maps are versioned with the source, not planned as
    # inputs. The version is recorded whether or not labeling is enabled.
    return {
        "output_metadata": output_markers(networks_output_contract()),
        "labeling_references": LABELING_REFERENCES_VERSION,
    }


def _fcgradients_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(fcgradients_output_contract())}


def _contrasts_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(contrasts_output_contract())}


def _froi_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(froi_output_contract())}


def _isc_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(isc_output_contract())}


def _tsnr_processing_contract() -> Mapping[str, object]:
    return {"output_metadata": output_markers(tsnr_output_contract())}


@dataclass(frozen=True)
class ModuleDescriptor:
    """Planner-facing properties of one built-in scientific module."""

    name: str
    scope: str
    output_format: str
    resource_class: str
    plan: PlanFunction
    processing_contract: ProcessingContractFunction
    select_runs: Callable | None = None
    direct_inputs: Callable | None = None
    work_item_processing: Callable | None = None
    refresh_command: Callable | None = None
    select_models: Callable | None = None
    model_source_tasks: Callable | None = None
    validate_public_definition: Callable | None = None
    canonical_processing: Callable | None = None
    dynamic_processing_keys: tuple[str, ...] = ()
    run_selection: str = "none"
    select_definitions: Callable | None = None
    """Select this module's own definitions from ``froi`` and ``froi_sets`` selectors."""
    select_isc_definitions: Callable | None = None
    """Select this module's definitions from ``isc`` and ``isc_sets`` selectors."""
    definition_models: Callable | None = None
    """Return the `contrasts` model IDs that selected definitions read."""
    default_endpoint: bool = True
    plan_project: Callable | None = None
    """Plan project-scope work items on top of a project's planned participant items."""
    """Whether a bare ``nro run`` may request this module as an endpoint."""
    """How planning chooses the runs this module reads.

    ``none`` reads no runs. ``consumers`` plans the runs its downstream modules
    select, or every run matching the CLI selectors when it is requested.
    ``input_filter`` applies the module configuration's ``input_filter``.
    ``tasks`` keeps the runs whose task is in the module configuration's
    ``tasks`` list.
    ``upstream`` uses its primary dependency's runs. ``models`` uses the tasks
    of the selected models.
    """

    @property
    def configuration_class(self) -> str:
        """Return the module's configuration namespace."""
        return self.name

    @property
    def execution_module(self) -> str:
        """Return the Python module used to execute this scientific module."""
        return f"nro.modules.{self.name}"

    def processing_for(self, entities: dict) -> dict:
        """Combine module policy with any work item-specific scientific definition."""
        return {
            **self.processing_contract(),
            **(self.work_item_processing(entities) if self.work_item_processing else {}),
        }

    def dependencies_for(self, configuration: Mapping[str, object]) -> tuple[str, ...]:
        """Return direct dependencies for one resolved configuration."""

        return direct_dependencies(self.name, configuration)


BUILTIN_MODULES = (
    ModuleDescriptor(
        name="anat",
        scope="subject",
        output_format="BIDS-like anatomical images, surfaces, transforms, and module manifest",
        resource_class="large",
        plan=plan_anat_work_items,
        processing_contract=_anat_processing_contract,
        dynamic_processing_keys=(
            "gradient_unwarping",
            "lesion_reconstruction",
            "msmall",
            "source_metadata",
            "surface_reconstruction",
        ),
    ),
    ModuleDescriptor(
        name="func",
        scope="run",
        output_format="BIDS-like functional images, confounds, transforms, and module manifest",
        resource_class="large",
        plan=plan_func_work_items,
        processing_contract=_func_processing_contract,
        dynamic_processing_keys=("gradient_unwarping", "final_resampling", "source_metadata"),
        run_selection="consumers",
    ),
    ModuleDescriptor(
        name="clean",
        scope="run",
        output_format="BIDS cleaned functional images and module manifest",
        resource_class="medium",
        plan=plan_clean_work_items,
        processing_contract=_clean_processing_contract,
        run_selection="consumers",
    ),
    ModuleDescriptor(
        name="dynconn",
        scope="subject",
        output_format="Full or low-rank dynamic-connectivity time series and metadata",
        resource_class="large",
        plan=plan_dynconn_work_items,
        processing_contract=_dynconn_processing_contract,
        run_selection="input_filter",
    ),
    ModuleDescriptor(
        name="microparcellation",
        scope="subject",
        output_format="Subject-level BIDS-like CIFTI microparcellation products",
        resource_class="large",
        plan=plan_microparcellation_work_items,
        processing_contract=_microparcellation_processing_contract,
        run_selection="input_filter",
        # Useful only as a precursor to networks, which requests it when configured to.
        default_endpoint=False,
    ),
    ModuleDescriptor(
        name="networks",
        scope="subject",
        output_format="Subject-level BIDS-like CIFTI network maps, labels, and metadata",
        resource_class="medium",
        plan=plan_networks_work_items,
        processing_contract=_networks_processing_contract,
        run_selection="upstream",
    ),
    ModuleDescriptor(
        name="fcgradients",
        scope="subject",
        output_format="Subject-level CIFTI functional-connectivity gradient maps and metadata",
        resource_class="large",
        plan=plan_fcgradients_work_items,
        processing_contract=_fcgradients_processing_contract,
        run_selection="upstream",
    ),
    ModuleDescriptor(
        name="contrasts",
        scope="subject",
        output_format="Analysis-model run, session and subject GLM maps and compact covariance",
        resource_class="medium",
        plan=plan_contrasts_work_items,
        processing_contract=_contrasts_processing_contract,
        select_runs=select_model_runs,
        direct_inputs=contrasts_direct_inputs,
        work_item_processing=model_contract,
        refresh_command=refresh_contrasts_command,
        select_models=select_models,
        model_source_tasks=source_tasks,
        validate_public_definition=validate_public_definition,
        canonical_processing=canonical_processing,
        run_selection="models",
    ),
    ModuleDescriptor(
        name="froi",
        scope="subject",
        output_format="Participant fROI masks and values, and dataset-level fROI statistics",
        resource_class="small",
        plan=plan_froi_work_items,
        processing_contract=_froi_processing_contract,
        select_definitions=select_froi_definitions,
        definition_models=referenced_models,
        default_endpoint=False,
        plan_project=plan_dataset_items,
    ),
    ModuleDescriptor(
        name="isc",
        scope="subject",
        output_format="Subject-level low-rank spatial and per-run temporal factors for "
        "intersubject correlation",
        resource_class="large",
        plan=plan_isc_work_items,
        select_isc_definitions=select_isc_definitions,
        processing_contract=_isc_processing_contract,
        # Planning records the scientific values of the work item's isc
        # definition; freshness keeps them instead of the module defaults.
        dynamic_processing_keys=("isc_definition",),
        run_selection="tasks",
        default_endpoint=False,
    ),
    ModuleDescriptor(
        name="tsnr",
        scope="subject",
        output_format="Run and subject temporal signal-to-noise maps and metadata",
        resource_class="small",
        plan=plan_tsnr_work_items,
        processing_contract=_tsnr_processing_contract,
        run_selection="input_filter",
        default_endpoint=False,
    ),
)


def _plan_through_study_analyses(*_arguments) -> tuple:
    raise ValueError("Study analyses are planned by nro.modules.analyses.planning")


ANALYSES_MODULE = ModuleDescriptor(
    name="analyses",
    scope="subject",
    output_format="Study-analysis output slots and a completion manifest",
    resource_class="small",
    plan=_plan_through_study_analyses,
    processing_contract=dict,
    dynamic_processing_keys=("analysis",),
)
"""Study analyses: scheduled like a module, but no workflow selects them.

The descriptor is not in ``BUILTIN_MODULES``, so workflow registration,
dependency closure, and status loops over workflow modules never see it.
Its whole scientific contract is ``processing.analysis``, which assessment
keeps as a dynamic key.
"""

MODULE_CATALOG = {descriptor.name: descriptor for descriptor in BUILTIN_MODULES}
if tuple(MODULE_CATALOG) != MODULE_NAMES:
    raise RuntimeError("The orchestration catalog does not match nro.modules.MODULE_NAMES")
MODULES = MODULE_NAMES


def canonical_contract(contract: dict, configuration: dict | None = None) -> dict:
    """Normalize recorded scientific syntax without consulting mutable definitions."""
    from nro.definitions.store import configuration_fingerprint
    from nro.orchestration.contract_migrations import migrate_contract

    recorded_contract = contract
    resolved = configuration.get("resolved") if isinstance(configuration, dict) else None
    contract, migrated_configuration = migrate_contract(recorded_contract, resolved)
    descriptor = module_descriptor(contract["module"])
    configuration_was_migrated = recorded_contract.get("contract_schema") != contract.get(
        "contract_schema"
    )
    configuration_matches_contract = isinstance(configuration, dict) and contract.get(
        "configuration"
    ) == configuration.get("fingerprint")
    if isinstance(configuration, dict) and (
        configuration_was_migrated or configuration_matches_contract
    ):
        kind = descriptor.configuration_class
        values = resolved
        identifier = configuration.get("id")
        if isinstance(values, dict) and isinstance(identifier, str):
            if configuration_fingerprint(kind, identifier, values) == configuration["fingerprint"]:
                assert migrated_configuration is not None
                contract = {
                    **contract,
                    "configuration": configuration_fingerprint(
                        kind,
                        identifier,
                        migrated_configuration,
                        scientific=True,
                    ),
                }
    processing = contract.get("processing")
    if not isinstance(processing, dict):
        return contract
    processing = dict(processing)
    normalize = descriptor.canonical_processing
    if normalize is not None:
        processing = normalize(processing)
    return {**contract, "processing": processing}


def terminal_modules(workflow=None) -> tuple[str, ...]:
    """Return default endpoints with no downstream default endpoint in one workflow.

    Modules with ``default_endpoint`` false are never returned and do not hide
    their upstream modules.
    """

    endpoints = [
        descriptor for descriptor in MODULE_CATALOG.values() if descriptor.default_endpoint
    ]
    upstream = {
        name
        for descriptor in endpoints
        for name in descriptor.dependencies_for(
            {}
            if workflow is None
            else workflow.configuration(descriptor.configuration_class).values
        )
    }
    return tuple(descriptor.name for descriptor in endpoints if descriptor.name not in upstream)


def module_descriptor(name: str) -> ModuleDescriptor:
    """Return one built-in descriptor or reject an unsupported module."""
    if name == ANALYSES_MODULE.name:
        return ANALYSES_MODULE
    try:
        return MODULE_CATALOG[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown derivative module {name!r}; choose from {', '.join(MODULES)}"
        ) from error


def normalize_module(value: str) -> str:
    """Validate and return a built-in module name that a workflow selects."""
    if value == ANALYSES_MODULE.name:
        raise ValueError("Request study analyses with --study-analysis STUDY/ANALYSIS")
    return module_descriptor(value).name


def modules_through(target: str, workflow) -> tuple[ModuleDescriptor, ...]:
    """Return one workflow's dependency closure in catalog order."""
    target = normalize_module(target)
    required: set[str] = set()

    def visit(name: str) -> None:
        if name in required:
            return
        descriptor = module_descriptor(name)
        configuration = workflow.configuration(descriptor.configuration_class).values
        for upstream in descriptor.dependencies_for(configuration):
            visit(upstream)
        required.add(name)

    visit(target)
    return tuple(item for item in BUILTIN_MODULES if item.name in required)

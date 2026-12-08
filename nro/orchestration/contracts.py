"""Typed contracts exchanged by the planner, registry, and workers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from nro.definitions.store import fingerprint

WORK_ITEM_CONTRACT_VERSION = 4


def _normalized_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


PROJECT_SCOPE = "project"
"""Scope of a work item that covers many participants of one project.

Such a work item stores the empty string as its participant. Every other scope
requires a participant.
"""


def is_project_scope(row: Mapping[str, Any] | "WorkItemSpec") -> bool:
    """Return whether a work-item spec or registry row has project scope."""
    scope = row.scope if isinstance(row, WorkItemSpec) else row.get("scope")
    return scope == PROJECT_SCOPE


def subject_label(participant: object) -> str:
    """Return ``sub-ID`` for a participant, or ``project`` for a project-scope item."""
    value = str(participant or "").removeprefix("sub-")
    return f"sub-{value}" if value else "project"


@dataclass(frozen=True)
class WorkItemIdentity:
    """Identify one schedulable application of a module lineage."""

    key: str
    module: str
    project: str
    participant: str
    entities: Mapping[str, str]
    module_lineage_id: int

    def as_dict(self) -> dict[str, Any]:
        """Serialize semantic identity with sorted entities, excluding the internal key."""
        return {
            "project": self.project,
            "module": self.module,
            "module_lineage_id": self.module_lineage_id,
            "participant": self.participant,
            "entities": dict(sorted(self.entities.items())),
        }


@dataclass(frozen=True)
class OutputContract:
    """The products that form one work item's public artifact."""

    root: Path
    prefix: str | None
    expected: tuple[Path, ...]
    format: str

    def as_dict(self) -> dict[str, Any]:
        """Serialize normalized absolute output paths and the promised output format."""
        return {
            "root": _normalized_path(self.root),
            "prefix": self.prefix,
            "expected": sorted({_normalized_path(path) for path in self.expected}),
            "format": self.format,
        }


@dataclass(frozen=True)
class WorkItemContract:
    """The freshness-relevant promise made by one work item.

    Identity supplies the module and applicable entities when the contract is
    serialized. Execution commands and resource requests deliberately do not
    belong here.
    """

    configuration_fingerprint: str
    dependencies: tuple[str, ...]
    inputs: tuple[Path, ...]
    output: OutputContract
    processing: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self, identity: WorkItemIdentity) -> dict[str, Any]:
        """Serialize freshness-relevant configuration, topology, inputs, and outputs."""
        from nro.orchestration.contract_migrations import current_contract_schema

        result: dict[str, Any] = {
            "contract_schema": current_contract_schema(identity.module),
            "module": identity.module,
            "configuration": self.configuration_fingerprint,
            "entities": dict(sorted(identity.entities.items())),
            "dependencies": sorted(set(self.dependencies)),
            "inputs": sorted({_normalized_path(path) for path in self.inputs}),
            "output": self.output.as_dict(),
        }
        if self.processing:
            result["processing"] = dict(self.processing)
        return result


@dataclass(frozen=True)
class ExecutionRecipe:
    """Non-semantic instructions for executing a work item."""

    command: tuple[str, ...]
    runtime_config: Path

    def as_dict(self) -> dict[str, Any]:
        """Encode the immutable command and runtime configuration path."""
        return {"command": list(self.command), "runtime_config": str(self.runtime_config)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionRecipe":
        """Decode an execution recipe from a scheduler assignment."""
        return cls(
            command=tuple(str(item) for item in value["command"]),
            runtime_config=Path(value["runtime_config"]),
        )


@dataclass(frozen=True)
class ResourceRequest:
    """Scheduler requirements that do not affect derivative freshness."""

    resource_class: str
    memory_gb: int = 32
    max_memory_gb: int = 256


@dataclass(frozen=True)
class WorkItemSpec:
    """Complete planner specification for one logical work item."""

    identity: WorkItemIdentity
    contract: WorkItemContract
    execution: ExecutionRecipe
    resources: ResourceRequest
    scope: str
    directory_label: str

    @classmethod
    def create(
        cls,
        *,
        key: str,
        module: str,
        project: str,
        participant: str,
        entities: Mapping[str, str],
        scope: str,
        module_lineage_id: int,
        config_fingerprint: str,
        directory_label: str,
        runtime_config: Path,
        command: Sequence[str],
        dependencies: Sequence[str],
        input_paths: Sequence[Path],
        output_root: Path,
        output_prefix: str | None,
        resource_class: str,
        output_format: str | None = None,
        memory_gb: int = 32,
        max_memory_gb: int = 256,
        expected_outputs: Sequence[Path] = (),
        processing: Mapping[str, Any] | None = None,
    ) -> "WorkItemSpec":
        """Construct the hierarchy from fields convenient for module planners.

        A project-scope work item takes the empty string as its participant;
        every other scope requires one. Raises ValueError otherwise.
        """
        participant = "" if participant is None else str(participant)
        if (scope == PROJECT_SCOPE) != (participant == ""):
            raise ValueError(
                f"Work item {key}: scope {scope!r} "
                + ("requires a participant" if not participant else "takes no participant")
            )
        if output_format is None:
            from nro.orchestration.catalog import module_descriptor

            output_format = module_descriptor(module).output_format
        return cls(
            identity=WorkItemIdentity(
                key=key,
                module=module,
                project=project,
                participant=participant,
                entities=dict(entities),
                module_lineage_id=module_lineage_id,
            ),
            contract=WorkItemContract(
                configuration_fingerprint=config_fingerprint,
                dependencies=tuple(dependencies),
                inputs=tuple(Path(path) for path in input_paths),
                output=OutputContract(
                    root=Path(output_root),
                    prefix=output_prefix,
                    expected=tuple(Path(path) for path in expected_outputs),
                    format=output_format,
                ),
                processing=dict(processing or {}),
            ),
            execution=ExecutionRecipe(
                command=tuple(str(value) for value in command),
                runtime_config=Path(runtime_config),
            ),
            resources=ResourceRequest(
                resource_class=resource_class,
                memory_gb=memory_gb,
                max_memory_gb=max_memory_gb,
            ),
            scope=scope,
            directory_label=directory_label,
        )

    @property
    def key(self) -> str:
        """Stable work-item key used by dependency references."""
        return self.identity.key

    @property
    def module(self) -> str:
        """Scientific module owning this work item."""
        return self.identity.module

    @property
    def project(self) -> str:
        """BIDS project identifier."""
        return self.identity.project

    @property
    def participant(self) -> str:
        """Participant identifier, or the empty string for a project-scope item."""
        return self.identity.participant

    @property
    def is_project_scope(self) -> bool:
        """Return whether this work item covers many participants of its project."""
        return self.scope == PROJECT_SCOPE

    @property
    def entities(self) -> Mapping[str, str]:
        """Applicable run, space, and smoothing identity fields."""
        return self.identity.entities

    @property
    def module_lineage_id(self) -> int:
        """Registry identifier for the selected module lineage."""
        return self.identity.module_lineage_id

    @property
    def config_fingerprint(self) -> str:
        """Fingerprint of the resolved scientific configuration."""
        return self.contract.configuration_fingerprint

    @property
    def dependencies(self) -> tuple[str, ...]:
        """Upstream work-item keys required before execution."""
        return self.contract.dependencies

    @property
    def input_paths(self) -> tuple[Path, ...]:
        """Declared external input paths for freshness assessment."""
        return self.contract.inputs

    @property
    def output_root(self) -> Path:
        """Root containing this work item's artifact products."""
        return self.contract.output.root

    @property
    def output_prefix(self) -> str | None:
        """Filename prefix for public outputs, when applicable."""
        return self.contract.output.prefix

    @property
    def expected_outputs(self) -> tuple[Path, ...]:
        """Exact required public output paths."""
        return self.contract.output.expected

    @property
    def command(self) -> tuple[str, ...]:
        """Argument vector stored in the execution recipe."""
        return self.execution.command

    @property
    def runtime_config(self) -> Path:
        """Path to the resolved execution configuration snapshot."""
        return self.execution.runtime_config

    @property
    def resource_class(self) -> str:
        """Worker resource class eligible to execute this work item."""
        return self.resources.resource_class

    @property
    def memory_gb(self) -> int:
        """Requested starting memory in gigabytes."""
        return self.resources.memory_gb

    @property
    def max_memory_gb(self) -> int:
        """Maximum memory allowed for retry escalation."""
        return self.resources.max_memory_gb

    @property
    def work_item_contract(self) -> dict[str, Any]:
        """Return the normalized semantic contract used for freshness."""
        from nro.orchestration.catalog import canonical_contract

        return canonical_contract(self.contract.as_dict(self.identity))

    @property
    def contract_fingerprint(self) -> str:
        """Return the hash of the substantive work-item contract."""
        return fingerprint(self.work_item_contract)

    @property
    def revision_fingerprint(self) -> str:
        """Return the revision hash used to track changes to the registered specification."""
        return fingerprint(
            {
                "contract_version": WORK_ITEM_CONTRACT_VERSION,
                "module": self.module,
                "config": self.config_fingerprint,
                "entities": self.entities,
            }
        )

    def as_record(self, *, compiled_contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Serialize storage fields, optionally using an owner-compiled contract.

        The scheduler may carry a contract from another scientific catalog.
        Supplying it avoids interpreting that catalog in the scheduler process.
        """
        contract = self.work_item_contract if compiled_contract is None else dict(compiled_contract)
        return {
            "work_item_key": self.key,
            "module": self.module,
            "project": self.project,
            "participant": self.participant,
            "entities_json": json.dumps(dict(self.entities), sort_keys=True),
            "scope": self.scope,
            "module_lineage_id": self.module_lineage_id,
            "resource_class": self.resource_class,
            "memory_gb": self.memory_gb,
            "max_memory_gb": self.max_memory_gb,
            "revision_fingerprint": self.revision_fingerprint,
            # Registry storage uses "artifact" for the concrete filesystem
            # evidence implementing this conceptual work-item contract.
            "artifact_contract_json": json.dumps(contract, sort_keys=True, separators=(",", ":")),
            "artifact_fingerprint": fingerprint(contract),
            "command_json": json.dumps(self.command),
            "runtime_config_path": str(self.runtime_config),
            "input_paths_json": json.dumps(contract["inputs"]),
            "output_root": contract["output"]["root"],
            "output_prefix": self.output_prefix,
            "expected_outputs_json": json.dumps(contract["output"]["expected"]),
        }

    def evolve(self, **changes: Any) -> "WorkItemSpec":
        """Return a changed specification while preserving its hierarchy."""
        identity_fields = {
            "key",
            "module",
            "project",
            "participant",
            "entities",
            "module_lineage_id",
        }
        contract_fields = {
            "config_fingerprint": "configuration_fingerprint",
            "dependencies": "dependencies",
            "input_paths": "inputs",
            "processing": "processing",
        }
        output_fields = {
            "output_root": "root",
            "output_prefix": "prefix",
            "expected_outputs": "expected",
            "output_format": "format",
        }
        execution_fields = {
            "command": "command",
            "runtime_config": "runtime_config",
        }
        resource_fields = {
            "resource_class": "resource_class",
            "memory_gb": "memory_gb",
            "max_memory_gb": "max_memory_gb",
        }
        top_level = {name for name in ("scope", "directory_label") if name in changes}
        recognized = (
            identity_fields
            | set(contract_fields)
            | set(output_fields)
            | set(execution_fields)
            | set(resource_fields)
            | top_level
        )
        unknown = set(changes) - recognized
        if unknown:
            raise TypeError(f"Unknown WorkItemSpec field(s): {', '.join(sorted(unknown))}")

        identity = replace(
            self.identity,
            **{name: changes[name] for name in identity_fields if name in changes},
        )
        output = replace(
            self.contract.output,
            **{
                target: changes[source]
                for source, target in output_fields.items()
                if source in changes
            },
        )
        contract = replace(
            self.contract,
            output=output,
            **{
                target: changes[source]
                for source, target in contract_fields.items()
                if source in changes
            },
        )
        execution = replace(
            self.execution,
            **{
                target: changes[source]
                for source, target in execution_fields.items()
                if source in changes
            },
        )
        resources = replace(
            self.resources,
            **{
                target: changes[source]
                for source, target in resource_fields.items()
                if source in changes
            },
        )
        return replace(
            self,
            identity=identity,
            contract=contract,
            execution=execution,
            resources=resources,
            **{name: changes[name] for name in top_level},
        )


@dataclass(frozen=True)
class ExecutionEnvelope:
    """Typed work claimed by a worker for one attempt."""

    work_item_id: int
    attempt_id: int
    work_item_key: str
    module: str
    project: str
    participant: str
    entities: Mapping[str, str]
    scope: str
    revision_fingerprint: str
    config_fingerprint: str
    work_item_contract: Mapping[str, Any]
    contract_fingerprint: str
    execution: ExecutionRecipe
    input_paths: tuple[Path, ...]
    output_root: Path
    output_prefix: str | None
    expected_outputs: tuple[Path, ...]
    log_path: Path
    resource_task_id: int | None = None
    target_step_id: str | None = None
    completed_resource_steps: tuple[str, ...] = ()
    retention_level: int | None = None

    def as_dict(self) -> dict[str, Any]:
        """Encode an assignment for the durable worker transport."""
        return {
            "work_item_id": self.work_item_id,
            "attempt_id": self.attempt_id,
            "work_item_key": self.work_item_key,
            "module": self.module,
            "project": self.project,
            "participant": self.participant,
            "entities": dict(self.entities),
            "scope": self.scope,
            "revision_fingerprint": self.revision_fingerprint,
            "config_fingerprint": self.config_fingerprint,
            "work_item_contract": dict(self.work_item_contract),
            "contract_fingerprint": self.contract_fingerprint,
            "execution": self.execution.as_dict(),
            "input_paths": [str(path) for path in self.input_paths],
            "output_root": str(self.output_root),
            "output_prefix": self.output_prefix,
            "expected_outputs": [str(path) for path in self.expected_outputs],
            "log_path": str(self.log_path),
            "resource_task_id": self.resource_task_id,
            "target_step_id": self.target_step_id,
            "completed_resource_steps": list(self.completed_resource_steps),
            "retention_level": self.retention_level,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionEnvelope":
        """Decode an assignment received through the durable worker transport."""
        return cls(
            work_item_id=int(value["work_item_id"]),
            attempt_id=int(value["attempt_id"]),
            work_item_key=str(value["work_item_key"]),
            module=str(value["module"]),
            project=str(value["project"]),
            participant=str(value["participant"]),
            entities=dict(value["entities"]),
            scope=str(value["scope"]),
            revision_fingerprint=str(value["revision_fingerprint"]),
            config_fingerprint=str(value["config_fingerprint"]),
            work_item_contract=dict(value["work_item_contract"]),
            contract_fingerprint=str(value["contract_fingerprint"]),
            execution=ExecutionRecipe.from_dict(value["execution"]),
            input_paths=tuple(Path(path) for path in value["input_paths"]),
            output_root=Path(value["output_root"]),
            output_prefix=value.get("output_prefix"),
            expected_outputs=tuple(Path(path) for path in value["expected_outputs"]),
            log_path=Path(value["log_path"]),
            resource_task_id=(
                None if value.get("resource_task_id") is None else int(value["resource_task_id"])
            ),
            target_step_id=(
                None if value.get("target_step_id") is None else str(value["target_step_id"])
            ),
            completed_resource_steps=tuple(
                str(step_id) for step_id in value.get("completed_resource_steps", ())
            ),
            retention_level=(
                None if value.get("retention_level") is None else int(value["retention_level"])
            ),
        )

    @classmethod
    def from_registry_row(cls, row: Mapping[str, Any]) -> "ExecutionEnvelope":
        """Decode the registry's storage representation at its boundary."""
        keys = set(row.keys())
        return cls(
            work_item_id=int(row["id"]),
            attempt_id=int(row["attempt_id"]),
            work_item_key=str(row["work_item_key"]),
            module=str(row["module"]),
            project=str(row["project"]),
            participant=str(row["participant"]),
            entities=json.loads(row["entities_json"]),
            scope=str(row["scope"]),
            revision_fingerprint=str(row["revision_fingerprint"]),
            config_fingerprint=str(row["config_fingerprint"]),
            work_item_contract=json.loads(row["artifact_contract_json"]),
            contract_fingerprint=str(row["artifact_fingerprint"]),
            execution=ExecutionRecipe(
                command=tuple(str(value) for value in json.loads(row["command_json"])),
                runtime_config=Path(row["runtime_config_path"]),
            ),
            input_paths=tuple(Path(value) for value in json.loads(row["input_paths_json"])),
            output_root=Path(row["output_root"]),
            output_prefix=row["output_prefix"],
            expected_outputs=tuple(
                Path(value) for value in json.loads(row["expected_outputs_json"])
            ),
            log_path=Path(row["log_path"]),
            resource_task_id=(
                None
                if "resource_task_id" not in keys or row["resource_task_id"] is None
                else int(row["resource_task_id"])
            ),
            target_step_id=(
                None
                if "target_step_id" not in keys or row["target_step_id"] is None
                else str(row["target_step_id"])
            ),
            completed_resource_steps=tuple(
                str(step_id)
                for step_id in json.loads(
                    row["completed_resource_steps_json"]
                    if "completed_resource_steps_json" in keys
                    else "[]"
                )
            ),
            retention_level=(
                None
                if "retention_level" not in keys or row["retention_level"] is None
                else int(row["retention_level"])
            ),
        )

"""Declarative, filesystem-backed execution graphs for nro modules.

The orchestration registry schedules work items. Each :class:`Runner`
owns one :class:`RunnerGraph`, which describes every step inside one such
work item before any step is considered for execution. The graph is
deterministic from resolved BIDS data and workflow configuration; filesystem
freshness affects execution records, never topology.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Generic, Iterable, Mapping, Optional, Sequence, TypeVar

from nro.definitions.store import fingerprint
from nro.engine.io import atomic_write_json


class NodeState(str, Enum):
    """Freshness outcome of a declared step in the current execution."""

    FRESH = "fresh"
    DIRTY = "dirty"


class StepKind(str, Enum):
    """Execution mechanism for a Python action, command, or directory-producing tool."""

    PYTHON = "python"
    COMMAND = "command"
    DIRECTORY = "directory"


Validator = Callable[[], tuple[bool, str]]
Action = Callable[[], None]
_SOURCE_DIGEST = re.compile(r"[0-9a-f]{64}")
_WORK_PREFIX = "$NRO_WORK/"
_RELOCATABLE_PREFIXES = ("$NRO_EXECUTION_SOURCE/", _WORK_PREFIX)
_RELOCATED_FLAG = "accept_relocated_signatures"
_TRANSLATED_FLAG = "accept_translated_command_signature"
_WAIVED_FIELDS = {
    _RELOCATED_FLAG: ("command_signature", "scientific_signature"),
    _TRANSLATED_FLAG: ("command_signature",),
}


def _declared_path(path: Path) -> Path:
    """Normalize a declared artifact path without following its final symlink."""
    path = Path(path).expanduser().absolute()
    return path.parent.resolve(strict=False) / path.name


def _contract_path(path: Path, work_root: Path | None = None) -> str:
    """Return a stable identity for paths inside captured source trees and WORK.

    Workers execute immutable source captures addressed by their content digest.
    A packaged resource can therefore move between capture directories without
    changing its role in a module graph. Its bytes remain ordinary step inputs;
    only the structural path stored in the runner contract is normalized here.

    Paths below ``work_root``, the private derivative root, are written as
    ``$NRO_WORK/`` paths, so contracts do not depend on where WORK lives.
    """
    value = str(path)
    if value.startswith(_RELOCATABLE_PREFIXES):
        return value
    resolved = _declared_path(path)
    if work_root is not None:
        try:
            return _WORK_PREFIX + resolved.relative_to(work_root).as_posix()
        except ValueError:
            pass
    source_value = os.environ.get("NRO_EXECUTION_SOURCE_ROOT")
    if not source_value:
        return str(resolved)
    source = Path(source_value).resolve(strict=False)
    try:
        relative = resolved.relative_to(source)
    except ValueError:
        try:
            captured = resolved.relative_to(source.parent)
        except ValueError:
            return str(resolved)
        if len(captured.parts) < 2 or _SOURCE_DIGEST.fullmatch(captured.parts[0]) is None:
            return str(resolved)
        relative = Path(*captured.parts[1:])
    return "$NRO_EXECUTION_SOURCE/" + relative.as_posix()


def _canonical_contract_node(
    node: Mapping[str, object], work_root: Path | None = None
) -> dict[str, object]:
    """Normalize relocatable paths in a serialized step declaration."""
    normalized = dict(node)
    for key in ("inputs", "outputs"):
        values = normalized.get(key)
        if isinstance(values, list):
            normalized[key] = [
                _contract_path(Path(value), work_root) if isinstance(value, str) else value
                for value in values
            ]
    return normalized


def _translated_contract_nodes(
    nodes: object,
    work_root: Path | None,
    move: Callable[[str], str] | None = None,
) -> list[dict[str, object]]:
    """Translate stored nodes to the current path form and layout.

    Inputs and outputs below ``work_root`` become ``$NRO_WORK/`` paths. A
    command signature cannot be recomputed from a stored contract, so a node
    whose paths changed this way accepts the current command signature once.
    Scientific signatures do not depend on this translation and are still
    compared.

    ``move`` maps a ``$NRO_WORK/`` path of an older layout to its current path.
    A node with moved paths accepts both current signatures once, as after a
    project rename, because commands and parameters may name the moved paths.

    A path-derived ID is recomputed from the translated outputs, and
    dependency IDs follow.
    """
    if not isinstance(nodes, list):
        return []
    translated: list[dict[str, object]] = []
    id_map: dict[str, str] = {}
    for raw in nodes:
        if not isinstance(raw, Mapping):
            continue
        node = _canonical_contract_node(raw, work_root)
        if node.get("inputs") != raw.get("inputs") or node.get("outputs") != raw.get("outputs"):
            node[_TRANSLATED_FLAG] = True
        canonical_outputs = node.get("outputs")
        if move is not None:
            moved = False
            for key in ("inputs", "outputs"):
                values = node.get(key)
                if isinstance(values, list):
                    rewritten = [
                        move(value)
                        if isinstance(value, str) and value.startswith(_WORK_PREFIX)
                        else value
                        for value in values
                    ]
                    moved = moved or rewritten != values
                    node[key] = rewritten
            if moved:
                node[_RELOCATED_FLAG] = True
        old_id = raw.get("id")
        old_outputs = raw.get("outputs")
        new_outputs = node.get("outputs")
        if (
            isinstance(old_id, str)
            and isinstance(old_outputs, list)
            and isinstance(canonical_outputs, list)
            and isinstance(new_outputs, list)
            and old_outputs
        ):
            derived = {
                RunnerGraph._node_id(
                    [Path(value) for value in old_outputs if isinstance(value, str)]
                ),
                RunnerGraph._node_id(
                    [Path(value) for value in canonical_outputs if isinstance(value, str)]
                ),
            }
            if old_id in derived:
                new_id = RunnerGraph._node_id(
                    [Path(value) for value in new_outputs if isinstance(value, str)], work_root
                )
                if new_id != old_id:
                    id_map[old_id] = new_id
                    node["id"] = new_id
        translated.append(node)
    for node in translated:
        dependencies = node.get("dependencies")
        if isinstance(dependencies, list):
            node["dependencies"] = [id_map.get(str(value), str(value)) for value in dependencies]
    return translated


def _normalized_command(
    command: Sequence[str],
    work_root: Path | None = None,
    work_root_spellings: Sequence[str] = (),
) -> list[str]:
    """Normalize equivalent long-option spellings for a scientific signature."""
    normalized: list[str] = []
    for token in (str(value) for value in command):
        if token.startswith("--") and "=" in token:
            option, value = token.split("=", 1)
            normalized.extend((option, value))
        else:
            normalized.append(token)
    if (
        len(normalized) >= 4
        and Path(normalized[0]).name in {"apptainer", "singularity"}
        and normalized[1:3] == ["run", "--cleanenv"]
        and normalized[3].endswith(".sif")
    ):
        # Executable SIF files use the host's run-singularity shebang helper.
        # An explicit runtime invocation is the portable form of the same runscript.
        normalized = normalized[3:]
    return [
        _substitute_work_root(
            _contract_path(Path(token), work_root) if Path(token).is_absolute() else token,
            work_root_spellings,
        )
        for token in normalized
    ]


def _substitute_work_root(token: str, spellings: Sequence[str]) -> str:
    """Write WORK paths embedded in a compound command token as ``$NRO_WORK/`` paths.

    Some tools take paths inside larger arguments, such as ANTs'
    ``[prefix,warped]`` outputs or ``name=path`` options.
    """
    for spelling in spellings:
        token = token.replace(spelling.rstrip("/") + "/", _WORK_PREFIX)
    return token


def relocate_runner_contract(
    contract: Mapping[str, object], rewrite_path: Callable[[str], str]
) -> dict[str, object]:
    """Relocate declared paths and path-derived node identities without losing success."""
    relocated = dict(contract)
    id_map: dict[str, str] = {}
    collections: dict[str, list[dict[str, object]]] = {}
    for collection in ("topology", "nodes"):
        raw_nodes = contract.get(collection)
        nodes = (
            [dict(node) for node in raw_nodes if isinstance(node, Mapping)]
            if isinstance(raw_nodes, list)
            else []
        )
        for node in nodes:
            path_changed = False
            old_outputs = node.get("outputs")
            old_paths = (
                [Path(value) for value in old_outputs if isinstance(value, str)]
                if isinstance(old_outputs, list)
                else []
            )
            for field_name in ("inputs", "outputs"):
                values = node.get(field_name)
                if isinstance(values, list):
                    translated = [
                        rewrite_path(value) if isinstance(value, str) else value for value in values
                    ]
                    path_changed = path_changed or translated != values
                    node[field_name] = translated
            old_id = node.get("id")
            if isinstance(old_id, str) and old_paths and old_id == RunnerGraph._node_id(old_paths):
                new_outputs = node.get("outputs")
                if isinstance(new_outputs, list):
                    new_id = RunnerGraph._node_id(
                        [Path(value) for value in new_outputs if isinstance(value, str)]
                    )
                    id_map[old_id] = new_id
                    node["id"] = new_id
            if path_changed:
                node["accept_relocated_signatures"] = True
        collections[collection] = nodes
    for nodes in collections.values():
        for node in nodes:
            dependencies = node.get("dependencies")
            if isinstance(dependencies, list):
                node["dependencies"] = [
                    id_map.get(str(value), str(value)) for value in dependencies
                ]
    relocated.update(collections)
    return relocated


def path_mtime(path: Path) -> float:
    """Return the latest mtime beneath an artifact without failing on absence."""
    if not path.exists():
        return float("-inf")
    try:
        if path.is_file():
            return float(path.stat().st_mtime)
        newest = float(path.stat().st_mtime)
        for root, dirs, files in os.walk(path):
            for name in (*dirs, *files):
                try:
                    newest = max(newest, float((Path(root) / name).stat().st_mtime))
                except OSError:
                    pass
        return newest
    except OSError:
        return float("-inf")


def output_mtime(path: Path) -> float:
    """Return when a step produced an output.

    A symlinked output counts from when the link was written, not from its
    target's mtime. Pass-through steps link to unchanged source files, and
    their targets can be much older than the step's inputs.
    """
    if path.is_symlink():
        try:
            return float(path.lstat().st_mtime)
        except OSError:
            return float("-inf")
    return path_mtime(path)


def artifact_decision(
    outputs: Iterable[Path],
    force: bool,
    *,
    inputs: Iterable[Optional[Path]] = (),
    freshness_marker: Optional[Path] = None,
) -> tuple[bool, str]:
    """Apply the shared file-artifact freshness rule."""
    output_paths = [Path(path) for path in outputs]
    if not output_paths:
        raise ValueError(
            "A resumable step must declare at least one output file (a public artifact); "
            "use an end-of-step completion breadcrumb for directory-producing tools."
        )
    directories = [str(path) for path in output_paths if path.is_dir()]
    if directories:
        raise ValueError(
            "Resumable outputs must be files, not mutable directories; use a completion "
            "breadcrumb: " + ", ".join(directories)
        )
    if force:
        return True, "Forced re-run requested."
    missing = [str(path) for path in output_paths if not path.exists() or path.stat().st_size == 0]
    if missing:
        return True, "Missing or empty outputs: " + ", ".join(missing)
    freshness_path = Path(freshness_marker) if freshness_marker is not None else None
    if freshness_path is not None and freshness_path not in output_paths:
        raise ValueError("A freshness marker must also be a declared output.")
    input_paths = [Path(path) for path in inputs if path is not None and Path(path).exists()]
    if not input_paths:
        return False, "Output(s) exist and are up to date."
    oldest_output = (
        output_mtime(freshness_path)
        if freshness_path is not None
        else min(output_mtime(path) for path in output_paths)
    )
    stale_inputs = [str(path) for path in input_paths if path_mtime(path) > oldest_output]
    if stale_inputs:
        return True, "Re-running because inputs are newer than outputs: " + ", ".join(stale_inputs)
    return False, "Output(s) exist and are up to date."


@dataclass(frozen=True)
class Step:
    """Immutable declaration of one transform in a module DAG."""

    name: str
    inputs: tuple[Path, ...]
    outputs: tuple[Path, ...]
    kind: StepKind
    id: str = ""
    action: Optional[Action] = field(default=None, repr=False, compare=False)
    command: tuple[str, ...] = ()
    force: bool = False
    validate: Optional[Validator] = field(default=None, repr=False, compare=False)
    after: tuple[str, ...] = ()
    env: Optional[Mapping[str, str]] = field(default=None, repr=False, compare=False)
    cwd: Optional[Path] = None
    direct: bool = False
    prepare: Optional[Action] = field(default=None, repr=False, compare=False)
    finalize: Optional[Action] = field(default=None, repr=False, compare=False)
    directory: Optional[Path] = None
    breadcrumb: Optional[Path] = None
    breadcrumb_text: str = "complete\n"
    reset_directory: bool = True
    completion_boundary: bool = False
    scientific_signature: str = ""
    resource_class: str | None = field(default=None, compare=False)
    freshness_marker: Optional[Path] = field(default=None, compare=False)

    @staticmethod
    def _scientific_signature(parameters: object | None) -> str:
        """Return a canonical signature for explicit scientific parameters."""
        return "" if parameters is None else fingerprint(parameters)

    def with_parameters(self, parameters: object) -> "Step":
        """Return this declaration bound to additional scientific parameters."""
        combined = {
            "existing_signature": self.scientific_signature or None,
            "parameters": parameters,
        }
        return replace(self, scientific_signature=fingerprint(combined))

    @classmethod
    def python(
        cls,
        *,
        name: str,
        inputs: Sequence[Optional[Path]] = (),
        outputs: Sequence[Path],
        action: Action,
        id: str = "",
        force: bool = False,
        validate: Optional[Validator] = None,
        after: Sequence[str] = (),
        completion_boundary: bool = False,
        parameters: object | None = None,
        resource_class: str | None = None,
    ) -> "Step":
        """Declare a Python action without executing it.

        Inputs determine producer edges; after adds explicit predecessor IDs.
        Outputs must be durable files. An optional validator returns validity and
        a diagnostic reason; completion_boundary marks a public recovery boundary.
        """
        return cls(
            id=id,
            name=name,
            inputs=tuple(Path(path) for path in inputs if path is not None),
            outputs=tuple(Path(path) for path in outputs),
            kind=StepKind.PYTHON,
            action=action,
            force=bool(force),
            validate=validate,
            after=tuple(after),
            completion_boundary=bool(completion_boundary),
            scientific_signature=cls._scientific_signature(parameters),
            resource_class=resource_class,
        )

    @classmethod
    def command_step(
        cls,
        command: Sequence[str],
        *,
        name: str = "",
        inputs: Sequence[Optional[Path]] = (),
        outputs: Sequence[Path],
        id: str = "",
        force: bool = False,
        validate: Optional[Validator] = None,
        after: Sequence[str] = (),
        env: Optional[Mapping[str, str]] = None,
        cwd: Optional[Path] = None,
        direct: bool = False,
        prepare: Optional[Action] = None,
        finalize: Optional[Action] = None,
        freshness_marker: Optional[Path] = None,
        parameters: object | None = None,
        resource_class: str | None = None,
    ) -> "Step":
        """Declare an external command and its file boundary.

        prepare and finalize run around execution. direct bypasses the container;
        env and cwd apply to the command. No command runs in this factory.
        """
        return cls(
            id=id,
            name=name,
            inputs=tuple(Path(path) for path in inputs if path is not None),
            outputs=tuple(Path(path) for path in outputs),
            kind=StepKind.COMMAND,
            command=tuple(str(value) for value in command),
            force=bool(force),
            validate=validate,
            after=tuple(after),
            env=None if env is None else dict(env),
            cwd=None if cwd is None else Path(cwd),
            direct=bool(direct),
            prepare=prepare,
            finalize=finalize,
            freshness_marker=(None if freshness_marker is None else Path(freshness_marker)),
            scientific_signature=cls._scientific_signature(parameters),
            resource_class=resource_class,
        )

    @classmethod
    def directory_step(
        cls,
        *,
        name: str,
        directory: Path,
        breadcrumb: Path,
        action: Action,
        validate: Validator,
        inputs: Sequence[Optional[Path]] = (),
        outputs: Sequence[Path] = (),
        id: str = "",
        force: bool = False,
        after: Sequence[str] = (),
        breadcrumb_text: str = "complete\n",
        reset_directory: bool = True,
        completion_boundary: bool = False,
        parameters: object | None = None,
        resource_class: str | None = None,
    ) -> "Step":
        """Declare a tool-owned directory with validated completion.

        The breadcrumb is published only after action and validation succeed.
        reset_directory permits removal of an incomplete directory on execution;
        additional outputs remain part of the declared file boundary.
        """
        additional = tuple(Path(path) for path in outputs)
        marker = Path(breadcrumb)
        return cls(
            id=id,
            name=name,
            inputs=tuple(Path(path) for path in inputs if path is not None),
            outputs=(*additional, marker),
            kind=StepKind.DIRECTORY,
            action=action,
            force=bool(force),
            validate=validate,
            after=tuple(after),
            directory=Path(directory),
            breadcrumb=marker,
            breadcrumb_text=breadcrumb_text,
            reset_directory=bool(reset_directory),
            completion_boundary=bool(completion_boundary),
            scientific_signature=cls._scientific_signature(parameters),
            resource_class=resource_class,
        )


_Products = TypeVar("_Products")


@dataclass(frozen=True)
class StagePlan(Generic[_Products]):
    """Group immutable step declarations with their named downstream products."""

    steps: tuple[Step, ...]
    products: _Products

    def __post_init__(self) -> None:
        """Reject accidental non-step declarations at the construction boundary."""
        if any(not isinstance(step, Step) for step in self.steps):
            raise TypeError("StagePlan.steps must contain only Step declarations")


@dataclass
class StepResult:
    """Runtime state for one immutable :class:`Step` definition."""

    should_run: bool
    reason: str
    state: Optional[NodeState] = None
    number: Optional[int] = None
    execution: Optional[str] = None


@dataclass
class RunnerOperation:
    """A numbered diagnostic operation outside the artifact DAG."""

    step: int
    name: str
    outputs: tuple[Path, ...]
    execution: str
    reason: str = ""


class RunnerGraph:
    """A Runner-owned module DAG, populated and frozen before execution."""

    def __init__(self, module_name: str, *, work_root: Path | None = None) -> None:
        """Create an empty mutable graph with no execution results.

        ``work_root`` is the private derivative root. Contracts and
        path-derived step IDs write paths below it as ``$NRO_WORK/`` paths.
        """
        self.module_name = str(module_name)
        self.work_root = None if work_root is None else Path(work_root).resolve(strict=False)
        self.layout_move: Callable[[str], str] | None = None
        self.step_root: Path | None = None
        # Step keys that a group of steps owns together; see Runner.share_work_directory.
        self.shared_step_keys: set[str] = set()
        self._work_root_spellings: tuple[str, ...] = (
            ()
            if work_root is None
            else tuple(
                dict.fromkeys((str(self.work_root), str(Path(work_root).expanduser().absolute())))
            )
        )
        self._steps: list[Step] = []
        self._by_id: dict[str, Step] = {}
        self._dependencies: dict[str, tuple[str, ...]] = {}
        self._order: tuple[str, ...] = ()
        self._producers: dict[Path, str] = {}
        self._directory_owners: dict[Path, str] = {}
        self._directory_readers: dict[str, tuple[str, ...]] = {}
        self._frozen = False
        self._results: dict[str, StepResult] = {}
        self.operations: list[RunnerOperation] = []

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return declarations in insertion order as an immutable tuple."""
        return tuple(self._steps)

    @property
    def frozen(self) -> bool:
        """Return whether topology has been finalized for traversal."""
        return self._frozen

    @property
    def results(self) -> Mapping[str, StepResult]:
        """Expose step execution records indexed by declared step ID."""
        return dict(self._results)

    @staticmethod
    def _node_id(outputs: Sequence[Path], work_root: Path | None = None) -> str:
        label = Path(outputs[0]).name if outputs else "operation"
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "operation"
        identity = "\0".join(
            str(path)
            if str(path).startswith(_RELOCATABLE_PREFIXES)
            else _contract_path(path, work_root)
            if work_root is not None
            else str(_declared_path(path))
            for path in outputs
        ).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()[:12]
        return f"{slug}-{digest}"

    def add(self, step: Step) -> Step:
        """Add a step definition; no freshness check or action occurs here."""
        if self._frozen:
            raise RuntimeError("Cannot add a step after the runner graph is frozen.")
        if not isinstance(step, Step):
            raise TypeError(f"RunnerGraph.add() requires a Step, got {type(step).__name__}")
        if not step.outputs:
            raise ValueError(f"Step {step.name!r} must declare at least one output file.")
        if step.resource_class not in {None, "gpu"}:
            raise ValueError(
                f"Step {step.name!r} uses unsupported resource class {step.resource_class!r}"
            )
        normalized = replace(
            step,
            id=step.id or self._node_id(step.outputs, self.work_root),
            inputs=tuple(Path(path) for path in step.inputs),
            outputs=tuple(Path(path) for path in step.outputs),
            freshness_marker=(
                None if step.freshness_marker is None else Path(step.freshness_marker)
            ),
        )
        if (
            normalized.freshness_marker is not None
            and normalized.freshness_marker not in normalized.outputs
        ):
            raise ValueError(
                f"Step {normalized.name!r} has a freshness marker that is not a declared output."
            )
        if normalized.id in self._by_id:
            raise ValueError(f"Duplicate step id in module DAG: {normalized.id}")
        self._steps.append(normalized)
        self._by_id[normalized.id] = normalized
        return normalized

    def freeze(self) -> "RunnerGraph":
        """Validate topology, infer artifact edges, and make the graph immutable."""
        if self._frozen:
            return self
        producers: dict[Path, str] = {}
        for step in self._steps:
            for output in step.outputs:
                path = _declared_path(output)
                previous = producers.get(path)
                if previous is not None:
                    raise ValueError(
                        f"Output {output} is produced by both {previous!r} and {step.id!r}."
                    )
                producers[path] = step.id

        self._check_step_directories()

        dependencies: dict[str, set[str]] = {step.id: set(step.after) for step in self._steps}
        for step in self._steps:
            unknown = dependencies[step.id] - self._by_id.keys()
            if unknown:
                raise ValueError(
                    f"Step {step.id!r} names unknown dependencies: {', '.join(sorted(unknown))}"
                )
            dependencies[step.id].update(
                producer
                for path in step.inputs
                if (producer := producers.get(_declared_path(path))) is not None
                and producer != step.id
            )

        dependents: dict[str, list[str]] = defaultdict(list)
        indegree = {step.id: len(dependencies[step.id]) for step in self._steps}
        insertion = {step.id: index for index, step in enumerate(self._steps)}
        for child, parents in dependencies.items():
            for parent in parents:
                dependents[parent].append(child)
        ready = sorted((key for key, value in indegree.items() if value == 0), key=insertion.get)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for child in sorted(dependents[current], key=insertion.get):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort(key=insertion.get)
        if len(order) != len(self._steps):
            cyclic = sorted(key for key, value in indegree.items() if value)
            raise ValueError("Module DAG contains a cycle involving: " + ", ".join(cyclic))

        self._dependencies = {
            key: tuple(sorted(values, key=insertion.get)) for key, values in dependencies.items()
        }
        self._order = tuple(order)
        self._producers = producers
        # Files inside a directory step's directory are not declared outputs,
        # so they create no dependency edge. Track their readers separately:
        # the edges belong to the stored runner contract, and adding them
        # would change every existing contract.
        self._directory_owners = {
            _declared_path(step.directory): step.id
            for step in self._steps
            if step.kind is StepKind.DIRECTORY and step.directory is not None
        }
        readers: dict[str, list[str]] = defaultdict(list)
        for step in (self._by_id[key] for key in self._order):
            for path in step.inputs:
                if producers.get(_declared_path(path)) is not None:
                    continue
                owner = self._directory_owner(path)
                if owner is not None and owner != step.id and step.id not in readers[owner]:
                    readers[owner].append(step.id)
        self._directory_readers = {key: tuple(value) for key, value in readers.items()}
        self._frozen = True
        return self

    def _directory_owner(self, path: Path) -> str | None:
        """Return the directory step whose directory contains ``path``, if any."""
        declared = _declared_path(path)
        for parent in declared.parents:
            owner = self._directory_owners.get(parent)
            if owner is not None:
                return owner
        return None

    def steps_with_key(self, key: str) -> tuple[Step, ...]:
        """Return the steps whose intermediates lie in the directory ``key``."""
        return tuple(step for step in self._steps if self.step_key(step) == key)

    def step_key(self, step: Step | str) -> str | None:
        """Return the work directory name that owns a step's intermediates.

        Return None when the graph declares no step root or the step writes no
        intermediates.
        """
        step = self._by_id[step] if isinstance(step, str) else step
        keys = self._step_keys(step)
        return next(iter(keys)) if len(keys) == 1 else None

    def _step_keys(self, step: Step) -> set[str]:
        if self.step_root is None:
            return set()
        root = _declared_path(self.step_root)
        # Without an execution context there is no intermediate root; files
        # below the declared step root are then the step's intermediates.
        boundary = root if self.work_root is None else self.work_root
        keys = set()
        directory = None if step.directory is None else _declared_path(step.directory)
        for path in (*step.outputs, step.directory, step.breadcrumb):
            if path is None:
                continue
            declared = _declared_path(path)
            if declared.is_relative_to(boundary):
                relative = declared.relative_to(root) if declared.is_relative_to(root) else None
                # Only a directory step's own directory may sit directly below
                # the step root; every file needs a step directory above it.
                minimum = 1 if declared == directory else 2
                keys.add(
                    relative.parts[0]
                    if relative is not None and len(relative.parts) >= minimum
                    else ""
                )
        return keys

    def _check_step_directories(self) -> None:
        """Require one directory per step for intermediates below the step root.

        A graph that sets ``step_root`` keeps each step's intermediates in
        ``step_root/<step key>/``. No intermediate may lie elsewhere, and no two
        steps may share a step key, so a step's directory can be removed or
        reset without touching another step's files. A key in
        ``shared_step_keys`` is the exception: its steps own it together.
        """
        if self.step_root is None or self.work_root is None:
            return
        owners: dict[str, str] = {}
        problems: list[str] = []
        for step in self._steps:
            keys = self._step_keys(step)
            if "" in keys:
                problems.append(f"{step.name!r} writes intermediates outside a step directory")
            elif len(keys) > 1:
                problems.append(
                    f"{step.name!r} writes into several step directories: {', '.join(sorted(keys))}"
                )
            elif keys:
                key = next(iter(keys))
                if key in owners and key not in self.shared_step_keys:
                    problems.append(
                        f"{step.name!r} and {owners[key]!r} share step directory {key!r}"
                    )
                owners[key] = step.name
        if problems:
            raise ValueError("Invalid per-step work layout: " + "; ".join(problems))

    def ordered_steps(self) -> tuple[Step, ...]:
        """Return topologically ordered declarations; raise RuntimeError before freeze."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before traversal.")
        return tuple(self._by_id[key] for key in self._order)

    def dependencies(self, step: Step | str) -> tuple[str, ...]:
        """Return predecessor IDs for a step in a frozen graph."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading dependencies.")
        key = step if isinstance(step, str) else step.id
        return self._dependencies[key]

    def producer(self, path: Path) -> str | None:
        """Return the ID of the step that produces ``path``, if any.

        A file inside a directory step's directory is produced by that step
        even though only the step's manifest is a declared output.
        """
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading producers.")
        return self._producers.get(_declared_path(path)) or self._directory_owner(path)

    def directory_readers(self, step: Step | str) -> tuple[str, ...]:
        """Return steps that read files inside a directory step's directory."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading directory readers.")
        key = step if isinstance(step, str) else step.id
        return self._directory_readers.get(key, ())

    def directory_sources(self, step: Step | str) -> tuple[str, ...]:
        """Return directory steps whose directories this step reads files from."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading directory sources.")
        key = step if isinstance(step, str) else step.id
        return tuple(owner for owner, readers in self._directory_readers.items() if key in readers)

    def consumers(self, step: Step | str) -> tuple[str, ...]:
        """Return declared dependents and directory readers of one step."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading consumers.")
        key = step if isinstance(step, str) else step.id
        dependents = tuple(child for child, parents in self._dependencies.items() if key in parents)
        return tuple(dict.fromkeys((*dependents, *self.directory_readers(key))))

    def affected(self, step: Step | str) -> frozenset[str]:
        """Return every step that transitively consumes one step's artifacts.

        Unlike ``descendants``, this follows directory readers as well as
        declared edges.
        """
        root = step if isinstance(step, str) else step.id
        found: set[str] = set()
        pending = list(self.consumers(root))
        while pending:
            current = pending.pop()
            if current in found:
                continue
            found.add(current)
            pending.extend(self.consumers(current))
        return frozenset(found)

    def external_inputs(self) -> tuple[Path, ...]:
        """Return declared inputs that no step in this graph produces."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading external inputs.")
        produced = {_declared_path(output) for step in self._steps for output in step.outputs}
        return tuple(
            dict.fromkeys(
                input_path
                for step in self.ordered_steps()
                for input_path in step.inputs
                if _declared_path(input_path) not in produced
                and self._directory_owner(input_path) is None
            )
        )

    def descendants(self, step: Step | str) -> frozenset[str]:
        """Return every transitive dependent of one step."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading descendants.")
        root = step if isinstance(step, str) else step.id
        dependents: dict[str, set[str]] = defaultdict(set)
        for child, parents in self._dependencies.items():
            for parent in parents:
                dependents[parent].add(child)
        found: set[str] = set()
        pending = list(dependents[root])
        while pending:
            current = pending.pop()
            if current in found:
                continue
            found.add(current)
            pending.extend(dependents[current])
        return frozenset(found)

    def record_decision(self, step: Step, *, should_run: bool, reason: str) -> None:
        """Record the first freshness decision for a step.

        Raise RuntimeError if the graph is mutable or a decision already exists.
        """
        if not self._frozen:
            raise RuntimeError("Cannot record execution state for an unfrozen graph.")
        if step.id in self._results:
            raise RuntimeError(f"Step {step.id!r} received more than one freshness decision.")
        self._results[step.id] = StepResult(bool(should_run), str(reason))

    def revise_decision(self, step: Step, *, should_run: bool, reason: str) -> None:
        """Update an existing decision during recovery; reject steps with no decision."""
        result = self._results.get(step.id)
        if result is None:
            raise RuntimeError(f"Step {step.id!r} has no freshness decision to revise.")
        result.should_run = bool(should_run)
        result.reason = str(reason)

    def state(self, step: Step | str) -> Optional[NodeState]:
        """Return the recorded freshness state, or None before a result is available."""
        key = step if isinstance(step, str) else step.id
        result = self._results.get(key)
        return None if result is None else result.state

    def record_step(
        self,
        *,
        step: int,
        name: str,
        outputs: Iterable[Path | str] = (),
        status: str,
        reason: Optional[str] = None,
    ) -> None:
        """Attach a displayed execution event to its declared step or logged operation.

        Reject ambiguous output matches and execution before a freshness decision.
        """
        displayed = tuple(Path(value) for value in outputs if str(value).strip())
        displayed_paths = {_declared_path(path) for path in displayed}
        for operation in reversed(self.operations):
            if operation.step == int(step):
                operation.execution = status
                if reason:
                    operation.reason = reason
                return
        for definition in self._steps:
            result = self._results.get(definition.id)
            if result is not None and result.number == int(step):
                result.execution = status
                if reason:
                    result.reason = reason
                if status in {"success", "error"}:
                    result.state = NodeState.DIRTY
                elif status in {"skipping", "fresh"}:
                    result.state = NodeState.FRESH
                return
        matches = [
            definition
            for definition in self._steps
            if {_declared_path(path) for path in definition.outputs} == displayed_paths
        ]
        if len(matches) != 1:
            if displayed:
                raise RuntimeError(
                    f"Runner step {step:03d} ({name}) does not match exactly one declared "
                    "DAG step: " + ", ".join(str(path) for path in displayed)
                )
            self.record_operation(
                step=step,
                name=name,
                outputs=displayed,
                status=status,
                reason=reason or "Non-resumable runner operation.",
            )
            return
        definition = matches[0]
        result = self._results.get(definition.id)
        if result is None:
            raise RuntimeError(
                f"Runner step {step:03d} ({name}) executed before its freshness decision."
            )
        result.number = int(step)
        result.execution = status
        if reason:
            result.reason = reason
        if status in {"success", "error"}:
            result.state = NodeState.DIRTY
        elif status in {"skipping", "fresh"}:
            result.state = NodeState.FRESH

    def record_operation(
        self,
        *,
        step: int,
        name: str,
        outputs: Iterable[Path | str] = (),
        status: str,
        reason: Optional[str] = None,
    ) -> None:
        """Append an aggregate or non-resumable operation to execution history."""
        self.operations.append(
            RunnerOperation(
                step=int(step),
                name=name,
                outputs=tuple(Path(value) for value in outputs if str(value).strip()),
                execution=status,
                reason=reason or "Aggregate or non-resumable operation.",
            )
        )

    def canonical_outputs(self, outputs: Iterable[Path | str]) -> tuple[Path, ...]:
        """Return declared output ordering when the supplied paths identify a step."""
        displayed = tuple(Path(value) for value in outputs if str(value).strip())
        displayed_paths = {_declared_path(path) for path in displayed}
        for step in self._steps:
            if {_declared_path(path) for path in step.outputs} == displayed_paths:
                return step.outputs
        return displayed

    def _contract_step(self, step: Step) -> dict[str, object]:
        contract: dict[str, object] = {
            "id": step.id,
            "name": step.name,
            "kind": step.kind.value,
            "inputs": [_contract_path(path, self.work_root) for path in step.inputs],
            "outputs": [_contract_path(path, self.work_root) for path in step.outputs],
            "dependencies": list(self._dependencies[step.id]),
        }
        if step.scientific_signature:
            contract["scientific_signature"] = step.scientific_signature
        if step.kind is StepKind.COMMAND:
            contract["command_signature"] = fingerprint(
                _normalized_command(step.command, self.work_root, self._work_root_spellings)
            )
        return contract

    def contract_payload(self, *, signature: str) -> dict[str, object]:
        """Serialize a fully completed step contract.

        Runtime decisions are excluded. Every node is included because this
        method records successful completion of the whole graph. Calling before
        freeze raises RuntimeError.
        """
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before serialization.")
        return {
            "version": 4,
            "module": self.module_name,
            "signature": str(signature),
            "topology": self._contract_topology(),
            "nodes": [self._contract_step(step) for step in self.ordered_steps()],
        }

    def _contract_topology(self) -> list[dict[str, object]]:
        """Return structural declarations for the current frozen graph."""
        structural_fields = ("id", "kind", "inputs", "outputs", "dependencies")
        return [
            {key: node.get(key) for key in structural_fields}
            for step in self.ordered_steps()
            for node in (self._contract_step(step),)
        ]

    def _stored_topology(self, contract: Mapping[str, object]) -> object:
        """Read topology from a current or legacy runner contract."""
        if int(contract.get("version", 0) or 0) >= 4:
            nodes = contract.get("topology")
        else:
            nodes = contract.get("nodes")
        if not isinstance(nodes, list):
            return nodes
        structural_fields = ("id", "kind", "inputs", "outputs", "dependencies")
        return [
            {key: node.get(key) for key in structural_fields}
            for node in _translated_contract_nodes(nodes, self.work_root, self.layout_move)
        ]

    def bind_contract(self, path: Path, *, signature: str) -> None:
        """Validate immutable topology against its prior work-item contract."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before binding its contract.")
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        if not isinstance(existing, dict) or existing.get("signature") != signature:
            return
        if int(existing.get("version", 0) or 0) < 3:
            # Version 2 had only a whole-DAG guard. Let the first version 3
            # execution adopt node-level contracts without treating the
            # contract-format migration as a scientific topology change.
            return
        current_topology = self._contract_topology()
        if (
            existing.get("module") != self.module_name
            or self._stored_topology(existing) != current_topology
        ):
            raise RuntimeError(
                "Module DAG topology changed under an immutable source/workflow "
                f"contract ({signature})."
            )

    def step_contract_changes(self, path: Path, *, signature: str) -> dict[str, str]:
        """Return why existing outputs lack a matching successful step contract."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before comparing contracts.")

        existing_output_steps = {
            step.id
            for step in self.ordered_steps()
            if any(output.exists() for output in step.outputs)
        }
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {step_id: "missing_contract" for step_id in existing_output_steps}
        except (OSError, json.JSONDecodeError):
            return {step_id: "unreadable_contract" for step_id in existing_output_steps}
        if not isinstance(existing, dict):
            return {step_id: "invalid_contract" for step_id in existing_output_steps}
        if existing.get("signature") == signature:
            self.bind_contract(path, signature=signature)
        old_nodes = existing.get("nodes")
        if not isinstance(old_nodes, list):
            return {step_id: "invalid_contract" for step_id in existing_output_steps}
        previous_version = int(existing.get("version", 0) or 0)
        if previous_version < 3:
            # Version 2 cannot identify the scientific parameters of one node.
            # Existing artifact and completion validators govern its adoption.
            return {}
        previous = {
            str(node.get("id")): node
            for node in _translated_contract_nodes(old_nodes, self.work_root, self.layout_move)
            if node.get("id")
        }
        changed: dict[str, str] = {}
        for step in self.ordered_steps():
            old = previous.get(step.id)
            if old is None:
                if step.id in existing_output_steps:
                    changed[step.id] = "unrecorded_step"
                continue
            current = self._contract_step(step)
            # Names are presentation. Commands contribute only their normalized
            # signature; factories separately declare parameters used by Python
            # actions and compound command steps.
            comparable_old = {key: value for key, value in old.items() if key != "name"}
            comparable_current = {key: value for key, value in current.items() if key != "name"}
            for flag, waived in _WAIVED_FIELDS.items():
                if comparable_old.pop(flag, False):
                    for field_name in waived:
                        if field_name in comparable_current:
                            comparable_old[field_name] = comparable_current[field_name]
                        else:
                            comparable_old.pop(field_name, None)
            if comparable_old != comparable_current:
                changed[step.id] = "declaration_changed"
        return changed

    def contract_signature_matches(self, path: Path, *, signature: str) -> bool:
        """Return whether a saved runner contract names this graph signature.

        A signature mismatch does not itself make a step scientifically stale.
        It does mean that the whole-module completion shortcut cannot establish
        that all graph inputs were considered.  Callers should traverse the
        graph normally and let the individual step declarations decide whether
        any output needs rebuilding.
        """
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before reading its contract.")
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return False
        return isinstance(existing, dict) and existing.get("signature") == signature

    def changed_steps(self, path: Path, *, signature: str) -> frozenset[str]:
        """Return nodes whose scientific declarations changed from the prior contract.

        A new work item with no outputs can rely on ordinary artifact
        freshness. Existing outputs without a successful runner contract are
        untrusted, because they may have been produced by a failed attempt
        under a different graph. In that case every node with existing output
        is invalidated. When a prior contract exists, nodes are compared
        independently so the runner can invalidate only changed nodes and
        their descendants. The enclosing signature is intentionally not a
        node-level freshness input.
        """
        return frozenset(self.step_contract_changes(path, signature=signature))

    def initialize_step_contract(self, path: Path, *, signature: str) -> dict[str, object]:
        """Persist topology without claiming that any unrecorded step succeeded."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before binding its contract.")
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict):
            self.bind_contract(path, signature=signature)
            nodes = [
                self._settled_node(node)
                for node in _translated_contract_nodes(
                    existing.get("nodes"), self.work_root, self.layout_move
                )
            ]
        else:
            nodes = []
        contract = {
            "version": 4,
            "module": self.module_name,
            "signature": str(signature),
            "topology": self._contract_topology(),
            "nodes": nodes,
        }
        atomic_write_json(path, contract, sort_keys=True)
        return contract

    def _settled_node(self, node: dict[str, object]) -> dict[str, object]:
        """Store a relocated node in current form when only its signatures differ.

        The relocation waiver applies to one comparison. Keeping it would hide
        later command or parameter changes, so a node that matches the current
        declaration apart from its signatures takes the current declaration.
        """
        flags = [flag for flag in _WAIVED_FIELDS if node.get(flag)]
        if not flags:
            return node
        step = self._by_id.get(str(node.get("id")))
        if step is None:
            return node
        current = self._contract_step(step)
        ignored = {"name", *_WAIVED_FIELDS}
        ignored.update(field for flag in flags for field in _WAIVED_FIELDS[flag])
        if {key: value for key, value in node.items() if key not in ignored} == {
            key: value for key, value in current.items() if key not in ignored
        }:
            return current
        return node

    def record_step_contract(self, path: Path, *, signature: str, step: Step) -> None:
        """Atomically record one successfully validated or completed step."""
        contract = self.initialize_step_contract(path, signature=signature)
        nodes = {
            str(node.get("id")): dict(node)
            for node in contract["nodes"]
            if isinstance(node, dict) and node.get("id")
        }
        nodes[step.id] = self._contract_step(step)
        order = {item.id: index for index, item in enumerate(self.ordered_steps())}
        contract["nodes"] = sorted(nodes.values(), key=lambda node: order.get(str(node["id"]), -1))
        atomic_write_json(path, contract, sort_keys=True)

    def invalidate_step_contract(
        self,
        path: Path,
        *,
        signature: str,
        step: Step,
    ) -> None:
        """Revoke success records for a step and all of its descendants."""
        contract = self.initialize_step_contract(path, signature=signature)
        invalidated = {step.id, *self.descendants(step)}
        contract["nodes"] = [
            node
            for node in contract["nodes"]
            if isinstance(node, dict) and str(node.get("id")) not in invalidated
        ]
        atomic_write_json(path, contract, sort_keys=True)

    def reconcile_contract(self, path: Path, *, signature: str) -> dict[str, object]:
        """Validate prior topology, atomically save the contract, and return its payload."""
        contract = self.contract_payload(signature=signature)
        self.bind_contract(path, signature=signature)
        atomic_write_json(path, contract, sort_keys=True)
        return contract

    def validate_execution_contract(self, *, through_step: str | None = None) -> None:
        """Require complete execution decisions through the requested step.

        Raise RuntimeError when execution records violate the frozen graph.
        """
        failures: list[str] = []
        for step in self.ordered_steps():
            result = self._results.get(step.id)
            if result is None:
                failures.append(f"{step.id} received no freshness decision")
                continue
            if result.number is None:
                failures.append(f"{step.id} was never executed or skipped")
                continue
            if result.should_run and result.execution not in {"success", "error"}:
                failures.append(
                    f"step {result.number:03d} ({step.name}) was planned to run but ended "
                    f"with execution state {result.execution!r}"
                )
            if not result.should_run and result.execution not in {"skipping", "fresh"}:
                failures.append(
                    f"step {result.number:03d} ({step.name}) was planned fresh but ended "
                    f"with execution state {result.execution!r}"
                )
            if step.id == through_step:
                break
        if through_step is not None and not any(step.id == through_step for step in self._steps):
            failures.append(f"unknown execution boundary {through_step!r}")
        if failures:
            raise RuntimeError(
                "Runner graph execution contract was violated:\n- " + "\n- ".join(failures)
            )

    def payload(self) -> dict[str, object]:
        """Serialize topology and execution records for the runner report."""
        if not self._frozen:
            raise RuntimeError("Runner graph must be frozen before serialization.")
        nodes: list[dict[str, object]] = []
        for step in self.ordered_steps():
            result = self._results.get(step.id)
            nodes.append(
                {
                    **self._contract_step(step),
                    "decision": (
                        None if result is None else "run" if result.should_run else "skip"
                    ),
                    "execution": None if result is None else result.execution,
                    "reason": None if result is None else result.reason,
                    "step": None if result is None else result.number,
                }
            )
        return {
            "version": 3,
            "module": self.module_name,
            "generated_at": time.time(),
            "nodes": nodes,
            "operations": [
                {
                    "step": operation.step,
                    "name": operation.name,
                    "outputs": [str(path) for path in operation.outputs],
                    "execution": operation.execution,
                    "reason": operation.reason,
                }
                for operation in self.operations
            ],
        }

    def write(self, path: Path) -> None:
        """Write the graph report to the supplied path."""
        atomic_write_json(path, self.payload(), sort_keys=True)

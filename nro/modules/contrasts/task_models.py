"""First-level analysis definitions and execution-only model-set membership."""

import json
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

from nro.definitions.parsing import parse_mapping
from nro.site.configuration import definitions_roots


def model_path(identifier: str, root: Path | None = None) -> Path:
    """Resolve a registered ANALYSIS/VARIANT identifier to its YAML definition."""
    parts = identifier.split("/")
    if len(parts) != 2 or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", p) for p in parts):
        raise ValueError("Contrasts ID must be ANALYSIS/VARIANT using letters, digits and hyphens")
    directories = (
        (Path(root),)
        if root is not None
        else tuple(store / "contrasts" for store in definitions_roots())
    )
    paths = [directory / parts[0] / f"{parts[1]}.yml" for directory in directories]
    for directory, path in zip(directories, paths, strict=True):
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Contrasts definition escapes the contrasts directory: {path}")
        if path.is_file():
            return path
    return paths[0]


def validate_task_model(value: dict) -> dict:
    """Validate model syntax without reading data or permitting nuisance settings."""
    from .compiler import task_node

    if not isinstance(value, dict):
        raise ValueError("Contrasts definition must be a YAML mapping")
    result = deepcopy(value)
    allowed = {
        "description",
        "contrasts_set",
        "model_set",
        "tasks",
        "annotation",
        "conditions",
        "predictors",
        "hrf",
        "hrf_overrides",
        "transformations",
        "contrasts",
        "statsmodels",
    }
    unknown = set(result) - allowed
    if unknown:
        raise ValueError(f"Unsupported contrasts definition fields: {sorted(unknown)}")
    result["model_set"] = list(model_memberships(result))
    result.pop("contrasts_set", None)
    if "tasks" in result:
        result["tasks"] = list(source_tasks(result))
    if "description" in result and not isinstance(result["description"], str):
        raise ValueError("description must be text")
    task_node(result)
    return result


def model_memberships(model: dict) -> tuple[str, ...]:
    """Read validated execution membership without interpreting scientific fields."""
    if not isinstance(model, dict):
        raise ValueError("Contrasts definition must be a YAML mapping")
    # ``model_set`` is the legacy spelling of ``contrasts_set``.
    if "contrasts_set" in model and "model_set" in model:
        raise ValueError("Use contrasts_set or its legacy spelling model_set, not both")
    sets = model.get("contrasts_set", model.get("model_set", []))
    sets = [sets] if isinstance(sets, str) else sets
    if not isinstance(sets, list) or any(
        not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", v) for v in sets
    ):
        raise ValueError("contrasts_set must be a name or list of names")
    return tuple(dict.fromkeys(sets))


def source_tasks(model: dict, identifier: str | None = None) -> tuple[str, ...]:
    """Return the source BIDS tasks selected by a model definition."""
    tasks = model.get("tasks")
    if tasks is None:
        if identifier is None:
            raise ValueError("Contrasts tasks require an identifier when tasks is omitted")
        tasks = [identifier.split("/", 1)[0]]
    tasks = [tasks] if isinstance(tasks, str) else tasks
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(
            not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", value)
            for value in tasks
        )
    ):
        raise ValueError("tasks must be a nonempty task name or list of task names")
    return tuple(dict.fromkeys(tasks))


def load_task_model(identifier: str, root: Path | None = None) -> dict:
    """Load and validate one registered first-level model, including set membership."""
    path = model_path(identifier) if root is None else model_path(identifier, root)
    return validate_task_model(parse_mapping(path.read_text(), source=str(path)))


def scientific_model(model: dict) -> dict:
    """Return a canonical task program, excluding execution metadata.

    Compile authoring shorthand and fill defaults without reading data. Ordered
    predictor and transformation lists remain ordered. A bounded content cache
    avoids recompiling repeated snapshots; callers receive independent copies.
    """
    if not isinstance(model, dict):
        raise ValueError("Contrasts definition must be a YAML mapping")
    scientific = {
        key: value
        for key, value in model.items()
        if key not in {"contrasts_set", "model_set", "description"}
    }
    return deepcopy(_canonical_model(json.dumps(scientific, sort_keys=True)))


@lru_cache(maxsize=256)
def _canonical_model(serialized: str) -> dict:
    from .compiler import canonical_model_document, task_node

    source = validate_task_model(json.loads(serialized))
    node = canonical_model_document({"Nodes": [task_node(source)]})["Nodes"][0]
    transformations = node["Transformations"]
    rules = node["Model"]["Software"]["nro"]
    result = {
        "predictors": rules["event_predictors"],
        "hrf": rules["default_hrf"],
        "hrf_overrides": rules["hrf_overrides"],
        "statsmodels": {"Transformations": transformations, "Contrasts": node["Contrasts"]},
    }
    if "tasks" in source:
        result["tasks"] = list(source_tasks(source))
    if "annotation" in rules:
        result["annotation"] = rules["annotation"]
    return result


def canonical_processing(processing: dict) -> dict:
    """Normalize a recorded processing contract without reading the live model."""
    result = deepcopy(processing)
    if "task_model" in result:
        result["task_model"] = scientific_model(result["task_model"])
    return result


def model_contract(entities: dict) -> dict:
    """Return the current scientific definition for one work item's contract."""
    identifier = f"{entities['task']}/{entities['model']}"
    try:
        path = model_path(identifier)
        return {"task_model": scientific_model(parse_mapping(path.read_text(), source=str(path)))}
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        return {"unavailable_model": f"{identifier}: {error}"}


def _selected_models(
    *, analyses=(), tasks=(), models=(), model_sets=None, root: Path | None = None
) -> dict[str, dict]:
    roots = (
        (Path(root),)
        if root is not None
        else tuple(store / "contrasts" for store in definitions_roots())
    )
    if not any(directory.is_dir() for directory in roots):
        raise ValueError(
            "Model directory does not exist in the definitions chain: " + ", ".join(map(str, roots))
        )
    sets = ("main",) if model_sets is None and not models else tuple(model_sets or ())
    selected = {}
    seen = set()
    for directory in roots:
        for path in sorted(directory.glob("*/*.yml")):
            identifier = f"{path.parent.name}/{path.stem}"
            if identifier in seen:
                continue
            seen.add(identifier)
            model_path(identifier, directory)
            if analyses and path.parent.name not in analyses:
                continue
            if models and path.stem not in models and identifier not in models:
                continue
            model = parse_mapping(path.read_text(), source=str(path))
            memberships = model_memberships(model)
            if sets and not set(sets).intersection(memberships):
                continue
            if tasks and not set(tasks).intersection(source_tasks(model, identifier)):
                continue
            selected[identifier] = model
    return selected


def select_models(
    *, analyses=(), tasks=(), models=(), model_sets=None, root: Path | None = None
) -> dict[str, dict]:
    """Select and validate scientific models for demand planning.

    ``analyses`` matches the namespace component; ``tasks`` matches declared
    source BIDS tasks. ``None`` defaults ``model_sets`` to main unless models
    are explicit. Empty model sets select every membership. Values within a
    selector are alternatives; different selectors intersect. Models accept
    variants or ANALYSIS/VARIANT IDs.
    """
    return {
        identifier: validate_task_model(model)
        for identifier, model in _selected_models(
            analyses=analyses,
            tasks=tasks,
            models=models,
            model_sets=model_sets,
            root=root,
        ).items()
    }


def model_ids_in_sets(sets: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve set filters without validating scientific models during inspection."""
    return tuple(_selected_models(model_sets=sets))


def register_contrasts(
    identifier: str,
    source: Path,
    *,
    store: Path | None = None,
    validate=None,
) -> Path:
    """Validate YAML and publish it as ``contrasts/ANALYSIS/VARIANT.yml``.

    ``store`` defaults to the selected definitions store and ``validate`` to the
    checks of ``nro def apply``. Publication is one store transaction, so the
    store's integrity manifest records the new file. Raises FileExistsError
    when the identifier is already registered, and ValueError when the store
    has direct changes or the candidate store fails validation.
    """
    from nro.definitions.migrations import update_store
    from nro.definitions.repository import store_validator
    from nro.site import configuration as site

    root = Path(store) if store is not None else site.definitions_root()
    destination = model_path(identifier, root / "contrasts")
    relative = destination.relative_to(root)
    model = validate_task_model(parse_mapping(Path(source).read_text(), source=str(source)))
    with site.definition_write(destination):
        if destination.exists():
            raise FileExistsError(f"Contrasts definition already exists: {relative}")
        site.require_definition_write(destination)
        update_store(
            root,
            {relative: yaml.safe_dump(model, sort_keys=False).encode()},
            validate=validate if validate is not None else store_validator(root),
        )
    return destination

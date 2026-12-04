"""Ordered transformations of event amplitudes before temporal sampling."""

import fnmatch
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AbsentNames:
    """Names that a run may lack without the model being misspelled.

    These are levels of factored columns and the outputs of ``Rename``.
    """

    factors: tuple[str, ...] = ()
    renamed: frozenset[str] = frozenset()

    def allows(self, pattern: str) -> bool:
        """Return whether a missing variable or pattern is an absent level."""
        return pattern in self.renamed or any(pattern.startswith(f"{f}.") for f in self.factors)


def canonical_transform(instruction: dict) -> dict:
    """Make equivalent transform syntax explicit without changing operation order."""
    validate_transform(instruction)
    result = deepcopy(instruction)
    if isinstance(result["Input"], str):
        result["Input"] = [result["Input"]]
    name = result["Name"]
    if name == "Factor":
        result.setdefault("Constraint", "none")
    elif name == "Convolve":
        result.setdefault("Model", "glover")
    elif name == "Scale":
        result.setdefault("Demean", True)
        result.setdefault("Rescale", True)
    if name in {"Demean", "Scale"}:
        result.setdefault("Groupby", [])
    if name == "Rename" and isinstance(result["Output"], str):
        result["Output"] = [result["Output"]]
    if name == "Replace":
        result.setdefault("Attribute", "value")
        result["Replace"] = dict(sorted(result["Replace"].items(), key=lambda item: str(item[0])))
    if name == "Sum" and "Weights" in result:
        result["Weights"] = [float(value) for value in result["Weights"]]
    return result


def validate_transform(instruction: dict) -> None:
    """Reject unsupported transformation names, options and argument shapes."""
    options = {
        "Factor": {"Constraint", "RefLevel"},
        "Convolve": {"Model"},
        "Scale": {"Demean", "Rescale", "Output", "Groupby"},
        "Demean": {"Output", "Groupby"},
        "Sum": {"Output", "Weights"},
        "Product": {"Output"},
        "Rename": {"Output"},
        "Replace": {"Replace", "Attribute"},
        "Select": set(),
    }
    if not isinstance(instruction, dict) or instruction.get("Name") not in options:
        raise ValueError(
            "Supported transformations: Factor, Demean, Scale, Sum, Product, Rename, Replace, "
            "Select, Convolve"
        )
    name = instruction["Name"]
    if set(instruction) - ({"Name", "Input"} | options[name]):
        raise ValueError(f"Unsupported {name} transformation options")
    inputs = instruction.get("Input")
    inputs = [inputs] if isinstance(inputs, str) else inputs
    if (
        not isinstance(inputs, list)
        or not inputs
        or any(not isinstance(v, str) or not v for v in inputs)
    ):
        raise ValueError("Transformation Input must name event variables")
    if name == "Convolve" and instruction.get("Model", "glover") not in {"spm", "glover"}:
        raise ValueError("Supported HRFs: spm, glover")
    if name == "Factor":
        constraint = instruction.get("Constraint", "none")
        if constraint not in {"none", "drop_one"}:
            raise ValueError("Factor Constraint must be none or drop_one")
        if (constraint == "drop_one") != ("RefLevel" in instruction):
            raise ValueError("Factor drop_one requires an explicit RefLevel; none forbids it")
        if "RefLevel" in instruction and not isinstance(instruction["RefLevel"], (str, int, float)):
            raise ValueError("Factor RefLevel must be a categorical value")
    if name == "Rename":
        outputs = instruction.get("Output")
        outputs = [outputs] if isinstance(outputs, str) else outputs
        if (
            not isinstance(outputs, list)
            or len(outputs) != len(inputs)
            or any(not isinstance(v, str) or not v for v in outputs)
        ):
            raise ValueError("Rename requires one Output name for each Input")
        if any(c in v for v in inputs for c in "*?[") or len(set(inputs)) != len(inputs):
            raise ValueError("Rename inputs must be distinct exact variable names")
    if name == "Replace":
        if instruction.get("Attribute", "value") != "value":
            raise ValueError("Replace supports only Attribute: value")
        mapping = instruction.get("Replace")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Replace requires a nonempty mapping from old to new values")
        if any(not _replace_value(v) for pair in mapping.items() for v in pair):
            raise ValueError("Replace values must be nonempty strings or finite numbers")
        if any(c in v for v in inputs for c in "*?[") or len(set(inputs)) != len(inputs):
            raise ValueError("Replace inputs must be distinct exact column names")
    if name in {"Sum", "Product"} and not isinstance(instruction.get("Output"), str):
        raise ValueError(f"{name} requires one Output name")
    if (
        name != "Rename"
        and "Output" in instruction
        and (not isinstance(instruction["Output"], str) or not instruction["Output"])
    ):
        raise ValueError("Output must be one nonempty variable name")
    if name in {"Scale", "Demean"}:
        if "Output" in instruction and len(inputs) != 1:
            raise ValueError("Scale with Output requires one input")
        for flag in ("Demean", "Rescale"):
            if flag in instruction and not isinstance(instruction[flag], bool):
                raise ValueError(f"Scale {flag} must be boolean")
        if "Groupby" in instruction and (
            not isinstance(instruction["Groupby"], list)
            or any(not isinstance(v, str) for v in instruction["Groupby"])
        ):
            raise ValueError("Transformation Groupby must list event columns")
    if "Weights" in instruction:
        weights = np.asarray(instruction["Weights"], dtype=float)
        if weights.shape != (len(inputs),) or not np.isfinite(weights).all():
            raise ValueError("Sum Weights must match inputs and be finite")


def event_variables(events: pd.DataFrame, transformations: dict) -> tuple[dict, AbsentNames, dict]:
    """Return sparse amplitudes, the names a run may lack, and explicit HRFs.

    Arithmetic operates on event rows before convolution. Scale uses sample
    standard deviations within the run or the specified event groups.
    Rename replaces each input with its output. Inputs that share an output
    are added together, and inputs absent from the run are skipped. Replace
    recodes column values before Factor, so values recoded to the same label
    become one category.
    """
    columns = events.copy()
    sparse = {
        name: events[name].to_numpy(float)
        for name in events
        if name not in {"onset", "duration"} and pd.api.types.is_numeric_dtype(events[name])
    }
    factors, renamed, convolutions = [], set(), {}
    for instruction in transformations.get("Instructions", []):
        validate_transform(instruction)
        operation = instruction["Name"]
        patterns = instruction["Input"]
        patterns = [patterns] if isinstance(patterns, str) else patterns
        if operation == "Factor":
            if convolutions:
                raise ValueError("Event transformations must precede convolution")
            for column in patterns:
                if column not in columns or column in {"onset", "duration"}:
                    raise ValueError(f"Missing categorical event variable: {column}")
                factors.append(column)
                sparse.pop(column, None)
                for value in sorted(columns[column].dropna().unique(), key=str):
                    if (
                        instruction.get("Constraint") == "drop_one"
                        and value == instruction["RefLevel"]
                    ):
                        continue
                    name = f"{column}.{value}"
                    if name in sparse:
                        raise ValueError(f"Factor output already exists: {name}")
                    sparse[name] = (columns[column] == value).to_numpy(float)
            continue
        if operation == "Replace":
            if convolutions:
                raise ValueError("Event transformations must precede convolution")
            for column in patterns:
                if column in factors:
                    raise ValueError(f"Replace must precede Factor of {column}")
                if column not in columns or column in {"onset", "duration"}:
                    raise ValueError(f"Missing event column for Replace: {column}")
                columns[column] = _replace(columns[column], instruction["Replace"], column)
                if column in sparse:
                    sparse[column] = columns[column].to_numpy(float)
            continue
        absent = AbsentNames(tuple(factors), frozenset(renamed))
        if operation == "Rename":
            if convolutions:
                raise ValueError("Event transformations must precede convolution")
            _rename(sparse, patterns, instruction["Output"], absent)
            outputs = instruction["Output"]
            renamed.update([outputs] if isinstance(outputs, str) else outputs)
            continue
        names = []
        for pattern in patterns:
            matches = [name for name in sparse if fnmatch.fnmatchcase(name, pattern)]
            if not matches and not absent.allows(pattern):
                raise ValueError(
                    f"Transformation input does not match an event variable: {pattern}"
                )
            if (
                not matches
                and not any(c in pattern for c in "*?[")
                and operation not in {"Convolve", "Select"}
            ):
                sparse[pattern] = np.zeros(len(events))
                matches = [pattern]
            names.extend(matches)
        if operation == "Convolve":
            for name in names:
                if name in convolutions:
                    raise ValueError(f"Repeated HRF convolution: {name}")
                convolutions[name] = instruction.get("Model", "glover")
            continue
        if convolutions:
            raise ValueError("Event transformations must precede convolution")
        if operation == "Select":
            sparse = {name: sparse[name] for name in names}
            continue
        if not names:
            continue
        if operation in {"Scale", "Demean"} and "Output" in instruction and len(names) != 1:
            raise ValueError("An explicit Output requires exactly one expanded input")
        if any(not np.isfinite(sparse[name]).all() for name in names):
            raise ValueError("Transformation inputs contain nonfinite amplitudes")
        if operation in {"Scale", "Demean"}:
            groups = instruction.get("Groupby", [])
            if any(group not in events for group in groups):
                raise ValueError("Transformation Groupby must refer to event columns")
            indices = (
                list(events.groupby(groups, dropna=False).indices.values())
                if groups
                else [np.arange(len(events))]
            )
            for name in names:
                values = sparse[name].copy()
                for rows in indices:
                    source = sparse[name][rows]
                    if operation == "Scale" and len(np.unique(source)) < 2:
                        raise ValueError(
                            f"Cannot Scale a constant event group: {name}; use Demean for centering only"
                        )
                    transformed = (
                        source - source.mean() if instruction.get("Demean", True) else source.copy()
                    )
                    if operation == "Scale" and instruction.get("Rescale", True):
                        scale = source.std(ddof=1) if len(source) > 1 else 0
                        transformed = transformed / scale
                    values[rows] = transformed
                output = instruction.get("Output", name)
                if output != name and output in sparse:
                    raise ValueError(f"Transformation output already exists: {output}")
                sparse[output] = values
        else:
            output = instruction["Output"]
            if output in sparse:
                raise ValueError(f"Transformation output already exists: {output}")
            values = np.stack([sparse[name] for name in names])
            if operation == "Product":
                sparse[output] = values.prod(axis=0)
            else:
                weights = np.asarray(instruction.get("Weights", np.ones(len(names))), dtype=float)
                if weights.shape != (len(names),):
                    raise ValueError("Sum Weights must match expanded inputs")
                sparse[output] = weights @ values
    return sparse, AbsentNames(tuple(factors), frozenset(renamed)), convolutions


def _replace_value(value) -> bool:
    """Return whether a Replace key or value is a nonempty string or finite number."""
    if isinstance(value, str):
        return bool(value)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _replace(values: pd.Series, mapping: dict, column: str) -> pd.Series:
    """Recode a column's values, all at once and never in a chain.

    Numeric columns need numeric keys and values. Other columns need string
    keys and values and are matched by exact text. Values that the mapping
    does not name, including missing values, are unchanged.
    """
    numeric = pd.api.types.is_numeric_dtype(values)
    for pair in mapping.items():
        if any(isinstance(v, str) == numeric for v in pair):
            kind = "numbers" if numeric else "strings"
            raise ValueError(f"Replace keys and values for column {column} must be {kind}")
    result = values.astype(float) if numeric else values.astype(object)
    for old, new in mapping.items():
        result[values == old] = new
    return result


def _rename(sparse: dict, inputs: list, outputs, absent: AbsentNames) -> None:
    """Rename variables in place, adding the amplitudes of inputs that share an output."""
    outputs = [outputs] if isinstance(outputs, str) else outputs
    present = [(source, target) for source, target in zip(inputs, outputs) if source in sparse]
    for source in inputs:
        if source not in sparse and not absent.allows(source):
            raise ValueError(f"Transformation input does not match an event variable: {source}")
    sources = {source for source, _ in present}
    for target in {target for _, target in present}:
        if target in sparse and target not in sources:
            raise ValueError(f"Transformation output already exists: {target}")
    values = {source: sparse.pop(source) for source in sources}
    for source, target in present:
        if not np.isfinite(values[source]).all():
            raise ValueError("Transformation inputs contain nonfinite amplitudes")
        sparse[target] = sparse.get(target, 0) + values[source]

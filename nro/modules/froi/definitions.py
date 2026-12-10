"""Parse and validate fROI analysis definitions.

A definition lives at ``froi/ANALYSIS/VARIANT.yml`` in a definitions store. It
names a selection source, an optional parcel set, evaluation sources, and the
choices that turn a selection map into weights. Validation reads no data.
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from nro.definitions.parsing import parse_mapping
from nro.site.configuration import definitions_roots

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_CONTRAST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_NETWORK_LABEL = re.compile(r"[a-z]+[0-9]*")
_GENERIC_NETWORK_ID = re.compile(r"network[0-9]+")

CONTRAST_STATISTICS = ("effect", "t", "z")
NETWORK_STATISTICS = ("membership",)
SIGNS = ("positive", "negative", "absolute")
WEIGHTINGS = ("binary", "continuous")
CROSSVALIDATION = ("auto", "leave-one-run-out", "none")
CORRECTIONS = ("fdr", "holm", "bonferroni", "none")
SELECTION_CORRECTIONS = ("fdr", "bonferroni", "none")
_FIELDS = {
    "description",
    "froi_set",
    "parcels",
    "select",
    "weighting",
    "evaluate",
    "compare",
    "correction",
    "subjects",
}
_SELECT_FIELDS = {"source", "statistic", "sign", "criterion", "crossvalidate"}


@dataclass(frozen=True)
class Source:
    """One upstream map: a `contrasts` contrast or a `networks` network.

    ``model`` and ``contrast`` are set for contrast sources, and ``network``
    for network sources. ``node`` names the `contrasts` node whose summary is
    read; cross-validation rebuilds it from the same run fits.
    """

    module: str
    model: str | None = None
    contrast: str | None = None
    node: str = "subject"
    network: str | None = None

    @property
    def text(self) -> str:
        """Return the canonical source string."""
        if self.module == "networks":
            return f"network:{self.network}"
        suffix = "" if self.node == "subject" else f"@{self.node}"
        return f"contrast:{self.model}:{self.contrast}{suffix}"

    @property
    def label(self) -> str:
        """Return the default name of this source in output tables."""
        return str(self.network if self.module == "networks" else self.contrast)


def parse_source(text: object) -> Source:
    """Parse ``contrast:ANALYSIS/VARIANT:CONTRAST[@NODE]`` or ``network:LABEL``.

    Network sources use a heuristic label such as ``lana``, because numeric
    network IDs differ between participants.

    Raises:
        ValueError: The text matches neither form.
    """
    if not isinstance(text, str):
        raise ValueError("A source must be text")
    kind, _, rest = text.partition(":")
    if kind == "network":
        if _GENERIC_NETWORK_ID.fullmatch(rest) or not _NETWORK_LABEL.fullmatch(rest):
            raise ValueError(
                f"Network source {text!r} must name a heuristic label such as network:lana; "
                "numeric network IDs differ between participants"
            )
        return Source("networks", network=rest)
    if kind == "contrast":
        model, _, contrast = rest.partition(":")
        contrast, _, node = contrast.partition("@")
        parts = model.split("/")
        if len(parts) != 2 or not all(_NAME.fullmatch(part) for part in parts):
            raise ValueError(f"Contrast source {text!r} must name an ANALYSIS/VARIANT model")
        if not _CONTRAST_NAME.fullmatch(contrast):
            raise ValueError(f"Contrast source {text!r} must name a contrast")
        if node and not _CONTRAST_NAME.fullmatch(node):
            raise ValueError(f"Contrast source {text!r} has an invalid node name")
        return Source("contrasts", model=model, contrast=contrast, node=node or "subject")
    raise ValueError(f"Source {text!r} must start with contrast: or network:")


def _choice(value: object, allowed: tuple[str, ...], field: str) -> str:
    if value not in allowed:
        raise ValueError(f"{field} must be one of {', '.join(allowed)}")
    return str(value)


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    return float(value)


NETWORK_CRITERION = {"threshold": {"value": 0.5, "minimum_percent": 1}}
"""Default selection from a network map: r above 0.5, relaxed to keep at least 1% of the region."""


def _criterion(value: object, source: Source) -> dict:
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(
            "select.criterion must have exactly one of top_percent, top_count, threshold, p"
        )
    ((kind, setting),) = value.items()
    if kind == "top_percent":
        percent = _number(setting, "select.criterion.top_percent")
        if not 0 < percent <= 100:
            raise ValueError("select.criterion.top_percent must be in (0, 100]")
        return {"top_percent": percent}
    if kind == "top_count":
        if isinstance(setting, bool) or not isinstance(setting, int) or setting < 1:
            raise ValueError("select.criterion.top_count must be a positive integer")
        return {"top_count": setting}
    if kind == "threshold":
        setting = {"value": setting} if not isinstance(setting, dict) else dict(setting)
        unknown = set(setting) - {"value", "minimum_percent", "minimum_count"}
        if unknown:
            raise ValueError(f"Unsupported select.criterion.threshold fields: {sorted(unknown)}")
        result = {"value": _number(setting.get("value"), "select.criterion.threshold.value")}
        if setting.get("minimum_percent") is not None:
            minimum = _number(
                setting["minimum_percent"], "select.criterion.threshold.minimum_percent"
            )
            if not 0 < minimum <= 100:
                raise ValueError("select.criterion.threshold.minimum_percent must be in (0, 100]")
            result["minimum_percent"] = minimum
        count = setting.get("minimum_count")
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(
                    "select.criterion.threshold.minimum_count must be a positive integer"
                )
            result["minimum_count"] = count
        return {"threshold": result}
    if kind == "p":
        if source.module != "contrasts":
            raise ValueError("select.criterion.p requires a contrast source")
        setting = {"value": setting} if not isinstance(setting, dict) else dict(setting)
        unknown = set(setting) - {"value", "correction"}
        if unknown:
            raise ValueError(f"Unsupported select.criterion.p fields: {sorted(unknown)}")
        alpha = _number(setting.get("value"), "select.criterion.p.value")
        if not 0 < alpha < 1:
            raise ValueError("select.criterion.p.value must be in (0, 1)")
        correction = _choice(
            setting.get("correction", "none"),
            SELECTION_CORRECTIONS,
            "select.criterion.p.correction",
        )
        return {"p": {"value": alpha, "correction": correction}}
    raise ValueError(f"Unsupported selection criterion: {kind}")


def _evaluations(value: object) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise ValueError("evaluate must be a nonempty list")
    result = []
    for entry in value:
        if isinstance(entry, str):
            entry = {"source": entry}
        if not isinstance(entry, dict) or set(entry) - {"source", "label", "statistic"}:
            raise ValueError(
                "Each evaluate entry is a source or a mapping of source, label, statistic"
            )
        source = parse_source(entry.get("source"))
        label = entry.get("label", source.label)
        if not isinstance(label, str) or not _CONTRAST_NAME.fullmatch(label):
            raise ValueError(f"Invalid evaluation label: {label!r}")
        allowed = CONTRAST_STATISTICS if source.module == "contrasts" else NETWORK_STATISTICS
        statistic = _choice(
            entry.get("statistic", allowed[0]), allowed, f"evaluate {label} statistic"
        )
        result.append({"source": source.text, "label": label, "statistic": statistic})
    labels = [entry["label"] for entry in result]
    if len(set(labels)) != len(labels):
        raise ValueError("Evaluation labels must be unique; set label to disambiguate")
    return result


def _comparisons(value: object, labels: list[str]) -> list[dict]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("compare must be a list such as ['S - N']")
    result = []
    for entry in value:
        match = isinstance(entry, str) and re.fullmatch(r"\s*(\S+)\s+-\s+(\S+)\s*", entry)
        if not match:
            raise ValueError(f"Comparison {entry!r} must have the form 'A - B'")
        first, second = match.groups()
        missing = [name for name in (first, second) if name not in labels]
        if missing or first == second:
            raise ValueError(f"Comparison {entry!r} must name two different evaluation labels")
        result.append({"name": f"{first}-{second}", "first": first, "second": second})
    return result


def _subjects(value: object) -> dict:
    if value is None:
        return {"include": "all"}
    if not isinstance(value, dict) or set(value) - {"include", "exclude", "match"}:
        raise ValueError("subjects accepts include, exclude, and match")
    result: dict = {}
    include = value.get("include", "all")
    if include != "all":
        if not isinstance(include, list) or not all(isinstance(v, str) for v in include):
            raise ValueError("subjects.include must be all or a list of participants")
        include = sorted({v.removeprefix("sub-") for v in include})
    result["include"] = include
    exclude = value.get("exclude", [])
    if not isinstance(exclude, list) or not all(isinstance(v, str) for v in exclude):
        raise ValueError("subjects.exclude must be a list of participants")
    if exclude:
        result["exclude"] = sorted({v.removeprefix("sub-") for v in exclude})
    match = value.get("match")
    if match is not None:
        if not isinstance(match, dict) or not all(
            isinstance(k, str) and isinstance(v, (str, int, float, list)) for k, v in match.items()
        ):
            raise ValueError("subjects.match maps participants.tsv columns to accepted values")
        result["match"] = {
            key: sorted(str(v) for v in (values if isinstance(values, list) else [values]))
            for key, values in sorted(match.items())
        }
    return result


def froi_memberships(definition: dict) -> tuple[str, ...]:
    """Return the fROI sets a definition belongs to, without other validation."""
    sets = definition.get("froi_set", [])
    sets = [sets] if isinstance(sets, str) else sets
    if not isinstance(sets, list) or not all(
        isinstance(v, str) and _SET_NAME.fullmatch(v) for v in sets
    ):
        raise ValueError("froi_set must be a name or list of names")
    return tuple(dict.fromkeys(sets))


def validate_definition(value: object) -> dict:
    """Return a canonical copy of an fROI definition with defaults filled in.

    Raises:
        ValueError: A field is missing, unknown, or out of range.
    """
    if not isinstance(value, dict):
        raise ValueError("An fROI definition must be a YAML mapping")
    unknown = set(value) - _FIELDS
    if unknown:
        raise ValueError(f"Unsupported fROI definition fields: {sorted(unknown)}")
    select = value.get("select")
    if not isinstance(select, dict):
        raise ValueError("select is required")
    unknown = set(select) - _SELECT_FIELDS
    if unknown:
        raise ValueError(f"Unsupported select fields: {sorted(unknown)}")
    source = parse_source(select.get("source"))
    allowed = CONTRAST_STATISTICS if source.module == "contrasts" else NETWORK_STATISTICS
    default = "t" if source.module == "contrasts" else "membership"
    statistic = _choice(select.get("statistic", default), allowed, "select.statistic")
    criterion = select.get("criterion")
    if criterion is None and source.module == "networks":
        criterion = deepcopy(NETWORK_CRITERION)
    criterion = _criterion(criterion, source)
    if "p" in criterion and statistic == "effect":
        raise ValueError("select.criterion.p requires statistic t or z")
    parcels = value.get("parcels")
    if parcels is not None:
        from nro.engine.parcels import parcel_set_names

        if parcels not in parcel_set_names():
            raise ValueError(f"parcels must name a parcel set: {', '.join(parcel_set_names())}")
    evaluations = _evaluations(value.get("evaluate"))
    if source.module == "networks" and any(e["source"] == source.text for e in evaluations):
        raise ValueError(
            f"{source.text} cannot be both the selection and an evaluation map: network maps "
            "have no run-level estimates, so the selection cannot be held out"
        )
    result = {
        "froi_set": list(froi_memberships(value)),
        "parcels": parcels,
        "select": {
            "source": source.text,
            "statistic": statistic,
            "sign": _choice(select.get("sign", "positive"), SIGNS, "select.sign"),
            "criterion": criterion,
            "crossvalidate": _choice(
                select.get("crossvalidate", "auto"), CROSSVALIDATION, "select.crossvalidate"
            ),
        },
        "weighting": _choice(value.get("weighting", "binary"), WEIGHTINGS, "weighting"),
        "evaluate": evaluations,
        "compare": _comparisons(value.get("compare"), [e["label"] for e in evaluations]),
        "correction": _choice(value.get("correction", "fdr"), CORRECTIONS, "correction"),
        "subjects": _subjects(value.get("subjects")),
    }
    if "description" in value:
        if not isinstance(value["description"], str):
            raise ValueError("description must be text")
        result["description"] = value["description"]
    return result


def scientific_definition(definition: dict) -> dict:
    """Return the fields that change results, excluding set membership and description."""
    validated = validate_definition(definition)
    return {k: deepcopy(v) for k, v in validated.items() if k not in {"froi_set", "description"}}


def sources(definition: dict) -> tuple[Source, ...]:
    """Return the distinct upstream sources of a validated definition, selection first."""
    texts = [definition["select"]["source"], *(e["source"] for e in definition["evaluate"])]
    return tuple(parse_source(text) for text in dict.fromkeys(texts))


def definition_path(identifier: str, root: Path | None = None) -> Path:
    """Resolve an ANALYSIS/VARIANT identifier to its YAML file in the definitions chain."""
    parts = identifier.split("/")
    if len(parts) != 2 or not all(_NAME.fullmatch(part) for part in parts):
        raise ValueError("fROI ID must be ANALYSIS/VARIANT using letters, digits and hyphens")
    directories = (
        (Path(root),) if root is not None else tuple(s / "froi" for s in definitions_roots())
    )
    for directory in directories:
        path = directory / parts[0] / f"{parts[1]}.yml"
        if path.is_file():
            return path
    return directories[0] / parts[0] / f"{parts[1]}.yml"


def load_definition(identifier: str, root: Path | None = None) -> dict:
    """Load and validate one registered fROI definition."""
    path = definition_path(identifier, root)
    return validate_definition(parse_mapping(path.read_text(), source=str(path)))


def select_definitions(
    *, analyses=(), variants=(), froi_sets=None, root: Path | None = None
) -> dict[str, dict]:
    """Select validated definitions by analysis, variant, and set.

    ``froi_sets=None`` selects set ``main`` unless variants are named. Values
    within one selector are alternatives, and different selectors intersect.
    Earlier stores in the definitions chain shadow later ones.

    Raises:
        ValueError: Two definitions in the chain share an output label, such
            as ``a-b/c`` and ``a/b-c``, which would share output directories.
    """
    from .contract import froi_label

    directories = (
        (Path(root),) if root is not None else tuple(s / "froi" for s in definitions_roots())
    )
    sets = ("main",) if froi_sets is None and not variants else tuple(froi_sets or ())
    selected: dict[str, dict] = {}
    seen: set[str] = set()
    labels: dict[str, str] = {}
    for directory in directories:
        for path in sorted(directory.glob("*/*.yml")):
            identifier = f"{path.parent.name}/{path.stem}"
            if identifier in seen or not _NAME.fullmatch(path.parent.name):
                continue
            seen.add(identifier)
            label = froi_label(identifier)
            if label in labels:
                raise ValueError(
                    f"fROI definitions {labels[label]} and {identifier} share the output "
                    f"label froi-{label}; rename one of them"
                )
            labels[label] = identifier
            if analyses and path.parent.name not in analyses:
                continue
            if variants and path.stem not in variants and identifier not in variants:
                continue
            definition = validate_definition(parse_mapping(path.read_text(), source=str(path)))
            if sets and not set(sets).intersection(definition["froi_set"]):
                continue
            selected[identifier] = definition
    return selected

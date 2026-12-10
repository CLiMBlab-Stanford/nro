"""Compute participant fROI values and group summaries from upstream publications."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nro.engine.io import read_public_json
from nro.engine.linear_estimates import recipe_runs

from .definitions import parse_source
from .folds import Fold, FoldError, evaluate_subset, find_record, plan_folds
from .layout import Layout, load_aligned
from .selection import (
    location_weights,
    select_locations,
    selection_score,
    statistic_values,
    weighted_mean,
)

VALUE_COLUMNS = (
    "participant",
    "parcel",
    "evaluation",
    "fold",
    "value",
    "locations",
    "selected",
    "cutoff",
)
PUBLISHED_STATISTICS = ("effect", "variance", "t", "dof")
"""The statistics of a `contrasts` node, one statmap each."""
AVERAGE_FOLD = "average"
"""The ``fold`` value of the row that averages a participant's folds."""


class Omission(Exception):
    """This participant cannot contribute a value; the reason is recorded."""


@dataclass
class ContrastSource:
    """One contrast's summary recipe and the run fits it reads."""

    recipe: dict
    fits: dict
    geometry: dict
    statmaps: dict[str, Path] = field(default_factory=dict)
    """Published node statmap of each statistic (effect, variance, t, dof)."""

    @property
    def runs(self) -> frozenset[str]:
        """Return the run keys behind the summary."""
        return recipe_runs(self.recipe)


@dataclass
class Inputs:
    """Resolved upstream artifacts for one participant work item."""

    contrasts: dict[str, Path] = field(default_factory=dict)
    """Completion manifest of each `contrasts` model ID."""
    networks: Path | None = None
    """Network membership CIFTI."""
    gray_matter: Path | Callable[[Layout], Path] | None = None
    """Gray-matter mask for volume spaces on any grid, or a function of the target layout."""
    cortex: np.ndarray | None = None
    """Template cortex mask for fsaverage surfaces, left then right."""
    resolve: Callable[[Path], Path] = Path
    """Map a path recorded in an upstream manifest to a readable path."""
    parcels: Callable[[str, Layout], dict[str, np.ndarray]] | None = None
    """Project a named parcel set onto a layout, as one boolean mask per parcel."""


def network_map_label(label: str) -> str:
    """Return the network sidecar label for a source label.

    A label without a rank selects the best-matching candidate, so ``lana``
    means ``lana001``.
    """
    return label if re.search(r"[0-9]$", label) else f"{label}001"


def node_manifest(completion: Path, node: str, resolve: Callable[[Path], Path] = Path) -> dict:
    """Return the `contrasts` node manifest for level ``node`` of one work item."""
    document = read_public_json(completion)
    candidates = [
        Path(path)
        for path in document.get("public_outputs", [])
        if path.endswith("_manifest.json")
        and Path(path).parent.name == f"node-{node}"
        and Path(path).name != Path(completion).name
    ]
    if len(candidates) != 1:
        raise Omission(f"{completion.name} has no single node-{node} manifest")
    return read_public_json(resolve(candidates[0]))


def contrast_source(
    completion: Path, contrast: str, node: str, resolve: Callable[[Path], Path] = Path
) -> ContrastSource:
    """Read one contrast's recipe, or raise Omission when `contrasts` omitted it."""
    manifest = node_manifest(completion, node, resolve)
    record = find_record(manifest, contrast)
    if record is None:
        reasons = [o["reason"] for o in manifest.get("omissions", []) if o["contrast"] == contrast]
        raise Omission(
            f"contrast {contrast} is not estimable at node-{node}"
            + (f" ({', '.join(sorted(set(reasons)))})" if reasons else "")
        )
    if not manifest.get("geometry"):
        raise Omission(f"node-{node} manifest for {contrast} has no geometry")
    fits = {
        key: {
            **fit,
            "arrays": {name: str(resolve(Path(path))) for name, path in fit["arrays"].items()},
        }
        for key, fit in manifest["source_fits"].items()
    }
    statmaps = {}
    for text in manifest.get("public_outputs", []):
        match = re.search(r"_stat-([a-z]+)_statmap\.dscalar\.nii$", str(text))
        if match:
            statmaps[match.group(1)] = resolve(Path(text))
    return ContrastSource(record["recipe"], fits, manifest["geometry"], statmaps)


def published_maps(contrast: ContrastSource, name: str) -> dict[str, np.ndarray] | None:
    """Read one contrast's published node maps, or return None when any is missing."""
    import nibabel as nib

    from nro.engine.cifti import indexed_cifti_indices

    if not set(PUBLISHED_STATISTICS) <= set(contrast.statmaps):
        return None
    layout = Layout.from_geometry(contrast.geometry)
    maps = {}
    for statistic in PUBLISHED_STATISTICS:
        path = contrast.statmaps[statistic]
        indices = indexed_cifti_indices(path, "Contrast", name)
        if len(indices) != 1:
            return None
        values = np.asarray(nib.load(str(path)).dataobj[indices[0]], dtype=np.float64)
        maps[statistic] = load_aligned(path, values, layout)
    return maps


def network_values(path: Path, label: str, layout: Layout | None) -> tuple[np.ndarray, Layout]:
    """Return one network's membership map in ``layout`` (or its own layout)."""
    import nibabel as nib

    from nro.engine.cifti import indexed_cifti_indices

    name = network_map_label(label)
    indices = indexed_cifti_indices(path, "Labels", name)
    if len(indices) != 1:
        raise Omission(f"no single network carries label {name}")
    image = nib.load(str(path))
    values = np.asarray(image.dataobj[indices[0]], dtype=np.float64)
    if layout is None:
        layout = Layout.from_axis(image.header.get_axis(1))
    return load_aligned(path, values, layout), layout


def default_region(layout: Layout, gray_matter, cortex: np.ndarray | None = None) -> np.ndarray:
    """Return the default search region over ``layout``.

    Volumes use the gray-matter mask resampled to the target grid with linear
    interpolation and a 0.5 threshold. fsaverage surfaces use the template
    cortex mask. Native surfaces use every vertex; the medial wall drops out
    because its contrast maps have no valid data.
    """
    if layout.domain == "surface":
        if cortex is None:
            return np.ones(layout.size, dtype=bool)
        if cortex.size != layout.size:
            raise ValueError("The template cortex mask does not match the surface mesh")
        return np.asarray(cortex, dtype=bool)
    if gray_matter is None:
        raise ValueError("A volume fROI needs a gray-matter mask")
    if callable(gray_matter) and not isinstance(gray_matter, Path):
        gray_matter = gray_matter(layout)
    import nibabel as nib
    from nibabel.processing import resample_from_to

    mask = nib.load(str(gray_matter))
    resampled = resample_from_to(mask, (layout.shape, np.asarray(layout.affine)), order=1)
    return np.asarray(resampled.dataobj, dtype=np.float64).reshape(-1) > 0.5


def _maps(source_text: str, runs: frozenset[str] | None, state: dict) -> dict[str, np.ndarray]:
    """Return a source's maps over ``runs`` (all runs when None); cached per run set."""
    key = (source_text, runs)
    if key not in state["cache"]:
        source = parse_source(source_text)
        if source.module == "networks":
            state["cache"][key] = {"membership": state["networks"][source.network]}
        else:
            contrast = state["contrasts"][source_text]
            selected = contrast.runs if runs is None else runs
            # The published summary already covers every run; rebuild only for subsets.
            maps = published_maps(contrast, source.contrast) if selected == contrast.runs else None
            if maps is None:
                maps = evaluate_subset(
                    contrast.recipe, contrast.fits, selected, block_size=state["block_size"]
                )
            if maps is None:
                raise Omission(
                    f"{source.contrast} cannot be estimated from runs {sorted(selected)}"
                )
            state["cache"][key] = maps
    return state["cache"][key]


def participant_values(
    definition: dict, participant: str, inputs: Inputs, *, block_size: int
) -> tuple[list[dict], dict[str, np.ndarray], Layout]:
    """Return value rows, selection weight maps, and the layout for one participant.

    Raises:
        Omission: An upstream map is missing or cross-validation is impossible.
    """
    texts = [definition["select"]["source"], *(e["source"] for e in definition["evaluate"])]
    contrasts: dict[str, ContrastSource] = {}
    layout: Layout | None = None
    for text in dict.fromkeys(texts):
        source = parse_source(text)
        if source.module == "contrasts":
            contrasts[text] = contrast_source(
                inputs.contrasts[source.model], source.contrast, source.node, inputs.resolve
            )
            candidate = Layout.from_geometry(contrasts[text].geometry)
            if layout is not None and not layout.same_space(candidate):
                raise ValueError("Contrast maps of one fROI definition are in different spaces")
            layout = candidate
    networks: dict[str, np.ndarray] = {}
    for text in dict.fromkeys(texts):
        source = parse_source(text)
        if source.module == "networks":
            if inputs.networks is None:
                raise ValueError("A network source needs the networks membership CIFTI")
            networks[source.network], layout = network_values(
                inputs.networks, source.network, layout
            )
    assert layout is not None
    region = default_region(layout, inputs.gray_matter, inputs.cortex)
    if definition["parcels"] is None:
        regions = {"region": region}
    else:
        if inputs.parcels is None:
            raise ValueError("A parcel set needs a parcel projector")
        regions = {
            name: np.asarray(mask, dtype=bool) & region
            for name, mask in inputs.parcels(definition["parcels"], layout).items()
        }

    select = definition["select"]
    selection_text = select["source"]
    selection_runs = contrasts[selection_text].runs if selection_text in contrasts else frozenset()
    evaluation_runs = [
        contrasts[e["source"]].runs for e in definition["evaluate"] if e["source"] in contrasts
    ]
    try:
        folds = plan_folds(selection_runs, evaluation_runs, select["crossvalidate"])
    except FoldError as error:
        raise Omission(str(error)) from error
    state = {"cache": {}, "contrasts": contrasts, "networks": networks, "block_size": block_size}
    rows: list[dict] = []
    weights_by_name: dict[str, np.ndarray] = {}
    for fold in folds:
        fold_label = fold.held_out or "all"
        selection = _maps(
            selection_text,
            fold.selection_runs if selection_text in contrasts else None,
            state,
        )
        score = selection_score(selection, select["statistic"], select["sign"])
        for parcel, region in regions.items():
            selected = select_locations(
                score, region, select["criterion"], maps=selection, sign=select["sign"]
            )
            weights = location_weights(selected, score, definition["weighting"])
            weights_by_name[f"{parcel}_fold-{fold_label}"] = weights
            for evaluation in definition["evaluate"]:
                text = evaluation["source"]
                runs = _fold_runs(fold, contrasts[text].runs) if text in contrasts else None
                if runs is not None and not runs:
                    continue
                values = statistic_values(_maps(text, runs, state), evaluation["statistic"])
                mean, count = weighted_mean(values, weights)
                rows.append(
                    {
                        "participant": participant,
                        "parcel": parcel,
                        "evaluation": evaluation["label"],
                        "fold": fold_label,
                        "value": mean,
                        "locations": count,
                        "selected": int(selected.sum()),
                        "cutoff": float(score[selected].min()) if selected.any() else math.nan,
                    }
                )
    return _with_averages(rows, participant), weights_by_name, layout


def _fold_runs(fold: Fold, runs: frozenset[str]) -> frozenset[str]:
    return fold.evaluation_runs(runs)


def _with_averages(rows: list[dict], participant: str) -> list[dict]:
    """Append one row per parcel and evaluation that averages finite fold values."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["parcel"], row["evaluation"]), []).append(row)
    averages = []
    for (parcel, evaluation), members in groups.items():
        finite = [row["value"] for row in members if math.isfinite(row["value"])]
        averages.append(
            {
                "participant": participant,
                "parcel": parcel,
                "evaluation": evaluation,
                "fold": AVERAGE_FOLD,
                "value": float(np.mean(finite)) if finite else math.nan,
                "locations": int(np.mean([row["locations"] for row in members])),
                "selected": int(np.mean([row["selected"] for row in members])),
                "cutoff": _finite_mean([row["cutoff"] for row in members]),
            }
        )
    return rows + averages


def _finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else math.nan


def write_table(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    """Write rows as a tab-separated table with ``n/a`` for missing or NaN values."""
    from nro.engine.io import atomic_output_path

    def text(value) -> str:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return "n/a"
        return f"{value:.10g}" if isinstance(value, float) else str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_path(path) as staged:
        with staged.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(columns)
            for row in rows:
                writer.writerow([text(row.get(column)) for column in columns])


def read_table(path: Path) -> list[dict]:
    """Read a table written by `write_table`, turning ``n/a`` into NaN for numbers."""
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        for key in ("value", "cutoff", "mean", "sd", "sem", "t", "dof", "p", "p_corrected"):
            if key in row:
                row[key] = math.nan if row[key] == "n/a" else float(row[key])
    return rows

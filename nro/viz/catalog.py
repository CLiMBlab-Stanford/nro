"""Index existing derivatives that the browser viewer can display.

The catalog reads one branch's cached registry snapshot and the publication
manifests it names. It exposes files through opaque identifiers so the server
never resolves a client-supplied path.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from nro.engine.bids import parse_bids_entities
from nro.engine.scenes import cortical_vertex_counts, surface_vertex_counts
from nro.engine.workbench import SURFACE_TYPES, surface_inventory

HEMISPHERES = ("L", "R")
GIFTI_METRICS = (".shape.gii", ".func.gii")
GIFTI_LABELS = (".label.gii",)


def _identifier(*parts: object) -> str:
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class SurfaceFamily:
    """One bilateral set of white, pial, midthickness, and inflated surfaces."""

    id: str
    label: str
    module: str
    space: str
    paths: dict[tuple[str, str], Path]
    vertex_counts: dict[str, int]

    def public(self) -> dict[str, object]:
        """Describe the family for the browser without exposing file paths."""
        return {
            "id": self.id,
            "label": self.label,
            "module": self.module,
            "space": self.space,
            "kinds": [kind for kind in SURFACE_TYPES if ("L", kind) in self.paths],
            "vertex_counts": self.vertex_counts,
        }


@dataclass(frozen=True)
class Layer:
    """One displayable cortical file.

    ``kind`` is ``metric`` for continuous maps, ``label`` for parcellations, and
    ``connectivity`` for dense time series that support seed correlation.
    ``lineage`` is the module output directory label, such as ``main-1a2b3c``;
    layers from different lineages can share a label. GIFTI
    layers address each hemisphere through its own file; CIFTI layers use one
    file for both hemispheres.
    """

    id: str
    kind: str
    label: str
    module: str
    space: str | None
    paths: dict[str, Path]
    maps: tuple[str, ...]
    vertex_counts: dict[str, int]
    size_bytes: int = 0
    contrast: dict[str, str] | None = None
    lineage: str | None = None
    intersubject: bool = False
    """True for an ``isc`` spatial factor whose manifest names per-run temporal factors."""

    def public(self) -> dict[str, object]:
        """Describe the layer for the browser without exposing file paths."""
        return {
            "contrast": self.contrast,
            "id": self.id,
            "intersubject": self.intersubject,
            "kind": self.kind,
            "label": self.label,
            "lineage": self.lineage,
            "module": self.module,
            "space": self.space,
            "maps": list(self.maps),
            "vertex_counts": self.vertex_counts,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class ParticipantView:
    """Everything the viewer can show for one project participant."""

    project: str
    participant: str
    surfaces: tuple[SurfaceFamily, ...]
    layers: tuple[Layer, ...]

    def public(self) -> dict[str, object]:
        """Describe the participant's surfaces and layers for the browser."""
        return {
            "project": self.project,
            "participant": self.participant,
            "surfaces": [surface.public() for surface in self.surfaces],
            "layers": [layer.public() for layer in self.layers],
        }


def _display_label(path: Path, participant: str) -> str:
    name = path.name
    for suffix in (".dtseries.nii", ".dscalar.nii", ".dlabel.nii", *GIFTI_METRICS, *GIFTI_LABELS):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    tokens = [
        token
        for token in name.split("_")
        if token != f"sub-{participant}"
        and not token.startswith(("hemi-", "space-"))
        and token != "statmap"
    ]
    return " ".join(tokens) or path.name


# Contrast statmaps list subject-level results first and t maps before the
# effect, variance, and degrees-of-freedom maps of the same node. tSNR maps
# also list each target's subject map before its run maps.
_NODE_ORDER = {"subject": 0, "session": 1, "run": 2}
_STAT_ORDER = {"t": 0, "z": 1, "p": 2, "effect": 3, "variance": 4, "dof": 5}
_NODE_MODULES = frozenset({"contrasts", "tsnr"})


def _layer_order(layer: Layer) -> tuple:
    if layer.module not in _NODE_MODULES:
        return (layer.module, 0, 0, layer.label, layer.lineage or "")
    entities = dict(token.split("-", 1) for token in layer.label.split() if "-" in token)
    stat = entities.pop("stat", "")
    node = entities.pop("node", "")
    rest = " ".join(f"{key}-{value}" for key, value in entities.items())
    group = (
        entities.get("smoothing", "")
        if layer.module == "tsnr"
        else rest.split(" ses-")[0].split(" run-")[0]
    )
    return (
        layer.module,
        group,
        _NODE_ORDER.get(node, 3),
        rest,
        _STAT_ORDER.get(stat, 9),
        layer.label,
        layer.lineage or "",
    )


def contrast_facets(path: Path, label: str) -> dict[str, str] | None:
    """Split a contrast statmap into the parts the viewer selects separately.

    ``analysis`` holds the label entities before the node entity, ``grain`` is
    the node name when it is ``subject``, ``session``, or ``run`` and otherwise
    the level from the enclosing ``node-<level>`` directory, ``instance``
    holds the session and run entities that follow the node entity, and
    ``stat`` is the statistic. Labels without node or stat entities return
    ``None``.
    """
    tokens = label.split()
    node = next((index for index, token in enumerate(tokens) if token.startswith("node-")), None)
    stat = next((token for token in tokens if token.startswith("stat-")), None)
    if node is None or stat is None:
        return None
    grain = tokens[node].removeprefix("node-")
    directory = path.parent.name
    if grain not in _NODE_ORDER and directory.startswith("node-"):
        grain = directory.removeprefix("node-")
    instance = [token for token in tokens[node + 1 :] if not token.startswith("stat-")]
    return {
        "analysis": " ".join(tokens[:node]),
        "grain": grain,
        "instance": " ".join(instance),
        "stat": stat.removeprefix("stat-"),
    }


def _cifti_maps(path: Path) -> tuple[str, ...]:
    import nibabel as nib

    axis = nib.load(str(path)).header.get_axis(0)
    names = getattr(axis, "name", None)
    if names is None:
        return ("",)
    return tuple(str(name) or f"map {index + 1}" for index, name in enumerate(names))


_CIFTI_EXTENSION_CODE = 32
_CORTEX = {"CIFTI_STRUCTURE_CORTEX_LEFT": "L", "CIFTI_STRUCTURE_CORTEX_RIGHT": "R"}


def _cifti_extension(handle) -> tuple[int, int] | None:
    """Return the file offset and length of the CIFTI-2 XML extension, if any."""
    import struct

    header = handle.read(544)
    if len(header) < 544:
        return None
    for order in ("<", ">"):
        if struct.unpack(f"{order}i", header[:4])[0] == 540:
            break
    else:
        return None
    offset = struct.unpack(f"{order}q", header[168:176])[0]
    if header[540] == 0 or offset <= 544:
        return None
    position = 544
    while position + 8 <= offset:
        handle.seek(position)
        size, code = struct.unpack(f"{order}ii", handle.read(8))
        if size < 8:
            return None
        if code == _CIFTI_EXTENSION_CODE:
            return position + 8, size - 8
        position += size
    return None


def _cifti_xml(path: Path) -> bytes | None:
    """Return the CIFTI-2 XML extension of a NIfTI-2 file without reading its data."""
    with open(path, "rb") as handle:
        extension = _cifti_extension(handle)
        if extension is None:
            return None
        handle.seek(extension[0])
        return handle.read(extension[1]).rstrip(b"\0")


_HEAD_BYTES = 65536
_BRAIN_MODEL = re.compile(rb"<BrainModel\b[^>]*>")
_MATRIX_OPEN = re.compile(rb"<MatrixIndicesMap\b[^>]*(?<!/)>")
_MATRIX_MAP = re.compile(rb"<MatrixIndicesMap\b[^>]*(?<!/)>.*?</MatrixIndicesMap>", re.DOTALL)


def _attribute(tag: bytes, name: str) -> str | None:
    match = re.search(rb"\b" + name.encode() + rb'="([^"]*)"', tag)
    return match.group(1).decode() if match else None


def _index_text_bounds(count: int, vertices: int) -> tuple[int, int]:
    """Return the shortest and longest text of ``count`` distinct indices below ``vertices``.

    Indices are written in decimal and separated by single spaces.
    """

    def digits(start: int, stop: int) -> int:
        total, width, low = 0, 1, 0
        while low < stop:
            high = 10**width
            total += width * max(0, min(stop, high) - max(start, low))
            low, width = high, width + 1
        return total

    separators = max(count - 1, 0)
    return digits(0, count) + separators, digits(vertices - count, vertices) + separators


def _fast_cifti_summary(path: Path) -> tuple[dict[str, int], tuple[str, ...]] | None:
    """Read map names and cortical vertex counts without reading vertex lists.

    Map names and the left cortex model sit at the start of the XML. The right
    cortex model follows the left model's vertex list, whose text length is
    bounded by its index count and mesh size, so only a small window around it
    is read. The right model is accepted only when its ``IndexOffset`` follows
    the left model's indices. Returns None whenever the layout is unexpected.
    """
    import xml.etree.ElementTree as ElementTree

    with open(path, "rb") as handle:
        extension = _cifti_extension(handle)
        if extension is None:
            return None
        start, length = extension
        handle.seek(start)
        head = handle.read(min(length, _HEAD_BYTES))
        maps: tuple[str, ...] = ("",)
        dimensions = _MATRIX_OPEN.findall(head)
        for block in _MATRIX_MAP.finditer(head):
            opening = block.group(0)[: block.group(0).index(b">") + 1]
            kind = _attribute(opening, "IndicesMapToDataType")
            applies = (_attribute(opening, "AppliesToMatrixDimension") or "").split(",")[0]
            if (
                kind in {"CIFTI_INDEX_TYPE_SCALARS", "CIFTI_INDEX_TYPE_LABELS"}
                and applies.strip() == "0"
            ):
                names = [
                    str(item.findtext("MapName") or "")
                    for item in ElementTree.fromstring(block.group(0)).iter("NamedMap")
                ]
                maps = tuple(name or f"map {index + 1}" for index, name in enumerate(names)) or (
                    "",
                )
        if len(dimensions) > len(_MATRIX_MAP.findall(head)) + 1:
            return None
        models = list(_BRAIN_MODEL.finditer(head))
        counts: dict[str, int] = {}
        for model in models:
            hemisphere = _CORTEX.get(_attribute(model.group(0), "BrainStructure") or "")
            vertices = _attribute(model.group(0), "SurfaceNumberOfVertices")
            if hemisphere and vertices:
                counts[hemisphere] = int(vertices)
        if "R" in counts or length <= _HEAD_BYTES:
            return counts, maps
        if not models or "L" not in counts:
            return None
        left = models[-1].group(0)
        if _CORTEX.get(_attribute(left, "BrainStructure") or "") != "L":
            return None
        offset = int(_attribute(left, "IndexOffset") or -1)
        count = int(_attribute(left, "IndexCount") or -1)
        if offset < 0 or count < 0:
            return None
        shortest, longest = _index_text_bounds(count, counts["L"])
        low = start + models[-1].end() + shortest
        high = start + models[-1].end() + longest + 4096
        handle.seek(low)
        window = handle.read(min(high, start + length) - low)
    for model in _BRAIN_MODEL.finditer(window):
        tag = model.group(0)
        if _attribute(tag, "IndexOffset") != str(offset + count):
            continue
        prefix = window[: model.start()]
        if re.search(rb"<(?!/VertexIndices>|/BrainModel>)", prefix):
            return None
        hemisphere = _CORTEX.get(_attribute(tag, "BrainStructure") or "")
        vertices = _attribute(tag, "SurfaceNumberOfVertices")
        if hemisphere == "R" and vertices:
            counts["R"] = int(vertices)
        return counts, maps
    return None


def cifti_summary(path: Path) -> tuple[dict[str, int], tuple[str, ...]]:
    """Return cortical vertex counts and map names from a CIFTI file header.

    Only the XML header is read, which is much faster than building nibabel
    axes for native-mesh files. Map names come from a scalar or label axis;
    other files report one unnamed map. Files whose header cannot be read this
    way fall back to nibabel.
    """
    import xml.etree.ElementTree as ElementTree

    try:
        fast = _fast_cifti_summary(path)
    except (OSError, ValueError, ElementTree.ParseError):
        fast = None
    if fast is not None:
        return fast
    try:
        xml = _cifti_xml(path)
        root = ElementTree.fromstring(xml) if xml else None
    except (OSError, ValueError, ElementTree.ParseError):
        root = None
    if root is None:
        counts = cortical_vertex_counts(path)
        return counts, (_cifti_maps(path) if counts else ())
    counts: dict[str, int] = {}
    maps: tuple[str, ...] = ("",)
    for mapping in root.iter("MatrixIndicesMap"):
        if (
            mapping.get("IndicesMapToDataType")
            in {
                "CIFTI_INDEX_TYPE_SCALARS",
                "CIFTI_INDEX_TYPE_LABELS",
            }
            and mapping.get("AppliesToMatrixDimension", "").split(",")[0].strip() == "0"
        ):
            names = [str(item.findtext("MapName") or "") for item in mapping.iter("NamedMap")]
            maps = tuple(name or f"map {index + 1}" for index, name in enumerate(names)) or ("",)
        for model in mapping.iter("BrainModel"):
            hemisphere = _CORTEX.get(str(model.get("BrainStructure")))
            vertices = model.get("SurfaceNumberOfVertices")
            if hemisphere and vertices:
                counts[hemisphere] = int(vertices)
    return counts, maps


def _layer_kind(path: Path) -> str | None:
    name = path.name
    if name.endswith(GIFTI_METRICS) or name.endswith(".dscalar.nii"):
        return "metric"
    if name.endswith(GIFTI_LABELS) or name.endswith(".dlabel.nii"):
        return "label"
    if name.endswith(".dtseries.nii"):
        return "connectivity"
    return None


ISC_SPATIAL_SUFFIX = "_desc-iscSpatial_bold.dtseries.nii"
ISC_MANIFEST_SUFFIX = "_desc-isc_manifest.yaml"


def isc_manifest_path(path: Path) -> Path | None:
    """Return the manifest beside an ``isc`` spatial factor, or None if it has none."""
    if not path.name.endswith(ISC_SPATIAL_SUFFIX):
        return None
    manifest = path.with_name(path.name.removesuffix(ISC_SPATIAL_SUFFIX) + ISC_MANIFEST_SUFFIX)
    return manifest if manifest.is_file() else None


def _hemisphere(path: Path) -> str | None:
    if "_hemi-L_" in path.name:
        return "L"
    if "_hemi-R_" in path.name:
        return "R"
    return None


# Header summaries are slow to read over network storage and do not change
# while a file keeps its size and modification time.
_SUMMARIES: dict[tuple[str, str, int, int], object] = {}
_SUMMARIES_LOCK = threading.Lock()
SUMMARY_THREADS = 16


def _memoized(kind: str, path: Path, compute: Callable[[Path], object]) -> object:
    status = path.stat()
    key = (kind, str(path), status.st_size, status.st_mtime_ns)
    with _SUMMARIES_LOCK:
        if key in _SUMMARIES:
            return _SUMMARIES[key]
    value = compute(path)
    with _SUMMARIES_LOCK:
        _SUMMARIES[key] = value
    return value


def _cifti_layer_summary(path: Path) -> tuple[dict[str, int], tuple[str, ...], int] | None:
    try:
        counts, maps = _memoized("cifti", path, cifti_summary)
        return counts, maps, path.stat().st_size
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _gifti_summary(path: Path) -> tuple[tuple[str, ...], dict[str, int]]:
    """Return map names and the cortical vertex count from one GIFTI load."""
    import nibabel as nib

    arrays = nib.load(str(path)).darrays
    maps = tuple(
        str((array.meta or {}).get("Name") or f"map {index + 1}")
        for index, array in enumerate(arrays)
    )
    hemisphere = _hemisphere(path)
    counts = {hemisphere: int(len(arrays[0].data))} if hemisphere and arrays else {}
    return maps, counts


def _gifti_layer_summary(
    paths: dict[str, Path],
) -> tuple[tuple[str, ...], dict[str, int], int] | None:
    first = paths.get("L") or paths["R"]
    try:
        maps = _memoized("gifti", first, _gifti_summary)[0]
        counts = {
            hemisphere: _memoized("gifti", path, _gifti_summary)[1][hemisphere]
            for hemisphere, path in paths.items()
        }
        return maps, counts, sum(path.stat().st_size for path in paths.values())
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None


def build_layers(
    sources: Iterable[tuple[str, Path, str | None] | tuple[str, Path, str | None, str | None]],
    participant: str,
) -> tuple[Layer, ...]:
    """Group derivative files into displayable layers.

    Each source is ``(module, path, space)`` or ``(module, path, space, lineage)``. Left and right GIFTI files with the
    same name apart from their hemisphere entity form one layer. CIFTI files
    without cortical vertices and files of other types are omitted.
    """
    from concurrent.futures import ThreadPoolExecutor

    gifti: dict[tuple[str, Path, str], dict[str, Path]] = {}
    gifti_space: dict[tuple[str, Path, str], str | None] = {}
    gifti_lineage: dict[tuple[str, Path, str], str | None] = {}
    cifti: list[tuple[str, Path, str | None, str | None, str]] = []
    layers: list[Layer] = []
    for module, path, space, *rest in sources:
        lineage = rest[0] if rest else None
        kind = _layer_kind(path)
        if kind is None:
            continue
        if path.name.endswith(".gii"):
            hemisphere = _hemisphere(path)
            if hemisphere is None:
                continue
            key = (module, path.parent, path.name.replace(f"_hemi-{hemisphere}_", "_hemi-X_"))
            gifti.setdefault(key, {})[hemisphere] = path
            gifti_space[key] = space
            gifti_lineage[key] = lineage
            continue
        cifti.append((module, path, space, lineage, kind))
    # Each summary is one small, latency-bound read, so read them concurrently.
    with ThreadPoolExecutor(max_workers=SUMMARY_THREADS) as pool:
        cifti_summaries = list(pool.map(lambda item: _cifti_layer_summary(item[1]), cifti))
        gifti_summaries = list(pool.map(_gifti_layer_summary, gifti.values()))
    for (module, path, space, lineage, kind), summary in zip(cifti, cifti_summaries, strict=True):
        if summary is None:
            continue
        counts, maps, size = summary
        if not counts:
            continue
        if kind == "connectivity":
            maps = ("",)
        label = _display_label(path, participant)
        layers.append(
            Layer(
                id=_identifier("layer", path),
                kind=kind,
                label=label,
                module=module,
                space=space,
                paths={"LR": path},
                maps=maps,
                vertex_counts=counts,
                size_bytes=size,
                contrast=contrast_facets(path, label) if module == "contrasts" else None,
                lineage=lineage,
                intersubject=module == "isc" and isc_manifest_path(path) is not None,
            )
        )
    for (key, paths), summary in zip(gifti.items(), gifti_summaries, strict=True):
        if summary is None:
            continue
        module = key[0]
        first = paths.get("L") or paths["R"]
        maps, counts, size = summary
        label = _display_label(first, participant)
        layers.append(
            Layer(
                id=_identifier("layer", *sorted(map(str, paths.values()))),
                kind=_layer_kind(first) or "metric",
                label=label,
                module=module,
                space=gifti_space[key],
                paths=dict(sorted(paths.items())),
                maps=maps,
                vertex_counts=counts,
                size_bytes=size,
                contrast=contrast_facets(first, label) if module == "contrasts" else None,
                lineage=gifti_lineage[key],
            )
        )
    return tuple(sorted(layers, key=_layer_order))


def build_surfaces(
    sources: Iterable[tuple[str, Path, str | None, Path]],
) -> tuple[SurfaceFamily, ...]:
    """Group display-surface files into complete bilateral families.

    Each source is ``(module, path, space, output_root)``. Surfaces without a
    space entity are native-space surfaces. Incomplete families are omitted.
    """
    grouped: dict[tuple[str, str, Path], list[Path]] = {}
    for module, path, space, root in sources:
        grouped.setdefault((module, space or "fsnative", root), []).append(path)
    families = []
    for (module, space, root), paths in grouped.items():
        try:
            inventory = surface_inventory(paths)
        except ValueError:
            continue
        label = f"{module} {space}"
        if any(family.label == label for family in families):
            label = f"{label} ({root.parent.name if root.name == 'anat' else root.name})"
        families.append(
            SurfaceFamily(
                id=_identifier("surface", *sorted(map(str, paths))),
                label=label,
                module=module,
                space=space,
                paths=inventory,
                vertex_counts=surface_vertex_counts(tuple(inventory.values())),
            )
        )
    return tuple(families)


@dataclass
class Catalog:
    """Lazily index participants from cached registry rows."""

    rows: list[dict]
    _views: dict[tuple[str, str], ParticipantView] = field(default_factory=dict)
    _surfaces: dict[str, SurfaceFamily] = field(default_factory=dict)
    _layers: dict[str, Layer] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def participants(self) -> list[dict[str, object]]:
        """List projects and participants with at least one existing derivative."""
        found: dict[tuple[str, str], set[str]] = {}
        for row in self._derivatives():
            found.setdefault((str(row["project"]), str(row["participant"])), set()).add(
                str(row["module"])
            )
        return [
            {"project": project, "participant": participant, "modules": sorted(modules)}
            for (project, participant), modules in sorted(found.items())
        ]

    def view(self, project: str, participant: str) -> ParticipantView:
        """Return the cached view for one participant, reading manifests on first use.

        Raises KeyError when the participant has no existing derivatives.
        """
        key = (project, participant)
        with self._lock:
            if key in self._views:
                return self._views[key]
        rows = [
            row
            for row in self._derivatives()
            if row.get("project") == project and row.get("participant") == participant
        ]
        if not rows:
            raise KeyError(f"No derivatives for {project} sub-{participant}")
        from nro.bin.scene import _collect

        data, surface_sources, _lesion = _collect(rows, include_heavy=True)
        layers = build_layers(
            (
                (
                    source.module,
                    source.path,
                    entities.get("space") or source.space,
                    source.directory_label,
                )
                for source, entities in data
                if not source.path.name.endswith(".pconn.nii") and source.path.is_file()
            ),
            participant,
        )
        surfaces = build_surfaces(
            (source.module, source.path, source.space, source.output_root)
            for source in surface_sources
            if source.path.is_file()
        )
        view = ParticipantView(project, participant, surfaces, layers)
        with self._lock:
            self._views[key] = view
            self._surfaces.update((surface.id, surface) for surface in surfaces)
            self._layers.update((layer.id, layer) for layer in layers)
        return view

    def refresh(self, rows: list[dict]) -> None:
        """Replace the registry rows and forget every cached participant view.

        Identifiers from earlier views stop resolving, so clients must reload
        the participant they are showing.
        """
        with self._lock:
            self.rows = rows
            self._views.clear()
            self._surfaces.clear()
            self._layers.clear()

    def register(self, layer: Layer) -> None:
        """Make a layer resolvable by identifier, as listed layers are."""
        with self._lock:
            self._layers[layer.id] = layer

    def surface(self, identifier: str) -> SurfaceFamily:
        """Return a surface family from a previously listed view."""
        with self._lock:
            return self._surfaces[identifier]

    def layer(self, identifier: str) -> Layer:
        """Return a layer from a previously listed view."""
        with self._lock:
            return self._layers[identifier]

    def _derivatives(self) -> Iterable[dict]:
        """Yield participant items that completed or have an output directory.

        A stale, held, or rerunning item still shows the files its last run
        published; views read only manifests and files that exist.
        Participant views ignore project-scope items, which have no participant.
        """
        return (
            row
            for row in self.rows
            if row.get("participant")
            and (
                row.get("status") in {"Success", "success"}
                or (row.get("output_root") and Path(str(row["output_root"])).is_dir())
            )
        )


class Catalogs:
    """Hold one lazily built catalog per branch for a shared server.

    ``rows_for`` reads registry rows for a branch name, or for the server
    checkout's own branch when the name is empty.
    """

    def __init__(
        self,
        rows_for: Callable[[str], list[dict]],
        project_root: Callable[[str], Path] | None = None,
    ) -> None:
        """Start with no catalogs; each is built on first use.

        ``project_root`` maps a project name to its BIDS directory; by default
        it is ``<site bids>/<project>``.
        """
        self._rows_for = rows_for
        self._project_root = project_root or _site_project_root
        self._catalogs: dict[str, Catalog] = {}
        self._lock = threading.Lock()

    def get(self, branch: str = "") -> Catalog:
        """Return the catalog for a branch, reading its registry rows on first use."""
        with self._lock:
            if branch in self._catalogs:
                return self._catalogs[branch]
        catalog = Catalog(self._rows_for(branch))
        with self._lock:
            return self._catalogs.setdefault(branch, catalog)

    def refresh(self, branch: str = "") -> Catalog:
        """Reread one branch's registry rows and forget its cached views."""
        catalog = self.get(branch)
        catalog.refresh(self._rows_for(branch))
        return catalog

    def open_file(self, project: str, relative: str, *, branch: str = "") -> Layer:
        """Index one displayable file named relative to a project's BIDS directory.

        A GIFTI file with a hemisphere entity is paired with its other
        hemisphere when that file exists. The resolved path, after following
        symbolic links, must lie inside the project directory.

        Raises PermissionError for a path outside the project, FileNotFoundError
        for a missing file, and ValueError for a file the viewer cannot show.
        """
        root = Path(self._project_root(project)).resolve()
        candidate = (root / relative.strip().lstrip("/")).resolve()
        if not candidate.is_relative_to(root):
            raise PermissionError(f"{relative} is outside the {project} BIDS directory")
        if not candidate.is_file():
            raise FileNotFoundError(f"No file {relative} in the {project} BIDS directory")
        paths = [candidate]
        hemisphere = _hemisphere(candidate)
        if hemisphere and candidate.name.endswith(".gii"):
            other = "R" if hemisphere == "L" else "L"
            partner = candidate.with_name(
                candidate.name.replace(f"_hemi-{hemisphere}_", f"_hemi-{other}_")
            )
            if partner.is_file() and partner.resolve().is_relative_to(root):
                paths.append(partner)
        entities = parse_bids_entities(candidate.name)
        participant = entities.get("sub", "")
        layers = build_layers(
            (("file", path, entities.get("space")) for path in paths), participant
        )
        if not layers:
            raise ValueError(
                f"{relative} is not a cortical GIFTI metric or label, or a CIFTI file "
                "with cortical vertices"
            )
        layer = layers[0]
        self.get(branch).register(layer)
        return layer

    def surface(self, identifier: str) -> SurfaceFamily:
        """Find a surface family listed by any branch's catalog."""
        return self._find("surface", identifier)

    def layer(self, identifier: str) -> Layer:
        """Find a layer listed by any branch's catalog."""
        return self._find("layer", identifier)

    def _find(self, kind: str, identifier: str):
        with self._lock:
            catalogs = tuple(self._catalogs.values())
        for catalog in catalogs:
            try:
                return getattr(catalog, kind)(identifier)
            except KeyError:
                continue
        raise KeyError(f"Unknown {kind} {identifier}; reload the page")


def _site_project_root(project: str) -> Path:
    from nro.site.configuration import settings

    return Path(settings()[0]["bids"]) / project


def branch_names() -> dict[str, object]:
    """List registered branches and name the one the server checkout belongs to."""
    from nro.orchestration.branch_store import BranchStore
    from nro.site.configuration import CHECKOUT, settings

    records = BranchStore(Path(settings()[0]["registry"])).read().topology.records
    current = next(
        (
            name
            for name, record in records.items()
            if Path(CHECKOUT).absolute() in {Path(path).absolute() for path in record.checkouts}
        ),
        None,
    )
    names = sorted(name for name, record in records.items() if not record.retired)
    return {"branches": names, "current": current}


def branch_rows(branch: str | None) -> list[dict]:
    """Read cached registry rows for a named branch, or for the current checkout.

    Raises SystemExit when the branch is unknown or the registry is not active.
    """
    from nro.orchestration.branch_store import BranchStore
    from nro.orchestration.scheduler_bus import read_branch_snapshot
    from nro.site.configuration import CHECKOUT, settings

    control = Path(settings()[0]["registry"])
    checkout = CHECKOUT
    if branch:
        records = BranchStore(control).read().topology.records
        if branch not in records:
            raise SystemExit(
                f"Unknown branch {branch!r}; choose from " + ", ".join(sorted(records))
            )
        checkouts = records[branch].checkouts
        if not checkouts:
            raise SystemExit(f"Branch {branch!r} has no registered checkout")
        checkout = checkouts[0]
    try:
        report = read_branch_snapshot(control, checkout)
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"Cannot read the registry snapshot for {checkout}: {error}") from None
    visible = set(report["visible_ids"])
    return [row for row in report["rows"] if row["id"] in visible]

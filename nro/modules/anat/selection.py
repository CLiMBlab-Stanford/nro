"""Select the T1w and T2w images that define a participant's anatomical reference.

Markup is the record of selection. One marked image is used directly; several
marked images are combined into a robust average. Without markup, a unique
non-excluded candidate is used, and ``nro run`` pins it in markup before
planning so that a later acquisition cannot silently change the reference.
Several unmarked candidates are an error, because no acquisition order can be
recovered from undated sidecars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nro.definitions.markup import SubjectMarkup
from nro.orchestration.planning_context import ParticipantUnavailableError

MODALITIES = ("T1w", "T2w")
_PATTERNS = {
    "T1w": ("anat/*_T1w.nii*", "ses-*/anat/*_T1w.nii*"),
    "T2w": ("anat/*_T2w.nii*", "ses-*/anat/*_T2w.nii*"),
}


class AnatomicalSelectionError(ParticipantUnavailableError, ValueError):
    """Markup does not determine the participant's anatomical reference."""


@dataclass(frozen=True)
class AnatomicalSelection:
    """Selected images per modality and the unmarked selections to pin."""

    t1w: tuple[Path, ...] = ()
    t2w: tuple[Path, ...] = ()
    unpinned: dict[str, Path] = field(default_factory=dict)

    @property
    def images(self) -> tuple[Path, ...]:
        """Return T1w images followed by T2w images."""
        return (*self.t1w, *self.t2w)


def selection_strategy(images: tuple[Path, ...] | list[Path]) -> str:
    """Name the combination that a selected image set implies."""
    return "robust_average" if len(images) > 1 else "first"


def canonical_images(paths: list[Path] | tuple[Path, ...]) -> tuple[Path, ...]:
    """Retain each physical image once under a path that keeps its BIDS name.

    A regular file is preferred over a symlink to it. When only a symlink
    exists, as in git-annex datasets, the symlink path is kept because the
    resolved target name lacks the BIDS suffix.
    """
    unique: dict[Path, Path] = {}
    for path in paths:
        target = path.resolve()
        kept = unique.get(target)
        if kept is None or (kept.is_symlink() and not path.is_symlink()):
            unique[target] = path
    return tuple(unique.values())


def anatomical_candidates(
    subject_dir: Path, modality: str, markup: SubjectMarkup | None = None
) -> tuple[Path, ...]:
    """Return the non-excluded images of one modality under a participant."""
    found: list[Path] = []
    for pattern in _PATTERNS[modality]:
        found.extend(sorted(subject_dir.glob(pattern)))
    if markup is not None:
        found = list(markup.filter(found))
    return canonical_images(found)


def _marked(markup: SubjectMarkup | None, modality: str) -> tuple[Path, ...]:
    if markup is None:
        return ()
    paths = markup.filter(markup.t1w if modality == "T1w" else markup.t2w)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Marked {modality} image does not exist: {path}")
        if not path.name.endswith((f"_{modality}.nii", f"_{modality}.nii.gz")):
            raise ValueError(f"Marked {modality} path has the wrong BIDS suffix: {path}")
    return canonical_images(paths)


def select_anatomicals(
    subject_dir: Path, markup: SubjectMarkup | None = None
) -> AnatomicalSelection:
    """Apply the markup selection rules to one participant."""
    subject_dir = Path(subject_dir)
    selected: dict[str, tuple[Path, ...]] = {}
    unpinned: dict[str, Path] = {}
    ambiguous: dict[str, tuple[Path, ...]] = {}
    for modality in MODALITIES:
        marked = _marked(markup, modality)
        if marked:
            selected[modality] = marked
            continue
        candidates = anatomical_candidates(subject_dir, modality, markup)
        if len(candidates) > 1:
            ambiguous[modality] = candidates
        elif candidates:
            unpinned[modality] = candidates[0]
        selected[modality] = candidates[:1]
    if ambiguous:
        raise AnatomicalSelectionError(_ambiguity_message(subject_dir, markup, ambiguous))
    return AnatomicalSelection(selected["T1w"], selected["T2w"], unpinned)


def _ambiguity_message(
    subject_dir: Path, markup: SubjectMarkup | None, ambiguous: dict[str, tuple[Path, ...]]
) -> str:
    participant = subject_dir.name.removeprefix("sub-")
    project = markup.project if markup is not None else subject_dir.parent.name
    lines = []
    for modality, candidates in ambiguous.items():
        lines.append(f"{subject_dir.name} has {len(candidates)} unselected {modality} images:")
        lines.extend(f"  {path.relative_to(subject_dir)}" for path in candidates)
    first = next(iter(ambiguous.items()))
    example = [f"{project}:", f"  {participant}:"]
    for modality, candidates in ambiguous.items():
        example.append(f"    {modality}: {candidates[0].relative_to(subject_dir)}")
    lines.append(
        "Select one image per modality in markup, or list several to average them."
        f" For example, run `nro def edit markup{_markup_argument(markup)}` and add:"
    )
    lines.extend(f"  {line}" for line in example)
    if markup is None or markup.markup_id is None:
        lines.append(
            "The anat configuration selects no markup; set its `markup` field first"
            f" (the {first[0]} example assumes markup `main`)."
        )
    return "\n".join(lines)


def _markup_argument(markup: SubjectMarkup | None) -> str:
    if markup is None or markup.markup_id in (None, "main"):
        return ""
    return f" {markup.markup_id}"

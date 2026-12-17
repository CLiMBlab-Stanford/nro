"""Pin unique anatomical candidates in markup before ``nro run`` plans work."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from nro.definitions.markup import MarkupStore
from nro.modules.anat.planning import select_anatomicals


def _requires_anat(workflow, modules: Sequence[str]) -> bool:
    from nro.orchestration.catalog import modules_through

    return any(
        descriptor.name == "anat"
        for module in modules
        for descriptor in modules_through(module, workflow)
    )


def _participants(project_root: Path, requested: Sequence[str]) -> list[str]:
    from nro.orchestration.selection import discover_bids_participants

    if requested:
        labels = dict.fromkeys(value.removeprefix("sub-") for value in requested)
        return sorted(label for label in labels if (project_root / f"sub-{label}").is_dir())
    return sorted(set(discover_bids_participants(project_root)))


def pin_unique_anatomicals(
    *,
    bids_root: Path,
    projects: Sequence[str],
    participants: Sequence[str],
    workflows: Mapping[str, object],
    modules: Sequence[str],
) -> tuple[str, ...]:
    """Pin each unmarked unique T1w or T2w image and return what was pinned.

    Participants whose selection is ambiguous or invalid are left alone;
    planning reports them. Markup that lives outside the writable definitions
    store, such as an inherited or packaged document, is not changed.
    """
    markup_ids = {
        workflow.configuration("anat").values.get("markup")
        for workflow in workflows.values()
        if _requires_anat(workflow, modules)
    }
    pinned: list[str] = []
    for markup_id in sorted(value for value in markup_ids if value is not None):
        store = MarkupStore()
        pins: dict[tuple[str, str], dict[str, str]] = {}
        for project in projects:
            for participant in _participants(bids_root / project, participants):
                subject_dir = bids_root / project / f"sub-{participant}"
                try:
                    markup = store.subject(markup_id, project, subject_dir)
                    selection = select_anatomicals(subject_dir, markup)
                except (OSError, ValueError, RuntimeError):
                    continue
                if selection.unpinned:
                    pins[(project, participant)] = {
                        modality: path.relative_to(subject_dir).as_posix()
                        for modality, path in selection.unpinned.items()
                    }
        if pins:
            pinned.extend(_write_pins(store, markup_id, pins))
    return tuple(pinned)


def _write_pins(
    store: MarkupStore, markup_id: str, pins: Mapping[tuple[str, str], Mapping[str, str]]
) -> list[str]:
    from nro.definitions.editor import read_definition, save_definition
    from nro.definitions.markup_pins import pin_markup_text
    from nro.definitions.repository import store_validator
    from nro.site.configuration import definitions_root, require_definition_write

    root = definitions_root()
    path = store.path(markup_id)
    if not path.is_relative_to(root):
        print(
            f"Unique anatomical images were not pinned: markup {markup_id} is not in the"
            f" writable definitions store {root}.",
            file=sys.stderr,
        )
        return []
    try:
        require_definition_write(path)
        expected = read_definition(path)
        text = expected.decode("utf-8") if expected is not None else ""
        for (project, participant), modalities in sorted(pins.items()):
            text = pin_markup_text(text, project, participant, modalities)
        save_definition(
            path,
            text,
            expected=expected,
            store_root=root,
            validate_store=store_validator(root),
        )
    except (OSError, PermissionError, ValueError) as error:
        print(f"Unique anatomical images were not pinned: {error}", file=sys.stderr)
        return []
    return [
        f"{project}/sub-{participant} {modality}: {relative}"
        for (project, participant), modalities in sorted(pins.items())
        for modality, relative in modalities.items()
    ]

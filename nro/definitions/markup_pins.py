"""Record automatic anatomical selections in a markup document.

The writer edits markup text instead of re-serializing it, so comments and
formatting elsewhere in the document survive. Each inserted line carries
``PIN_COMMENT`` so that readers can tell automatic pins from hand-written
selections. Unsupported layouts, such as flow-style mappings, are refused
rather than rewritten.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from nro.definitions.markup import compile_markup
from nro.definitions.parsing import parse_mapping

PIN_COMMENT = "pinned automatically by nro"


class MarkupPinError(ValueError):
    """The markup document cannot be pinned without rewriting its layout."""


def _content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _key_line(key: str, indent: int) -> re.Pattern[str]:
    quoted = rf"""(?:{re.escape(key)}|"{re.escape(key)}"|'{re.escape(key)}')"""
    return re.compile(rf"^ {{{indent}}}{quoted}:[ \t]*(#.*)?$")


def _key(value: str) -> str:
    """Return a mapping key that YAML reads back as the string ``value``."""
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", value) and value.lower() not in _RESERVED
    return value if plain else f'"{value}"'


_RESERVED = frozenset({"y", "n", "yes", "no", "on", "off", "true", "false", "null"})


def pin_markup_text(
    text: str, project: str, participant: str, pins: Mapping[str, str | Sequence[str]]
) -> str:
    """Return ``text`` with T1w or T2w selections added for one participant.

    ``pins`` maps a modality to a path, or a list of paths to average,
    relative to the subject directory. Modalities that the participant already
    selects are refused.
    """
    pins = {modality: _paths(value) for modality, value in pins.items()}
    participant = participant.removeprefix("sub-")
    before = compile_markup(parse_mapping(text, source="markup"), source="markup")
    record = before.get(project, {}).get(participant, {})
    for modality in pins:
        if modality not in {"T1w", "T2w"}:
            raise MarkupPinError(f"Cannot pin modality {modality}")
        if record.get(modality):
            raise MarkupPinError(f"{project}/sub-{participant} already selects {modality}")
    lines = text.splitlines()
    project_index = next(
        (i for i, line in enumerate(lines) if _key_line(project, 0).match(line)), None
    )
    if project_index is None:
        if project in before:
            raise MarkupPinError(f"Markup project {project} uses an unsupported layout")
        block = [f"{_key(project)}:", f"  {_key(participant)}:"]
        block.extend(
            f"    {modality}: {_render(paths)}  # {PIN_COMMENT}" for modality, paths in pins.items()
        )
        while lines and not lines[-1].strip():
            lines.pop()
        lines.extend(([""] if lines else []) + block)
        return _verified(text, "\n".join(lines) + "\n", project, participant, pins)
    end = next(
        (
            i
            for i in range(project_index + 1, len(lines))
            if _content(lines[i]) and _indent(lines[i]) == 0
        ),
        len(lines),
    )
    children = [i for i in range(project_index + 1, end) if _content(lines[i])]
    child_indent = _indent(lines[children[0]]) if children else 2
    subject_index = next(
        (
            i
            for i in children
            if _key_line(participant, child_indent).match(lines[i])
            or _key_line(f"sub-{participant}", child_indent).match(lines[i])
        ),
        None,
    )
    if subject_index is None:
        if participant in before.get(project, {}):
            raise MarkupPinError(
                f"Markup subject {project}/sub-{participant} uses an unsupported layout"
            )
        field_indent = child_indent * 2
        insert = (children[-1] + 1) if children else project_index + 1
        new = [f"{' ' * child_indent}{_key(participant)}:"]
    else:
        fields = [i for i in children if i > subject_index and _indent(lines[i]) > child_indent]
        following = [i for i in children if i > subject_index]
        if following and following[0] in fields:
            field_indent = _indent(lines[following[0]])
        else:
            field_indent = child_indent * 2
        insert = subject_index + 1
        new = []
    new.extend(
        f"{' ' * field_indent}{modality}: {_render(paths)}  # {PIN_COMMENT}"
        for modality, paths in pins.items()
    )
    lines[insert:insert] = new
    return _verified(text, "\n".join(lines) + "\n", project, participant, pins)


def _paths(value: str | Sequence[str]) -> tuple[str, ...]:
    paths = (value,) if isinstance(value, str) else tuple(value)
    if not paths or any(not path or any(c in path for c in ",[]#:\n") for path in paths):
        raise MarkupPinError(f"Cannot pin {value!r}")
    return paths


def _render(paths: tuple[str, ...]) -> str:
    return paths[0] if len(paths) == 1 else "[" + ", ".join(paths) + "]"


def _verified(
    original: str,
    updated: str,
    project: str,
    participant: str,
    pins: Mapping[str, tuple[str, ...]],
) -> str:
    """Require that the edit adds exactly the requested selections."""
    before = compile_markup(parse_mapping(original, source="markup"), source="markup")
    after = compile_markup(parse_mapping(updated, source="markup"), source="markup")
    expected = {key: dict(value) for key, value in before.items()}
    subjects = expected.setdefault(project, {})
    record = dict(
        subjects.get(participant)
        or compile_markup({project: {participant: {}}})[project][participant]
    )
    for modality, paths in pins.items():
        record[modality] = tuple(Path(path).as_posix() for path in paths)
    subjects[participant] = record
    if after != expected:
        raise MarkupPinError(
            f"Could not add an automatic pin for {project}/sub-{participant} without"
            " changing other markup"
        )
    return updated

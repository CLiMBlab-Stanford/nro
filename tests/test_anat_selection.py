from __future__ import annotations

from pathlib import Path

import pytest

from nro.definitions.markup import SubjectMarkup, compile_markup
from nro.definitions.markup_pins import PIN_COMMENT, MarkupPinError, pin_markup_text
from nro.definitions.parsing import parse_mapping
from nro.modules.anat.selection import (
    AnatomicalSelectionError,
    select_anatomicals,
    selection_strategy,
)
from nro.orchestration import anatomical_pins as pinning
from nro.orchestration.planning_context import ParticipantUnavailableError


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    return path


def _subject(tmp_path: Path) -> Path:
    return tmp_path / "BIDS/climb/sub-c022"


def test_unique_unmarked_images_are_selected_and_reported_for_pinning(tmp_path: Path) -> None:
    subject = _subject(tmp_path)
    t1w = _write(subject / "ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    t2w = _write(subject / "ses-a/anat/sub-c022_ses-a_T2w.nii.gz")

    selection = select_anatomicals(subject, SubjectMarkup("main", "climb", subject))

    assert selection.images == (t1w, t2w)
    assert selection.unpinned == {"T1w": t1w, "T2w": t2w}


def test_one_marked_image_is_used_despite_other_candidates(tmp_path: Path) -> None:
    subject = _subject(tmp_path)
    _write(subject / "ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    marked = _write(subject / "ses-b/anat/sub-c022_ses-b_T1w.nii.gz")

    selection = select_anatomicals(subject, SubjectMarkup("main", "climb", subject, t1w=(marked,)))

    assert selection.t1w == (marked,)
    assert selection.t2w == ()
    assert selection.unpinned == {}
    assert selection_strategy(selection.t1w) == "first"


def test_several_marked_images_are_averaged(tmp_path: Path) -> None:
    subject = _subject(tmp_path)
    first = _write(subject / "ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    second = _write(subject / "ses-b/anat/sub-c022_ses-b_T1w.nii.gz")

    selection = select_anatomicals(
        subject, SubjectMarkup("main", "climb", subject, t1w=(second, first))
    )

    assert selection.t1w == (second, first)
    assert selection_strategy(selection.t1w) == "robust_average"


def test_several_unmarked_candidates_raise_a_participant_error_with_an_example(
    tmp_path: Path,
) -> None:
    subject = _subject(tmp_path)
    _write(subject / "ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    _write(subject / "ses-b/anat/sub-c022_ses-b_T1w.nii.gz")
    _write(subject / "ses-a/anat/sub-c022_ses-a_T2w.nii.gz")

    with pytest.raises(AnatomicalSelectionError) as raised:
        select_anatomicals(subject, SubjectMarkup("main", "climb", subject))

    assert isinstance(raised.value, ParticipantUnavailableError)
    message = str(raised.value)
    assert "sub-c022 has 2 unselected T1w images" in message
    assert "ses-b/anat/sub-c022_ses-b_T1w.nii.gz" in message
    assert "nro def edit markup" in message
    assert "  climb:\n    c022:\n      T1w: ses-a/anat/sub-c022_ses-a_T1w.nii.gz" in message
    assert "T2w" not in message


def test_excluded_candidates_do_not_count(tmp_path: Path) -> None:
    subject = _subject(tmp_path)
    kept = _write(subject / "ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    _write(subject / "ses-b/anat/sub-c022_ses-b_T1w.nii.gz")
    markup = SubjectMarkup("main", "climb", subject, excluded=(subject / "ses-b",))

    assert select_anatomicals(subject, markup).unpinned == {"T1w": kept}


def test_missing_modalities_are_empty(tmp_path: Path) -> None:
    subject = _subject(tmp_path)
    subject.mkdir(parents=True)

    selection = select_anatomicals(subject, SubjectMarkup("main", "climb", subject))

    assert selection.images == ()
    assert selection.unpinned == {}


MARKUP = """\
# Hand-written selections.
climb:
  c001:
    exclude:
      - ses-bad
  c022:
    msmall:
      rest:
        - ses-a/func/sub-c022_ses-a_task-rest_bold.nii.gz
ev:
  s1:
    lesion: true
"""


def _compiled(text: str) -> dict:
    return compile_markup(parse_mapping(text, source="test"))


def test_pin_is_added_to_an_existing_subject_without_disturbing_comments() -> None:
    updated = pin_markup_text(MARKUP, "climb", "c022", {"T1w": "ses-a/anat/a_T1w.nii.gz"})

    assert updated.startswith("# Hand-written selections.\n")
    assert f"  c022:\n    T1w: ses-a/anat/a_T1w.nii.gz  # {PIN_COMMENT}\n    msmall:" in updated
    assert _compiled(updated)["climb"]["c022"]["T1w"] == ("ses-a/anat/a_T1w.nii.gz",)


def test_pin_adds_missing_subjects_and_projects() -> None:
    subject = pin_markup_text(MARKUP, "climb", "c035", {"T2w": "anat/b_T2w.nii.gz"})
    project = pin_markup_text(MARKUP, "moth", "UTS01", {"T1w": "anat/c_T1w.nii.gz"})

    assert _compiled(subject)["climb"]["c035"]["T2w"] == ("anat/b_T2w.nii.gz",)
    assert _compiled(subject)["ev"] == _compiled(MARKUP)["ev"]
    assert project.endswith(f"\nmoth:\n  UTS01:\n    T1w: anat/c_T1w.nii.gz  # {PIN_COMMENT}\n")


def test_pin_refuses_existing_selections_and_flow_layouts() -> None:
    marked = pin_markup_text(MARKUP, "climb", "c022", {"T1w": "a_T1w.nii.gz"})

    with pytest.raises(MarkupPinError, match="already selects T1w"):
        pin_markup_text(marked, "climb", "c022", {"T1w": "b_T1w.nii.gz"})
    with pytest.raises(MarkupPinError, match="unsupported layout"):
        pin_markup_text("climb: {c022: {lesion: false}}\n", "climb", "c022", {"T1w": "a_T1w.nii"})


def test_pin_pass_collects_unique_candidates_and_skips_ambiguous_participants(
    tmp_path: Path, monkeypatch
) -> None:
    bids = tmp_path / "BIDS"
    _write(bids / "climb/sub-c035/ses-a/anat/sub-c035_ses-a_T1w.nii.gz")
    _write(bids / "climb/sub-c022/ses-a/anat/sub-c022_ses-a_T1w.nii.gz")
    _write(bids / "climb/sub-c022/ses-b/anat/sub-c022_ses-b_T1w.nii.gz")

    class Store:
        def subject(self, markup_id, project, subject_dir):
            return SubjectMarkup(markup_id, project, subject_dir)

    class Workflow:
        def configuration(self, name):
            return type("Configuration", (), {"values": {"markup": "main"}})()

    written = {}
    monkeypatch.setattr(pinning, "MarkupStore", Store)
    monkeypatch.setattr(pinning, "_requires_anat", lambda workflow, modules: True)
    monkeypatch.setattr(
        pinning,
        "_write_pins",
        lambda store, markup_id, pins: written.update(pins) or ["written"],
    )

    result = pinning.pin_unique_anatomicals(
        bids_root=bids,
        projects=["climb"],
        participants=[],
        workflows={"main": Workflow()},
        modules=["func"],
    )

    assert result == ("written",)
    assert written == {("climb", "c035"): {"T1w": "ses-a/anat/sub-c035_ses-a_T1w.nii.gz"}}


def test_numeric_participant_labels_are_quoted_and_matched() -> None:
    added = pin_markup_text(MARKUP, "ev", "1089", {"T1w": "anat/a_T1w.nii.gz"})
    assert f'\n  "1089":\n    T1w: anat/a_T1w.nii.gz  # {PIN_COMMENT}\n' in added
    assert _compiled(added)["ev"]["1089"]["T1w"] == ("anat/a_T1w.nii.gz",)

    quoted = MARKUP + '  "774":\n    exclude:\n      - ses-a\n'
    updated = pin_markup_text(quoted, "ev", "774", {"T1w": "anat/b_T1w.nii.gz"})
    assert updated.count('"774":') == 1
    assert _compiled(updated)["ev"]["774"]["T1w"] == ("anat/b_T1w.nii.gz",)

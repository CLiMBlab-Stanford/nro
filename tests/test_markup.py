from __future__ import annotations

import json
from pathlib import Path

import pytest

from nro.definitions.markup import MarkupStore, SubjectMarkup, compile_markup
from nro.definitions.migrations import update_store
from nro.definitions.parsing import DefinitionError
from nro.definitions.repository import create_store, validate_store
from nro.definitions.store import ConfigStore, WorkflowError
from nro.engine.bids import discover_raw_runs
from nro.modules.anat.cli import source_image_path
from nro.modules.anat.inputs import load_anat_image
from nro.modules.anat.planning import (
    _effective_markup_contract,
    raw_anatomical_images,
    raw_anatomical_inputs,
)


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_markup_compiler_uses_project_and_subject_hierarchy() -> None:
    result = compile_markup(
        {
            "nptl": {
                "sub-t20": {
                    "T1w": "ses-anat/anat/sub-t20_ses-anat_T1w.nii.gz",
                    "exclude": ["ses-bad/func/sub-t20_ses-bad_task-rest_bold.nii.gz"],
                },
                "t12": None,
            }
        }
    )

    assert result["nptl"]["t20"]["T1w"] == ("ses-anat/anat/sub-t20_ses-anat_T1w.nii.gz",)
    assert result["nptl"]["t20"]["T2w"] == ()
    assert result["nptl"]["t12"] == {
        "T1w": (),
        "T2w": (),
        "exclude": (),
        "lesion": False,
        "msmall": {"rest": ()},
    }


def test_markup_compiler_accepts_fixed_msmall_calibration_runs(tmp_path: Path) -> None:
    result = compile_markup(
        {
            "nptl": {
                "t20": {
                    "msmall": {
                        "rest": [
                            "ses-a/func/sub-t20_ses-a_task-Rest_run-01_bold.nii.gz",
                            "ses-b/func/sub-t20_ses-b_task-Rest_run-01_bold.nii.gz",
                        ]
                    }
                }
            }
        }
    )

    assert result["nptl"]["t20"]["msmall"]["rest"] == (
        "ses-a/func/sub-t20_ses-a_task-Rest_run-01_bold.nii.gz",
        "ses-b/func/sub-t20_ses-b_task-Rest_run-01_bold.nii.gz",
    )
    with pytest.raises(DefinitionError, match="must not be empty"):
        compile_markup({"nptl": {"t20": {"msmall": {"rest": []}}}})
    with pytest.raises(DefinitionError, match="cannot combine lesion and MSMAll"):
        compile_markup(
            {
                "nptl": {
                    "t20": {
                        "lesion": True,
                        "msmall": {"rest": ["ses-a/func/sub-t20_task-Rest_bold.nii.gz"]},
                    }
                }
            }
        )


def test_markup_compiler_accepts_only_boolean_lesion_flags() -> None:
    assert compile_markup({"nptl": {"t20": {"lesion": True}}})["nptl"]["t20"]["lesion"] is True
    with pytest.raises(DefinitionError, match="lesion must be a boolean"):
        compile_markup({"nptl": {"t20": {"lesion": "true"}}})


def test_captured_markup_defaults_historical_missing_lesion_to_false(tmp_path: Path) -> None:
    value = SubjectMarkup("main", "nptl", tmp_path / "sub-01").as_dict()
    value.pop("lesion")

    assert SubjectMarkup.from_dict(value).lesion is False


def test_captured_markup_defaults_historical_missing_msmall_to_empty(tmp_path: Path) -> None:
    value = SubjectMarkup("main", "nptl", tmp_path / "sub-01").as_dict()
    value.pop("msmall")

    assert SubjectMarkup.from_dict(value).msmall_rest == ()


def test_missing_markup_fields_retain_automatic_discovery(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    automatic_t1 = _write(subject / "ses-a/anat/sub-t20_ses-a_T1w.nii.gz")
    automatic_t2 = _write(subject / "ses-a/anat/sub-t20_ses-a_T2w.nii.gz")
    marked_t1 = _write(subject / "ses-b/anat/sub-t20_ses-b_T1w.nii.gz")
    excluded_run = _write(subject / "ses-a/func/sub-t20_ses-a_task-rest_run-1_bold.nii.gz")
    retained_run = _write(subject / "ses-a/func/sub-t20_ses-a_task-rest_run-2_bold.nii.gz")
    root = tmp_path / "definitions"
    _write(
        root / "markup/main_markup.yml",
        "nptl:\n  t20:\n    T1w: ses-b/anat/sub-t20_ses-b_T1w.nii.gz\n"
        "    exclude:\n      - ses-a/func/sub-t20_ses-a_task-rest_run-1_bold.nii.gz\n",
    )
    markup = MarkupStore(root).subject("main", "nptl", subject)

    assert raw_anatomical_images(subject, markup) == (marked_t1, automatic_t2)
    assert [run.path for run in discover_raw_runs(subject, markup=markup)] == [retained_run]
    assert markup.is_excluded(excluded_run)
    assert not markup.is_excluded(automatic_t1)


def test_anatomical_contract_omits_exclusions_that_remove_no_candidate(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    selected_t1 = _write(subject / "ses-selected/anat/sub-t20_ses-selected_T1w.nii.gz")
    _write(subject / "ses-bad/func/sub-t20_ses-bad_task-rest_bold.nii.gz")
    excluded = subject / "ses-bad"
    markup = SubjectMarkup("main", "nptl", subject, t1w=(selected_t1,), excluded=(excluded,))

    assert _effective_markup_contract(subject, markup, (selected_t1,))["exclude"] == []


def test_anatomical_contract_retains_exclusions_that_remove_candidates(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    selected_t1 = _write(subject / "ses-selected/anat/sub-t20_ses-selected_T1w.nii.gz")
    _write(subject / "ses-bad/anat/sub-t20_ses-bad_T2w.nii.gz")
    excluded = subject / "ses-bad"
    markup = SubjectMarkup("main", "nptl", subject, t1w=(selected_t1,), excluded=(excluded,))

    assert _effective_markup_contract(subject, markup, (selected_t1,))["exclude"] == [str(excluded)]


def test_anatomical_contract_is_unchanged_by_pinning_a_unique_candidate(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    t1w = _write(subject / "ses-a/anat/sub-t20_ses-a_T1w.nii.gz")
    t2w = _write(subject / "ses-a/anat/sub-t20_ses-a_T2w.nii.gz")
    unmarked = SubjectMarkup("main", "nptl", subject)
    pinned = SubjectMarkup("main", "nptl", subject, t1w=(t1w,), t2w=(t2w,))

    unmarked_contract = _effective_markup_contract(
        subject, unmarked, raw_anatomical_images(subject, unmarked)
    )

    assert unmarked_contract == _effective_markup_contract(
        subject, pinned, raw_anatomical_images(subject, pinned)
    )
    assert unmarked_contract["T1w"] == [str(t1w)]
    assert SubjectMarkup.from_dict(unmarked_contract).t2w == (t2w,)


def test_anatomical_discovery_deduplicates_session_aliases(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    t1w = _write(subject / "ses-ex123/anat/sub-t20_ses-ex123_T1w.nii.gz")
    t2w = _write(subject / "ses-ex123/anat/sub-t20_ses-ex123_T2w.nii.gz")
    alias_dir = subject / "ses-anat/anat"
    alias_dir.mkdir(parents=True)
    (alias_dir / "sub-t20_ses-anat_T1w.nii.gz").symlink_to(t1w)
    (alias_dir / "sub-t20_ses-anat_T2w.nii.gz").symlink_to(t2w)

    assert raw_anatomical_images(subject) == (t1w, t2w)


def test_anatomical_discovery_keeps_bids_names_of_annexed_images(tmp_path: Path) -> None:
    subject = tmp_path / "BIDS/moth/sub-UTS01"
    annexed = _write(tmp_path / "BIDS/moth/.git/annex/objects/MD5E-s1--abc.nii.gz")
    anat = subject / "ses-1/anat"
    anat.mkdir(parents=True)
    t1w = anat / "sub-UTS01_ses-1_T1w.nii.gz"
    t1w.symlink_to(annexed)

    assert raw_anatomical_images(subject) == (t1w,)
    assert raw_anatomical_images(subject, SubjectMarkup("main", "moth", subject)) == (t1w,)


def test_anatomical_module_keeps_modality_of_annexed_images(tmp_path: Path) -> None:
    annexed = _write(tmp_path / "BIDS/moth/.git/annex/objects/MD5E-s1--abc.nii.gz")
    t1w = tmp_path / "BIDS/moth/sub-UTS01/ses-1/anat/sub-UTS01_ses-1_T1w.nii.gz"
    t1w.parent.mkdir(parents=True)
    t1w.symlink_to(annexed)

    path = source_image_path(t1w, project="moth")

    assert path == t1w
    assert load_anat_image(path).modality == "T1w"


def test_missing_project_or_subject_produces_empty_markup(tmp_path: Path) -> None:
    root = tmp_path / "definitions"
    _write(root / "markup/main_markup.yml", "other:\n  someone: {}\n")
    subject = tmp_path / "BIDS/nptl/sub-t20"

    markup = MarkupStore(root).subject("main", "nptl", subject)

    assert markup == SubjectMarkup("main", "nptl", subject)


def test_markup_uses_nearest_definition_in_inheritance_chain(tmp_path: Path) -> None:
    child, parent = tmp_path / "child", tmp_path / "parent"
    _write(parent / "markup/main_markup.yml", "nptl:\n  t20:\n    lesion: true\n")
    subject = tmp_path / "BIDS/nptl/sub-t20"

    assert MarkupStore(roots=(child, parent)).subject("main", "nptl", subject).lesion
    _write(child / "markup/main_markup.yml", "{}\n")
    assert not MarkupStore(roots=(child, parent)).subject("main", "nptl", subject).lesion


def test_captured_markup_rejects_paths_outside_subject(tmp_path: Path) -> None:
    value = SubjectMarkup("main", "nptl", tmp_path / "sub-01").as_dict()
    value["exclude"] = [str(tmp_path / "sub-02/bad.nii.gz")]

    with pytest.raises(ValueError, match="escapes"):
        SubjectMarkup.from_dict(json.loads(json.dumps(value)))


def test_markup_rejects_scalar_exclusions_and_anatomical_conflicts() -> None:
    with pytest.raises(DefinitionError, match="must be a list"):
        compile_markup({"nptl": {"t20": {"exclude": "ses-bad"}}})
    with pytest.raises(DefinitionError, match="selects and excludes"):
        compile_markup(
            {
                "nptl": {
                    "t20": {
                        "T1w": "ses-anat/anat/sub-t20_T1w.nii.gz",
                        "exclude": ["ses-anat"],
                    }
                }
            }
        )


def test_excluded_metadata_is_absent_from_planning_and_execution(
    tmp_path: Path, monkeypatch
) -> None:
    subject = tmp_path / "BIDS/nptl/sub-t20"
    image = _write(subject / "anat/sub-t20_T1w.nii.gz")
    sidecar = _write(subject / "anat/sub-t20_T1w.json", '{"AcquisitionTime": "12:00:00"}')
    markup = SubjectMarkup("main", "nptl", subject, excluded=(sidecar,))

    assert raw_anatomical_inputs(subject, markup) == (image,)
    monkeypatch.setenv("NRO_SOURCE_MARKUP", json.dumps(markup.as_dict()))
    assert load_anat_image(image, default_session="ses-default").json is None


def test_existing_store_may_omit_empty_main_markup(tmp_path: Path) -> None:
    root = create_store(tmp_path / "definitions")
    update_store(root, {Path("markup/main_markup.yml"): None})

    assert validate_store(root)["markup"] == 0
    assert MarkupStore(root).subject("main", "nptl", tmp_path / "sub-t20").t1w == ()


def test_workflow_rejects_mixed_markup_views(tmp_path: Path) -> None:
    root = create_store(tmp_path / "definitions")
    update_store(
        root,
        {
            Path("markup/alternate_markup.yml"): b"{}\n",
            Path("configs/anat/alternate_anat.yml"): b"markup: alternate\n",
            Path("workflows/mixed_workflow.yml"): b"anat: alternate\n",
        },
    )

    with pytest.raises(WorkflowError, match="same markup"):
        ConfigStore(root).resolve("mixed")

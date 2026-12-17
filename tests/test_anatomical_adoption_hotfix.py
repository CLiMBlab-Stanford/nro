from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

import nro.orchestration.planner as orchestration_planner
from nro.definitions.markup import MarkupStore
from nro.definitions.migrations import refresh_manifest
from nro.definitions.store import ConfigStore
from nro.orchestration.artifact_resolution import scientific_contracts
from nro.orchestration.hotfixes.v0720_markup_anatomical_selection import (
    SelectionUnavailable,
    anatomical_inputs,
    migrate,
    published_selection,
    restrict,
)
from nro.orchestration.planner import build_subject_work_items
from nro.orchestration.registry import Registry


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _anat(tmp_path: Path, monkeypatch, markup: str):
    bids = tmp_path / "bids"
    configs = tmp_path / "configs"
    if not configs.exists():
        shutil.copytree(ConfigStore().root, configs)
    (configs / "markup").mkdir(exist_ok=True)
    (configs / "markup" / "main_markup.yml").write_text(markup)
    refresh_manifest(configs)
    monkeypatch.setattr(orchestration_planner, "MarkupStore", lambda: MarkupStore(configs))
    workflow = ConfigStore(configs).resolve("main")
    registry = Registry.for_project("demo", bids_root=bids)
    registered = registry.register_workflow(workflow)
    items = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=bids,
    )
    (item,) = [value for value in items if value.module == "anat"]
    return item.work_item_contract, scientific_contracts((item,))[item.key]


def test_restricting_a_multi_image_contract_reproduces_the_pinned_contract(
    tmp_path: Path, monkeypatch
) -> None:
    subject = tmp_path / "bids/demo/sub-01"
    for session in ("a", "b"):
        for modality in ("T1w", "T2w"):
            stem = subject / f"ses-{session}/anat/sub-01_ses-{session}_{modality}"
            _write(stem.with_suffix(".nii.gz"))
            _write(stem.with_suffix(".json"), json.dumps({"MagneticFieldStrength": 3}))
    both = "demo:\n  '01':\n" + "".join(
        f"    {modality}: [ses-a/anat/sub-01_ses-a_{modality}.nii.gz,"
        f" ses-b/anat/sub-01_ses-b_{modality}.nii.gz]\n"
        for modality in ("T1w", "T2w")
    )
    pinned = "demo:\n  '01':\n" + "".join(
        f"    {modality}: ses-a/anat/sub-01_ses-a_{modality}.nii.gz\n"
        for modality in ("T1w", "T2w")
    )

    old_work_item, old_science = _anat(tmp_path, monkeypatch, both)
    new_work_item, new_science = _anat(tmp_path, monkeypatch, pinned)

    selection = {
        modality: [str(subject / f"ses-a/anat/sub-01_ses-a_{modality}.nii.gz")]
        for modality in ("T1w", "T2w")
    }
    assert len(anatomical_inputs(old_work_item)["T1w"]) == 2
    assert old_work_item != new_work_item
    assert restrict(old_work_item, selection) == new_work_item
    assert restrict(old_science, selection) == new_science
    # Current contracts are fixed points of the hotfix.
    assert migrate(new_science, None, scientific=True) == new_science
    assert restrict(new_science, selection) == new_science


def test_unmarked_historical_contract_fills_its_selection_from_inputs() -> None:
    contract = {
        "module": "anat",
        "contract_schema": 15,
        "configuration": "c",
        "inputs": [{"source": "/b/sub-1/ses-a/anat/sub-1_ses-a_T1w.nii.gz"}],
        "processing": {"source_markup": {"id": "main", "T1w": [], "T2w": []}},
    }

    migrated = migrate(contract, None, scientific=True)

    assert "contract_schema" not in migrated
    assert migrated["processing"]["source_markup"]["T1w"] == [
        "/b/sub-1/ses-a/anat/sub-1_ses-a_T1w.nii.gz"
    ]


def test_published_selection_reads_sources_and_strategy(tmp_path: Path) -> None:
    first = "/b/demo/sub-1/ses-a/anat/sub-1_ses-a_T1w.nii.gz"
    second = "/b/demo/sub-1/ses-b/anat/sub-1_ses-b_T1w.nii.gz"
    sidecar = tmp_path / "sub-1_desc-preproc_T1w.json"
    image = str(tmp_path / "sub-1_desc-preproc_T1w.nii.gz")

    def published(strategy: str, sources: list[str]) -> dict:
        sidecar.write_text(json.dumps({"SelectionStrategy": strategy, "Sources": sources}))
        return published_selection((image,), {"T1w": [first, second], "T2w": []})

    copies = [f"bids::anat/main-x/sub-1/ses-{s}/anat/sub-1_ses-{s}_T1w.nii.gz" for s in "ba"]
    assert published("first", copies) == {"T1w": [second], "T2w": []}
    assert published("robust_average", copies) == {"T1w": [second, first], "T2w": []}
    with pytest.raises(SelectionUnavailable, match="matches 0 inputs"):
        published("first", ["bids::anat/main-x/sub-1/ses-c/anat/sub-1_ses-c_T1w.nii.gz"])
    published("first", copies)
    with pytest.raises(SelectionUnavailable, match="no single published T2w image"):
        published_selection((image,), {"T1w": [first, second], "T2w": [second]})


def test_restrict_drops_unselected_evidence_only() -> None:
    kept, dropped = "/b/demo/sub-1/a/anat/x_T1w.nii.gz", "/b/demo/sub-1/b/anat/y_T1w.nii.gz"
    bold = "/b/demo/sub-1/a/func/z_bold.nii.gz"
    contract = {
        "inputs": [kept, dropped, bold],
        "processing": {
            "source_markup": {"T1w": [], "T2w": []},
            "gradient_unwarping": [{"source": kept}, {"source": dropped}],
            "source_metadata": [
                {"source": "sub-1/a/anat/x_T1w.nii.gz"},
                {"source": "sub-1/b/anat/y_T1w.nii.gz"},
            ],
            "msmall": {"calibration_runs": [{"bold": "a/func/z_bold.nii.gz"}]},
        },
    }

    result = restrict(contract, {"T1w": [kept], "T2w": []})

    assert result["inputs"] == [kept, bold]
    assert result["processing"]["gradient_unwarping"] == [{"source": kept}]
    assert result["processing"]["source_metadata"] == [{"source": "sub-1/a/anat/x_T1w.nii.gz"}]
    assert result["processing"]["source_markup"] == {"T1w": [kept], "T2w": []}
    assert result["processing"]["msmall"] == contract["processing"]["msmall"]
    assert yaml.safe_dump(contract)  # the input contract is unchanged
    assert contract["inputs"] == [kept, dropped, bold]

"""Clean selected ancestor data without writing into either producer's tree."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from nro.definitions.runtime import configure
from nro.engine.image_paths import sidecar_json_path
from nro.engine.images import load_gifti_timeseries
from nro.modules.clean import module as clean
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext, InputBinding

pytestmark = pytest.mark.integration


@pytest.fixture(params=[None, "ses-1"])
def cleaning_case(tmp_path, request):
    session = request.param
    paths = BranchPaths("feature/clean", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    ancestor = BranchPaths("dev", paths.bids, paths.work, paths.development)
    relative = Path("sub-1") / session if session else Path("sub-1")
    stem = "sub-1" + ("_ses-1" if session else "") + "_task-test_run-01"
    raw = paths.source_project("demo") / relative / "func"
    raw.mkdir(parents=True)
    events = raw / f"{stem}_events.tsv"
    events.write_text("onset\tduration\ttrial_type\n10\t2\ta\n40\t2\ta\n")
    logical_anat = paths.source_project("demo") / "derivatives/nro/anat/main"
    anat = logical_anat / "sub-1/anat"
    anat.mkdir(parents=True)
    mask = anat / "sub-1_mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3), dtype=np.float32), np.eye(4)), mask)
    anatomy = anat / "sub-1_desc-preprocessAnat_manifest.json"
    anatomy.write_text(
        json.dumps(
            {
                "mni_template": str(mask),
                "outputs": {
                    "gray_matter_mask": str(mask),
                    "surfaces": {"lh.midthickness": str(mask), "rh.midthickness": str(mask)},
                },
            }
        )
    )
    logical_func = paths.source_project("demo") / "derivatives/nro/func/main"
    func = ancestor.output_project("demo") / "derivatives/nro/func/main" / relative / "func"
    func.mkdir(parents=True)
    rng = np.random.default_rng(9)
    metrics = []
    for space in ("T1w", "fsnative"):
        names = (
            [f"{stem}_space-T1w_desc-preproc_bold.nii.gz"]
            if space == "T1w"
            else [
                f"{stem}_space-fsnative_hemi-{hemi}_desc-preproc_bold.func.gii"
                for hemi in ("L", "R")
            ]
        )
        for name in names:
            path = func / name
            if space == "T1w":
                nib.save(
                    nib.Nifti1Image(rng.normal(size=(3, 3, 3, 60)).astype("float32"), np.eye(4)),
                    path,
                )
            else:
                nib.save(
                    nib.gifti.GiftiImage(
                        darrays=[
                            nib.gifti.GiftiDataArray(rng.normal(size=7).astype("float32"))
                            for _ in range(60)
                        ]
                    ),
                    path,
                )
            sidecar_json_path(path).write_text(json.dumps({"RepetitionTime": 2.0}))
            metrics.append(str(path))
    manifest = func / f"{stem}_desc-preprocessFunc_manifest.json"
    manifest.write_text(json.dumps({"run_stem": stem, "public_outputs": {"clean_inputs": metrics}}))
    pd.DataFrame({"trans_x": rng.normal(size=60), "motion_outlier00": [1] + [0] * 59}).to_csv(
        func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False
    )
    (func / f"{stem}_desc-confounds_timeseries.json").write_text("{}")
    context = ExecutionContext(
        paths,
        "demo",
        "clean:test",
        (
            InputBinding("dev", "func:test", 1, logical_func / relative / "func", func, stem),
            InputBinding("main", "anat:test", 1, anat, anat, "sub-1"),
        ),
    )
    cfg = yaml.safe_load(
        (
            Path(clean.__file__).parents[2] / "definitions/starters/configs/clean/main_clean.yml"
        ).read_text()
    )
    container_image = tmp_path / "qunex.sif"
    container_image.write_bytes(b"container")
    cfg["container"].update(
        image=str(container_image),
        engine="true",
        bind=[],
        no_container=False,
    )
    configure(
        {
            "clean": cfg,
            "common": {
                "project": "demo",
                "func_id": "main",
                "anat_id": "main",
                "clean_id": "main",
                "qunex_home_dirname": "_qunex_home",
                "wb_command": "wb_command",
            },
        }
    )
    args = ["--sub-id", "sub-1", "--run-stem", stem]
    if session:
        args.extend(["--ses-id", session])
    return args, context, (anat, func), events


@pytest.mark.parametrize("space", ["T1w", "fsnative"])
@pytest.mark.parametrize("smoothing", [0, 2])
def test_clean_graph_keeps_selected_inputs_and_owned_outputs(cleaning_case, space, smoothing):
    args, context, sources, events = cleaning_case
    before = {p: p.read_bytes() for root in sources for p in root.rglob("*") if p.is_file()}
    job, _, count = clean.build_module(
        args + ["--space", space, "--smoothing", str(smoothing)], execution_context=context
    )
    graph = job._graph.freeze()
    anatomy_manifest = next(sources[0].glob("*_manifest.json"))
    assert all(anatomy_manifest not in step.inputs for step in graph.steps)
    for step in graph.steps:
        for path in step.outputs:
            context.require_output(path)
    assert any(events in step.inputs for step in graph.steps)
    assert count == (2 if space == "fsnative" else 1)
    assert not context.paths.output_project("demo").exists()
    if space == "fsnative":
        if smoothing == 0:
            with job.run_context():
                job.execute()
        else:
            for step in graph.steps:
                # Steps run outside the runner, which would create their directories.
                for output in step.outputs:
                    output.parent.mkdir(parents=True, exist_ok=True)
                if step.name.startswith("Smooth Surface:"):
                    source = next(path for path in step.inputs if path.name.endswith(".func.gii"))
                    shutil.copy2(source, step.outputs[0])
                elif step.action is not None:
                    step.action()
                else:
                    pytest.fail(f"Unexpected external step in clean test: {step.name}")
        final = next(step for step in graph.steps if step.completion_boundary)
        assert final.outputs[0].is_file()
        for path in context.paths.output_project("demo").rglob("*.func.gii"):
            data = load_gifti_timeseries(path)
            assert data.shape == (60, 7)
            assert np.isfinite(data).all()
            sidecar = json.loads(sidecar_json_path(path).read_text())
            assert sidecar["Cleaning"]["RetainedFrames"] == 59
            assert sidecar["Cleaning"]["CleaningDefined"]
            smoothed_input = sidecar["Cleaning"]["SmoothedInput"]
            if smoothing:
                assert smoothed_input.endswith("_desc-smoothedPreClean_bold.func.gii")
                assert not Path(smoothed_input).is_absolute()
            else:
                assert smoothed_input is None
    else:
        graph.steps[0].action()
    assert {p: p.read_bytes() for root in sources for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("missing", ["main", "dev"])
def test_clean_rejects_missing_selection(cleaning_case, missing):
    args, context, _, _ = cleaning_case
    context = replace(
        context, inputs=tuple(item for item in context.inputs if item.branch != missing)
    )
    with pytest.raises(ValueError, match="not selected"):
        clean.build_module(
            args + ["--space", "fsnative", "--smoothing", "0"], execution_context=context
        )
    assert not context.paths.output_project("demo").exists()


def test_clean_rejects_foreign_container_home(cleaning_case):
    args, context, _, _ = cleaning_case
    with pytest.raises(ValueError, match="outside"):
        clean.build_module(
            args
            + [
                "--space",
                "fsnative",
                "--smoothing",
                "0",
                "--container-home",
                str(context.paths.work / "foreign"),
            ],
            execution_context=context,
        )

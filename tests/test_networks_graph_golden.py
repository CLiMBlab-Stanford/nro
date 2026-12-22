"""The networks graph keeps its step contracts across refactors."""

from __future__ import annotations

import logging
from itertools import count

import pytest

from nro.modules.networks.config import (
    InputsConfig,
    LabelingConfig,
    ModuleConfig,
    OslomConfig,
    OutputConfig,
)
from nro.modules.networks.module import build_module
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner

CASES = {
    "ica_correlation": dict(source="microparcellation", strategy="ica_correlation"),
    "ica_loading": dict(source="dynconn", strategy="ica"),
    "clustering": dict(source="dynconn", strategy="clustering"),
    "oslom": dict(source="microparcellation", strategy="oslom"),
    "ica_correlation_labeled": dict(
        source="microparcellation", strategy="ica_correlation", labeling=True
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_networks_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph

    settings = CASES[case]
    paths = BranchPaths("dev", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    context = ExecutionContext(paths, "demo", "networks:test", ())
    source = paths.source_project("demo") / "derivatives/nro"
    features = source / f"{settings['source']}/sub-01/features.dtseries.nii"
    manifest = features.with_name("manifest.yaml")
    surfaces = (source / "anat/L.surf.gii", source / "anat/R.surf.gii")
    anatomy = source / "anat/T1w.nii.gz"
    transform = source / "anat/from-MNI_to-T1w.h5"
    anatomy_manifest = source / "anat/manifest.yaml"
    labeling_surfaces = tuple(
        source / f"anat/{hemi}.{kind}.surf.gii"
        for kind in ("white", "pial", "sphere.reg")
        for hemi in ("L", "R")
    )
    for path in (
        features,
        manifest,
        *surfaces,
        anatomy,
        transform,
        anatomy_manifest,
        *labeling_surfaces,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
    oslom = tmp_path / "oslom"
    oslom.write_bytes(b"command")
    prefix = "sub-01_space-fsnative_smoothing-2mm"
    cfg = ModuleConfig(
        inputs=InputsConfig(
            source=settings["source"],
            source_manifest=manifest,
            features=features,
            spatial_reference=features,
            source_representation="low_rank" if settings["source"] == "dynconn" else "pconn",
            domain="surface",
            space="fsnative",
            source_surfaces=surfaces,
            anatomical_manifest=anatomy_manifest,
            anatomical_reference=anatomy,
            mni_to_t1w_transform=transform,
            labeling_surfaces=labeling_surfaces,
            wb_command="wb_command",
        ),
        output=OutputConfig(
            directory=paths.output_project("demo") / "derivatives/nro/networks/main/sub-01",
            work_directory=paths.private_project("demo") / "derivatives/nro/networks/main/sub-01",
            prefix=prefix,
        ),
        connectivity_source=settings["source"],
        parcellation_strategy=settings["strategy"],
        oslom=OslomConfig(executable=oslom),
        labeling=LabelingConfig(enabled=settings.get("labeling", False)),
    )

    def build():
        runner = Runner(
            module_name="Networks",
            container=None,
            binds=(),
            logger=logging.getLogger(__name__),
            next_step=count(1).__next__,
            execution_context=context,
        )
        build_module(cfg, runner)
        return runner

    assert_matches_golden(f"networks_{case}", record_graph(build, tmp_path, monkeypatch))


def test_networks_golden_cases_cover_every_strategy():
    from nro.modules.networks.methods import SUPPORTED_STRATEGIES

    assert {case["strategy"] for case in CASES.values()} == {*SUPPORTED_STRATEGIES, "oslom"}

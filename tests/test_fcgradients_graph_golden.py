"""The gradient graph keeps its step contracts across refactors."""

from __future__ import annotations

import logging
from itertools import count

import pytest

from nro.modules.fcgradients.config import InputsConfig, ModuleConfig, OutputConfig
from nro.modules.fcgradients.module import build_module
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner

CASES = {
    "surface": dict(domain="surface", surface_mesh="target"),
    "surface_fslr32k": dict(domain="surface", surface_mesh="fsLR32k"),
    "volume": dict(domain="volume", surface_mesh="target"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_fcgradients_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph

    settings = CASES[case]
    paths = BranchPaths("dev", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    context = ExecutionContext(paths, "demo", "fcgradients:test", ())
    source = paths.source_project("demo") / "derivatives/nro"
    surface = settings["domain"] == "surface"
    series = source / ("dynconn/sub-01/s.dtseries.nii" if surface else "dynconn/sub-01/s.nii.gz")
    manifest = series.with_name("manifest.yaml")
    pairs = {
        name: (source / f"anat/L.{name}.gii", source / f"anat/R.{name}.gii")
        for name in ("surf", "sphere", "mesh_sphere", "label")
    }
    mask = source / "anat/gm.nii.gz"
    for path in (series, manifest, mask, *(p for pair in pairs.values() for p in pair)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
    on_mesh = settings["surface_mesh"] == "fsLR32k"
    inputs = InputsConfig(
        source_manifest=manifest,
        timeseries=series,
        representation="full",
        domain=settings["domain"],
        space="fsnative" if surface else "MNI152NLin2009cAsym",
        smoothing_mm=0,
        surfaces=pairs["surf"] if surface else (),
        spheres=pairs["sphere"] if on_mesh else (),
        mesh_spheres=pairs["mesh_sphere"] if on_mesh else (),
        mesh_labels=pairs["label"] if on_mesh else (),
        mask=None if surface else mask,
    )
    cfg = ModuleConfig(
        inputs=inputs,
        output=OutputConfig(
            directory=paths.output_project("demo") / "derivatives/nro/fcgradients/main/sub-01",
            work_directory=paths.private_project("demo")
            / "derivatives/nro/fcgradients/main/sub-01",
            prefix="sub-01_space-test_smoothing-0mm",
        ),
        surface_mesh=settings["surface_mesh"],
    )

    def build():
        runner = Runner(
            module_name="Gradients",
            container=None,
            binds=(),
            logger=logging.getLogger(__name__),
            next_step=count(1).__next__,
            execution_context=context,
        )
        build_module(cfg, runner)
        return runner

    assert_matches_golden(f"fcgradients_{case}", record_graph(build, tmp_path, monkeypatch))

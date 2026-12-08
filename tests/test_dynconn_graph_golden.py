"""The dynamic-connectivity graph keeps its step contracts across refactors."""

from __future__ import annotations

import logging
from itertools import count

import pytest

from nro.modules.dynconn.config import InputsConfig, ModuleConfig, OutputConfig
from nro.modules.dynconn.module import build_module
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner

CASES = {
    "surface": dict(domain="surface", low_rank=False),
    "surface_low_rank": dict(domain="surface", low_rank=True),
    "volume": dict(domain="volume", low_rank=False),
    "volume_low_rank": dict(domain="volume", low_rank=True),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_dynconn_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph

    settings = CASES[case]
    paths = BranchPaths("dev", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    context = ExecutionContext(paths, "demo", "dynconn:test", ())
    source = paths.source_project("demo") / "derivatives/nro/clean/sub-01"
    surface = settings["domain"] == "surface"
    suffix = "dtseries.nii" if surface else "bold.nii.gz"
    runs = tuple((source / f"run-{index}_{suffix}",) for index in (1, 2))
    masks = tuple(source / f"run-{index}_mask.tsv" for index in (1, 2))
    for path in (*(run[0] for run in runs), *masks):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
        path.with_name(path.name.split(".")[0] + ".json").write_text("{}")
    space = "fsnative" if surface else "MNI152NLin6Asym"
    cfg = ModuleConfig(
        inputs=InputsConfig(runs, masks, settings["domain"], space, 2),
        output=OutputConfig(
            directory=paths.output_project("demo") / "derivatives/nro/dynconn/main/sub-01",
            work_directory=paths.private_project("demo") / "derivatives/nro/dynconn/main/sub-01",
            prefix=f"sub-01_space-{space}_smoothing-2mm",
        ),
        low_rank=settings["low_rank"],
    )

    def build():
        runner = Runner(
            module_name="Dynamic Connectivity",
            container=None,
            binds=(),
            logger=logging.getLogger(__name__),
            next_step=count(1).__next__,
            execution_context=context,
        )
        build_module(cfg, runner)
        return runner

    assert_matches_golden(f"dynconn_{case}", record_graph(build, tmp_path, monkeypatch))

"""The intersubject-correlation graph keeps its step contracts across refactors."""

from __future__ import annotations

import logging
from itertools import count

import pytest

from nro.modules.isc.config import InputsConfig, ModuleConfig, OutputConfig
from nro.modules.isc.module import build_module
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner

CASES = {"surface": "surface", "volume": "volume"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_isc_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph

    domain = CASES[case]
    paths = BranchPaths("dev", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    context = ExecutionContext(paths, "demo", "isc:test", ())
    source = paths.source_project("demo") / "derivatives/nro/clean/sub-01"
    surface = domain == "surface"
    suffix = "dtseries.nii" if surface else "bold.nii.gz"
    runs = tuple((source / f"run-{index}_{suffix}",) for index in (1, 2))
    masks = tuple(source / f"run-{index}_mask.tsv" for index in (1, 2))
    events = paths.source_project("demo") / "sub-01/func/sub-01_task-movie_run-1_events.tsv"
    for path in (*(run[0] for run in runs), *masks, events):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
        path.with_name(path.name.split(".")[0] + ".json").write_text("{}")
    space = "fsnative" if surface else "MNI152NLin6Asym"
    cfg = ModuleConfig(
        inputs=InputsConfig(
            functional=runs,
            temporal_masks=masks,
            run_stems=("sub-01_task-movie_run-1", "sub-01_task-movie_run-2"),
            run_entities=({"task": "movie", "run": "1"}, {"task": "movie", "run": "2"}),
            events=(events, None),
            domain=domain,
            space=space,
            smoothing_mm=2,
        ),
        output=OutputConfig(
            directory=paths.output_project("demo") / "derivatives/nro/isc/main/sub-01/isc-movie",
            work_directory=paths.private_project("demo")
            / "derivatives/nro/isc/main/sub-01/isc-movie",
            prefix=f"sub-01_isc-movie_space-{space}_smoothing-2mm",
        ),
        definition="movie",
        tasks=("movie",),
    )

    def build():
        runner = Runner(
            module_name="isc",
            container=None,
            binds=(),
            logger=logging.getLogger(__name__),
            next_step=count(1).__next__,
            execution_context=context,
        )
        build_module(cfg, runner)
        return runner

    assert_matches_golden(f"isc_{case}", record_graph(build, tmp_path, monkeypatch))

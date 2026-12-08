"""The microparcellation graph keeps its step contracts across refactors."""

from __future__ import annotations

import logging
from dataclasses import replace
from itertools import count

import pytest

from nro.modules.microparcellation.config import InputsConfig, ModuleConfig, OutputConfig
from nro.modules.microparcellation.module import build_module
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner


def _surface_config(source):
    from test_microparcellation_resumption import _write_functional, _write_surface
    from test_volume_microparcellation import _small_resumable_volume_config

    template, _ = _small_resumable_volume_config(source / "template")
    surfaces, functionals = [], []
    for index, hemi in enumerate(("L", "R"), start=1):
        surface = source / f"sub-test_hemi-{hemi}_midthickness.surf.gii"
        functional = source / f"sub-test_hemi-{hemi}_desc-clean_bold.func.gii"
        _write_surface(surface)
        _write_functional(functional, index)
        surfaces.append(surface)
        functionals.append(functional)
    return replace(
        template,
        inputs=InputsConfig(
            functional=(tuple(functionals),),
            temporal_masks=(source / "sub-test_desc-confounds_timeseries.tsv",),
            domain="surface",
            surface=tuple(surfaces),
        ),
        coarsening=replace(template.coarsening, target_vertices=4, iterations=2),
    )


def _volume_config(source):
    from test_volume_microparcellation import _small_resumable_volume_config

    return _small_resumable_volume_config(source)[0]


CASES = {"surface": _surface_config, "volume": _volume_config}


@pytest.mark.parametrize("case", sorted(CASES))
def test_microparcellation_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph

    paths = BranchPaths("dev", tmp_path / "BIDS", tmp_path / "WORK", tmp_path / "NRO_DEV")
    context = ExecutionContext(paths, "demo", "microparcellation:test", ())
    source = paths.source_project("demo") / "derivatives/nro/clean/sub-01"
    (source / "template").mkdir(parents=True)
    cfg = CASES[case](source)
    cfg = replace(
        cfg,
        output=OutputConfig(
            directory=paths.output_project("demo")
            / "derivatives/nro/microparcellation/main/sub-01",
            work_directory=paths.private_project("demo")
            / "derivatives/nro/microparcellation/main/sub-01",
            prefix="sub-01",
        ),
    )

    def build():
        runner = Runner(
            module_name="Microparcellation",
            container=None,
            binds=(),
            logger=logging.getLogger(__name__),
            next_step=count(1).__next__,
            execution_context=context,
        )
        build_module(cfg, runner)
        return runner

    assert_matches_golden(f"microparcellation_{case}", record_graph(build, tmp_path, monkeypatch))

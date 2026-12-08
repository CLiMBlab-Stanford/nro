"""The contrasts graph keeps its step contracts across refactors."""

from __future__ import annotations

import json

import pytest

from nro.definitions.store import ConfigStore
from nro.engine.bids import discover_raw_runs
from nro.modules.contrasts.module import build_module
from nro.modules.contrasts.task_models import load_task_model
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext, InputBinding

CASES = {
    "volume": dict(domain="volume", smoothing=0),
    "volume_smoothed": dict(domain="volume", smoothing=2),
    "surface": dict(domain="surface", smoothing=0),
    "surface_smoothed": dict(domain="surface", smoothing=2),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_contrasts_graph_matches_golden_contract(tmp_path, monkeypatch, case):
    from graph_golden import assert_matches_golden, record_graph
    from test_contrasts import _synthetic_project

    settings = CASES[case]
    root = _synthetic_project(tmp_path / "BIDS", settings["domain"])
    paths = BranchPaths("dev", root.parent, tmp_path / "WORK", tmp_path / "NRO_DEV")
    runs = discover_raw_runs(root / "sub-01")
    functional = root / "derivatives/nro/func/main/sub-01/ses-01/func"
    anatomy = root / "derivatives/nro/anat/main/sub-01/anat"
    anatomy.mkdir(parents=True)
    surfaces = {f"{hemi}.midthickness": str(anatomy / f"{hemi}.surf.gii") for hemi in ("lh", "rh")}
    manifest = anatomy / "sub-01_desc-preprocessAnat_manifest.json"
    manifest.write_text(json.dumps({"outputs": {"surfaces": surfaces}}))
    bindings = tuple(
        InputBinding("main", f"func:{index}", 1, functional, functional, run.stem)
        for index, run in enumerate(runs, start=1)
    ) + (InputBinding("main", "anat:1", 1, anatomy, anatomy, "sub-01"),)
    context = ExecutionContext(paths, "demo", "contrasts:test", bindings)
    config = ConfigStore().load_configuration("contrasts", "main").values
    config.update(noise_model="ols")
    # The test installation's image path changes between sessions.
    config["container"] = {**config["container"], "image": "qunex.sif"}
    # Surface smoothing runs in a container, which is not part of a step contract.
    monkeypatch.setattr("nro.modules.contrasts.module.build_container", lambda *a, **k: None)

    def build():
        runner, _ = build_module(
            runs=runs,
            participant="01",
            project_root=root,
            func_id="main",
            anat_id="main",
            config_id="main",
            model_id="langlocSN/main",
            model=load_task_model("langlocSN/main"),
            config=config,
            space="T1w" if settings["domain"] == "volume" else "fsnative",
            smoothing=settings["smoothing"],
            work_root=paths.work / "demo/derivatives/nro/contrasts/main",
            execution_context=context,
        )
        return runner

    assert_matches_golden(f"contrasts_{case}", record_graph(build, tmp_path, monkeypatch))

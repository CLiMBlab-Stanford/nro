"""Statistical identities, missing conditions and contrasts publication."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.testing import assert_allclose

from nro.definitions.store import ConfigStore
from nro.engine.bids import BidsRun, discover_raw_runs
from nro.engine.cifti import indexed_cifti_indices, load_indexed_cifti_map
from nro.engine.io import read_public_json
from nro.modules.contrasts.compiler import compile_model, realize_run_node
from nro.modules.contrasts.contract import validate_completion
from nro.modules.contrasts.design import build_design as fit_design
from nro.modules.contrasts.estimation import meta_records
from nro.modules.contrasts.io import load_fit, save_fit
from nro.modules.contrasts.models import validate_model
from nro.modules.contrasts.module import run_module
from nro.modules.contrasts.paths import node_prefix
from nro.modules.contrasts.planning import selected_runs
from nro.modules.contrasts.statistics import (
    Estimate,
    aggregate,
    fit_glm,
    linear_combination,
    percent_signal_change,
)
from nro.modules.contrasts.task_models import load_task_model, register_contrasts


def load_model(identifier, config=None):
    """Compile the shipped task fixture for low-level estimator tests."""
    return compile_model(
        load_task_model(identifier),
        identifier,
        config or ConfigStore().load_configuration("contrasts", "main").values,
    )


def test_stable_input_filter_limits_contrast_runs(tmp_path: Path) -> None:
    func = tmp_path / "sub-01" / "func"
    func.mkdir(parents=True)
    runs = tuple(
        BidsRun(
            participant="01",
            session=session,
            stem=f"sub-01_ses-{session}_task-langlocSN_run-1",
            entities={"ses": session, "task": "langlocSN", "run": "1"},
            path=func / f"sub-01_ses-{session}_task-langlocSN_run-1_bold.nii.gz",
        )
        for session in ("keep", "drop")
    )
    for run in runs:
        (func / f"{run.stem}_events.tsv").write_text("onset\tduration\n")

    selected = selected_runs(runs, "langlocSN/main", "01", {"ses": ["keep"]})

    assert selected == (runs[0],)


def test_contrast_selection_skips_runs_without_events(tmp_path: Path) -> None:
    func = tmp_path / "sub-01" / "func"
    func.mkdir(parents=True)
    runs = tuple(
        BidsRun(
            participant="01",
            session=None,
            stem=f"sub-01_task-langlocSN_run-{index}",
            entities={"task": "langlocSN", "run": str(index)},
            path=func / f"sub-01_task-langlocSN_run-{index}_bold.nii.gz",
        )
        for index in (1, 2)
    )
    (func / f"{runs[0].stem}_events.tsv").write_text("onset\tduration\n")

    assert selected_runs(runs, "langlocSN/main", "01") == (runs[0],)


def test_multitask_model_selects_and_compiles_declared_source_tasks(
    tmp_path: Path, monkeypatch
) -> None:
    from nro.engine.cli import matches_work_item_selectors
    from nro.modules.contrasts import task_models
    from nro.modules.contrasts.task_models import scientific_model, select_models

    runs = tuple(
        BidsRun(
            participant="01",
            session=None,
            stem=f"sub-01_task-{task}_run-1",
            entities={"task": task, "run": "1"},
            path=tmp_path / "sub-01" / "func" / f"sub-01_task-{task}_run-1_bold.nii.gz",
        )
        for task in ("sentences", "pictures", "rest")
    )
    (tmp_path / "sub-01" / "func").mkdir(parents=True)
    (tmp_path / "task-sentences_events.tsv").write_text("onset\tduration\n")
    (tmp_path / "task-pictures_events.tsv").write_text("onset\tduration\n")
    source = {
        "model_set": "main",
        "tasks": ["sentences", "pictures"],
        "conditions": "trial_type",
        "contrasts": {"language": {"trial_type.language": 1}},
    }
    selected = selected_runs(runs, "language/main", "01", model=source)
    compiled = compile_model(
        source,
        "language/main",
        ConfigStore().load_configuration("contrasts", "main").values,
    )

    assert selected == runs[:2]
    assert compiled["Input"]["task"] == ["sentences", "pictures"]
    assert scientific_model(source)["tasks"] == ["sentences", "pictures"]

    root = tmp_path / "definitions/contrasts/language"
    root.mkdir(parents=True)
    root.joinpath("main.yml").write_text(yaml.safe_dump(source), encoding="utf-8")
    monkeypatch.setattr(task_models, "definitions_roots", lambda: (tmp_path / "definitions",))
    assert set(select_models(tasks=("pictures",), root=tmp_path / "definitions/contrasts")) == {
        "language/main"
    }
    assert not select_models(tasks=("language",), root=tmp_path / "definitions/contrasts")
    assert set(select_models(analyses=("language",), root=tmp_path / "definitions/contrasts")) == {
        "language/main"
    }
    assert matches_work_item_selectors(
        {"task": "language", "model": "main"}, {"source_task": ("pictures",)}
    )


def test_single_task_model_contract_remains_implicit() -> None:
    from nro.modules.contrasts.task_models import scientific_model

    assert "tasks" not in scientific_model(load_task_model("langlocSN/main"))


def build_design(node, events, confounds, tr, config):
    """Resolve a test run's metadata before constructing its numerical design."""
    return fit_design(
        realize_run_node(node, events, confounds, config), events, confounds, tr, config
    )


def _fits():
    rng = np.random.default_rng(109)
    result = {}
    for index, n in enumerate((90, 110, 130)):
        design = np.column_stack((np.ones(n), rng.normal(size=(n, 3))))
        # Correlated predictors make dropping coefficient covariance detectable.
        design[:, 2] += 0.7 * design[:, 1]
        y = design @ rng.normal(size=(4, 9)) + rng.normal(size=(n, 9)) * (index + 1)
        result[str(index)] = fit_glm(y, design, retained=np.ones(n, bool), ar_grid=np.array([0.0]))
    return result


@pytest.mark.parametrize("weights", [[1 / 3] * 3, [0.1, 0.3, 0.6]])
def test_general_contrast_commutes_with_common_run_aggregation(weights):
    fits = _fits()
    c = np.array([0, 1.2, -0.7, 0.25])
    per_run = [Estimate({key: c}) for key in fits]
    contrast_first = linear_combination(per_run, weights).evaluate(fits)
    pooled_conditions = [
        linear_combination([Estimate({key: np.eye(4)[j]}) for key in fits], weights)
        for j in range(4)
    ]
    aggregate_first = linear_combination(pooled_conditions, list(c)).evaluate(fits)
    for statistic in ("effect", "variance", "t", "dof"):
        assert_allclose(contrast_first[statistic], aggregate_first[statistic], rtol=1e-12)
    expected_variance = sum(w * w * fit.variance(c) for w, fit in zip(weights, fits.values()))
    expected_dof = expected_variance**2 / sum(
        (w * w * fit.variance(c)) ** 2 / fit.dof for w, fit in zip(weights, fits.values())
    )
    assert_allclose(aggregate_first["variance"], expected_variance)
    assert_allclose(aggregate_first["dof"], expected_dof)


def test_missing_conditions_and_overlapping_runs_preserve_covariance():
    fits = _fits()
    a = aggregate([Estimate({key: np.array([0, 1, 0, 0])}) for key in ("0", "1")], fits)
    b = aggregate([Estimate({key: np.array([0, 0, 1, 0])}) for key in ("1", "2")], fits)
    result = linear_combination([a, b], [1, -1]).evaluate(fits)
    cross = fits["1"].covariance[0, 1, 2] * fits["1"].residual_variance / 4
    independent = a.evaluate(fits)["variance"] + b.evaluate(fits)["variance"]
    assert_allclose(result["variance"], independent - 2 * cross, rtol=1e-6)
    assert not np.allclose(result["variance"], independent)


def test_disjoint_conditions_recover_welch_satterthwaite():
    fits = _fits()
    a = Estimate({"0": np.array([0, 1, 0, 0])})
    b = Estimate({"2": np.array([0, 0, 1, 0])})
    result = linear_combination([a, b], [1, -1]).evaluate(fits)
    va, vb = a.evaluate(fits)["variance"], b.evaluate(fits)["variance"]
    assert_allclose(result["variance"], va + vb)
    assert_allclose(result["dof"], (va + vb) ** 2 / (va**2 / fits["0"].dof + vb**2 / fits["2"].dof))


def test_duplicate_run_pool_is_rejected():
    fits = _fits()
    estimate = Estimate({"0": np.ones(4)})
    with pytest.raises(ValueError, match="more than once"):
        aggregate([estimate, estimate], fits)


def test_gap_aware_gls_matches_direct_matrix_calculation_and_compact_roundtrip(tmp_path):
    rng = np.random.default_rng(91)
    n, rho = 75, 0.6
    retained = np.ones(n, bool)
    retained[[2, 3, 5, 10, 18, 19]] = False
    x = np.column_stack((np.ones(n), rng.normal(size=n)))
    y = rng.normal(size=(n, 7))
    fit = fit_glm(y, x[retained], retained=retained, ar_grid=np.array([rho]), block_size=3)
    indices = np.flatnonzero(retained)
    covariance = rho ** np.abs(indices[:, None] - indices[None, :])
    inverse = np.linalg.inv(covariance)
    coefficient_covariance = np.linalg.inv(x[retained].T @ inverse @ x[retained])
    beta = coefficient_covariance @ x[retained].T @ inverse @ y[retained]
    residual = y[retained] - x[retained] @ beta
    scale = np.einsum("tv,ts,sv->v", residual, inverse, residual) / (retained.sum() - 2)
    assert_allclose(fit.beta, beta, rtol=1e-6, atol=1e-7)
    assert_allclose(fit.residual_variance, scale, rtol=1e-6)
    assert_allclose(fit.covariance[0], coefficient_covariance)
    record, paths = save_fit(tmp_path / "fit", fit)
    assert len(paths) == 5
    restored = load_fit(record, slice(2, 5))
    assert_allclose(restored.variance(np.array([0, 1])), fit.variance(np.array([0, 1]))[2:5])


def test_gls_preserves_unfiltered_observations_and_counts_retained_frames():
    rng = np.random.default_rng(23)
    n = 100
    retained = np.ones(n, bool)
    retained[::11] = False
    times = np.arange(n)
    x = np.column_stack((np.ones(n), np.sin(2 * np.pi * 0.3 * times)))
    y = rng.normal(size=(n, 4)) + 20 * x[:, 1, None]
    fitted = fit_glm(y, x[retained], retained=retained, ar_grid=np.array([0.0]))
    assert fitted.dof == retained.sum() - 2
    expected = np.linalg.lstsq(x[retained], y[retained], rcond=None)[0]
    assert_allclose(fitted.beta, expected, rtol=1e-6, atol=1e-7)
    residual = y[retained] - x[retained] @ expected
    assert_allclose(fitted.residual_variance, (residual**2).sum(axis=0) / fitted.dof, rtol=1e-6)


def test_percent_signal_change_uses_only_retained_frames_and_preserves_slopes():
    retained = np.array([True, True, False, True])
    data = np.array(
        [
            [90.0, 0.0, -2.0],
            [100.0, 0.0, -1.0],
            [900.0, 0.0, 100.0],
            [110.0, 0.0, -3.0],
        ]
    )

    scaled, invalid = percent_signal_change(data, retained)

    assert invalid == 2
    assert_allclose(scaled[:, 0], [-10.0, 0.0, 800.0, 10.0])
    assert_allclose(scaled[:, 1:], 0.0)
    design = np.column_stack((np.ones(3), [-1.0, 0.0, 1.0]))
    raw_fit = fit_glm(data, design, retained=retained, ar_grid=np.array([0.0]))
    scaled_fit = fit_glm(scaled, design, retained=retained, ar_grid=np.array([0.0]))
    assert_allclose(scaled_fit.beta[1, 0], raw_fit.beta[1, 0])
    assert_allclose(scaled_fit.residual_variance[0], raw_fit.residual_variance[0], atol=1e-20)


def test_nested_summaries_keep_original_run_variance_contributions():
    fits = _fits()
    effects = [Estimate({key: np.array([0, 1, 0, 0])}) for key in fits]
    session = aggregate(effects[:2], fits)
    nested = aggregate([session, effects[2]], fits).evaluate(fits)
    direct = linear_combination(effects, [0.25, 0.25, 0.5]).evaluate(fits)
    for key in direct:
        assert_allclose(nested[key], direct[key])


def test_precision_weights_need_not_commute_and_ignore_zero_variance_locations():
    fits = _fits()
    a = [Estimate({key: np.array([0, 1, 0, 0])}) for key in fits]
    b = [Estimate({key: np.array([0, 0, 1, 0])}) for key in fits]
    pooled = linear_combination(
        [aggregate(a, fits, weighting="precision"), aggregate(b, fits, weighting="precision")],
        [1, -1],
    ).evaluate(fits)
    contrast = aggregate(
        [linear_combination([x, y], [1, -1]) for x, y in zip(a, b)], fits, weighting="precision"
    ).evaluate(fits)
    assert not np.allclose(pooled["effect"], contrast["effect"])
    for fit in fits.values():
        fit.residual_variance[0] = 0
    invalid = aggregate(a, fits, weighting="precision").evaluate(fits)
    assert np.isnan(invalid["t"][0])
    assert np.isfinite(invalid["t"][1:]).all()


def test_task_coefficients_remain_nuisance_adjusted_with_rank_protection():
    from nro.modules.contrasts.models import event_design

    rng = np.random.default_rng(63)
    config = ConfigStore().load_configuration("contrasts", "main").values
    config.update(nuisance_variance_explained=1.0)
    node = load_model("langlocSN/main", config)["Nodes"][0]
    events = pd.DataFrame(
        {"onset": [5, 35, 65, 95], "duration": [6] * 4, "trial_type": ["S", "N"] * 2}
    )
    confounds = pd.DataFrame({"csf": rng.normal(size=130), "motion_outlier00": [1] + [0] * 129})
    raw_node = realize_run_node(node, events, confounds, config)
    raw_node["Model"]["X"] = ["trial_type.S", "trial_type.N", "csf", 1]
    raw = event_design(raw_node, events, confounds, 1)
    confounds["csf"] += 2 * raw["trial_type.S"]
    raw = event_design(raw_node, events, confounds, 1)
    data = raw.to_numpy() @ np.array([2, -1, 3, 100])[:, None] + rng.normal(size=(130, 10))
    design = build_design(node, events, confounds, 1, config)
    fit = fit_glm(data, design.matrix, retained=design.retained, ar_grid=np.array([0.0]))
    assert design.metadata["ObservationDimension"] == design.retained.sum()
    assert design.metadata["TemporalFiltering"] == "none"
    expected = np.linalg.lstsq(raw.to_numpy()[design.retained], data[design.retained], rcond=None)[
        0
    ]
    indices = [list(raw).index(name) for name in design.names]
    assert_allclose(design.coefficient_map @ fit.beta, expected[indices], rtol=1e-5, atol=1e-5)
    assert design.metadata["NuisancePCs"] == 1
    config["minimum_temporal_rank"] = 200
    node = load_model("langlocSN/main", config)["Nodes"][0]
    assert build_design(node, events, confounds, 1, config).metadata["NuisancePCs"] == 0


@pytest.mark.parametrize("estimated", [False, True])
def test_gap_aware_ar1_null_calibration(estimated):
    from scipy.linalg import cholesky
    from scipy.stats import t

    rng = np.random.default_rng(655)
    n = 160
    retained = np.ones(n, bool)
    retained[::13] = False
    times = np.arange(n)
    x = np.column_stack([np.sin(times * 0.23), rng.normal(size=n)])
    y = cholesky(0.6 ** abs(times[:, None] - times[None, :]), lower=True) @ rng.normal(
        size=(n, 3000)
    )
    grid = np.array([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]) if estimated else np.array([0.6])
    fit = fit_glm(y, x[retained], retained=retained, ar_grid=grid)
    values = Estimate({"r": np.array([1, 0])}).evaluate({"r": fit})
    rejection = np.mean(2 * t.sf(abs(values["t"]), values["dof"]) < 0.05)
    # Estimated AR inference is conditional, not exact. Its wider bound guards
    # against large regressions; the observed inflation is reported in methods.
    assert 0.03 < rejection < (0.08 if estimated else 0.07)


def test_ols_null_calibration():
    from scipy.stats import t

    rng = np.random.default_rng(433)
    n = 80
    x = np.column_stack((np.ones(n), rng.normal(size=n)))
    fit = fit_glm(rng.normal(size=(n, 2000)), x, retained=np.ones(n, bool), ar_grid=np.array([0.0]))
    result = Estimate({"r": np.array([0, 1])}).evaluate({"r": fit})
    rejected = np.mean(2 * t.sf(np.abs(result["t"]), result["dof"]) < 0.05)
    assert 0.03 < rejected < 0.07


@pytest.mark.parametrize("change", ["dataset", "meta-glm", "formula", "unknown-transform"])
def test_unsupported_statsmodels_fail_before_execution(change):
    model = load_model("langlocSN/main")
    if change == "dataset":
        model["Nodes"][-1]["Level"] = "Dataset"
    elif change == "meta-glm":
        model["Nodes"][-1]["Model"]["Type"] = "glm"
    elif change == "formula":
        model["Nodes"][0]["Model"]["Formula"] = "1 + trial_type"
    else:
        model["Nodes"][0]["Transformations"]["Instructions"][0]["Name"] = "MadeUp"
    with pytest.raises(ValueError):
        validate_model(model, task="langlocSN")


@pytest.mark.parametrize("option", ["HighPassFilterCutoffHz", "LowPassFilterCutoffHz"])
def test_statsmodels_cannot_enable_temporal_filtering(option):
    model = load_model("langlocSN/main")
    model["Nodes"][0]["Model"]["Options"] = {option: 0.1}
    with pytest.raises(ValueError, match="Unsupported Model fields"):
        validate_model(model, task="langlocSN")


@pytest.mark.parametrize("option", ["high_pass", "low_pass"])
def test_filter_configuration_is_removed_and_rejected(option):
    config = ConfigStore().load_configuration("contrasts", "main").values
    assert option not in config
    config[option] = None
    with pytest.raises(ValueError, match="does not support temporal filtering"):
        fit_design(
            load_model("langlocSN/main")["Nodes"][0], pd.DataFrame(), pd.DataFrame(), 1, config
        )


def test_contract_declares_unfiltered_fit():
    from nro.modules.contrasts.contract import contrasts_output_contract

    contract = contrasts_output_contract()
    assert contract["temporal_filtering"] == "none"
    assert contract["response_scaling"] == ("retained-frame-temporal-mean-percent-signal-change")


def test_zero_duration_hrf_events_have_tr_independent_unit_area():
    from nro.modules.contrasts.models import event_design

    node = {
        "Model": {
            "X": ["stimulus", 1],
            "HRF": {"Variables": ["stimulus"], "Model": "spm"},
        }
    }
    events = pd.DataFrame({"onset": [20.0], "duration": [0.0], "stimulus": [1.0]})
    peaks = []
    areas = []
    for tr in (0.5, 1.0, 2.0):
        confounds = pd.DataFrame(index=np.arange(int(80 / tr)))
        regressor = event_design(node, events, confounds, tr)["stimulus"].to_numpy()
        peaks.append(regressor.max())
        areas.append(regressor.sum() * tr)
    assert_allclose(peaks[0], peaks[1], rtol=0.04)
    assert_allclose(areas, [1.0, 1.0, 1.0], rtol=0.04)


def test_registration_publishes_through_the_store_manifest(tmp_path, monkeypatch):
    import contextlib

    import yaml

    from nro.definitions.migrations import validate_store_integrity
    from nro.definitions.repository import create_store, validate_store
    from nro.site import configuration as site

    store = create_store(tmp_path / "store")
    monkeypatch.setattr(site, "definition_write", lambda path: contextlib.nullcontext())
    monkeypatch.setattr(site, "require_definition_write", lambda path: None)
    source = tmp_path / "model.yml"
    source.write_text(yaml.safe_dump(load_task_model("langlocSN/main")))

    def register():
        return register_contrasts(
            "langlocSN/alternative",
            source,
            store=store,
            validate=lambda candidate: validate_store(candidate, published=store),
        )

    destination = register()
    assert destination == store / "contrasts/langlocSN/alternative.yml"
    validate_store_integrity(store)
    assert load_task_model("langlocSN/alternative", root=store / "contrasts") == load_task_model(
        "langlocSN/main"
    )
    with pytest.raises(FileExistsError):
        register()


def _synthetic_project(tmp_path, domain):
    root = tmp_path / "demo"
    rng = np.random.default_rng(19)
    for i in (1, 2):
        stem = f"sub-01_ses-01_task-langlocSN_run-{i:02}"
        raw = root / "sub-01/ses-01/func"
        functional = root / "derivatives/nro/func/main/sub-01/ses-01/func"
        raw.mkdir(parents=True, exist_ok=True)
        functional.mkdir(parents=True, exist_ok=True)
        nib.save(
            nib.Nifti1Image(np.ones((2, 2, 2, 120), np.float32), np.eye(4)),
            raw / f"{stem}_bold.nii.gz",
        )
        (raw / f"{stem}_bold.json").write_text('{"RepetitionTime": 1}')
        # Run 2 has S but no N.
        pd.DataFrame(
            {
                "onset": [5, 30, 60, 90],
                "duration": [5] * 4,
                "trial_type": ["S", "N", "S", "N"] if i == 1 else ["S"] * 4,
            }
        ).to_csv(raw / f"{stem}_events.tsv", sep="\t", index=False)
        pd.DataFrame(
            {
                "csf": rng.normal(size=120),
                "white_matter": rng.normal(size=120),
                "rot_x": rng.normal(size=120),
                "trans_x": rng.normal(size=120),
                "motion_outlier00": [1] + [0] * 119,
            }
        ).to_csv(functional / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        if domain == "volume":
            path = functional / f"{stem}_space-T1w_desc-preproc_bold.nii.gz"
            nib.save(
                nib.Nifti1Image(
                    rng.normal(size=(2, 2, 2, 120)).astype(np.float32) + 100, np.eye(4)
                ),
                path,
            )
            sidecar = path.with_name(path.name.removesuffix(".nii.gz") + ".json")
            sidecar.write_text(
                json.dumps(
                    {
                        "RepetitionTime": 1,
                        "Denoising": {
                            "applied": True,
                            "method": "ICA-AROMA",
                            "mode": "nonaggr",
                            "removed_noise_ic_indices": [i, i + 2],
                            "simultaneous_slice_artifact": {"score": i / 10},
                        },
                    }
                )
            )
        else:
            for hemi in ("L", "R"):
                path = functional / f"{stem}_space-fsnative_hemi-{hemi}_desc-preproc_bold.func.gii"
                nib.save(
                    nib.GiftiImage(
                        darrays=[
                            nib.gifti.GiftiDataArray(rng.normal(size=8).astype(np.float32))
                            for _ in range(120)
                        ]
                    ),
                    path,
                )
                path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "RepetitionTime": 1,
                            "Denoising": {
                                "applied": True,
                                "method": "ICA-AROMA",
                                "mode": "nonaggr",
                                "removed_noise_ic_indices": [i, i + 2],
                                "simultaneous_slice_artifact": {"score": i / 10},
                            },
                        }
                    )
                )
    return root


@pytest.mark.parametrize("domain,smoothing", [("volume", 0), ("volume", 2), ("surface", 0)])
def test_module_outputs_omissions_and_resumption(tmp_path, domain, smoothing):
    root = _synthetic_project(tmp_path, domain)
    config = ConfigStore().load_configuration("contrasts", "main").values
    config.update(noise_model="ols")
    model = load_task_model("langlocSN/main")
    kwargs = dict(
        runs=discover_raw_runs(root / "sub-01"),
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=model,
        config=config,
        space="T1w" if domain == "volume" else "fsnative",
        smoothing=smoothing,
        work_root=tmp_path / "work",
    )
    path = run_module(**kwargs)
    assert validate_completion(path)[0]
    document = read_public_json(path)
    input_denoising = document["input_denoising"]
    assert input_denoising["policy"] == {
        "applied": True,
        "method": "ICA-AROMA",
        "mode": "nonaggr",
    }
    assert {
        tuple(metadata["removed_noise_ic_indices"]) for metadata in input_denoising["runs"].values()
    } == {(1, 3), (2, 4)}
    assert any(
        o["contrast"] == "N" and o["reason"] == "missing_condition" for o in document["omissions"]
    )
    subject_root = path.parents[2]
    assert list(subject_root.glob("ses-01/task-langlocSN/node-run/*run-01_manifest.json"))
    run_two = next(
        subject_root.glob("ses-01/task-langlocSN/node-run/*run-02_stat-effect_*.dscalar.nii")
    )
    assert indexed_cifti_indices(run_two, "Contrast", "N") == ()
    session_t = next(subject_root.glob("ses-01/task-langlocSN/node-session/*stat-t_*.dscalar.nii"))
    subject_t = next(path.parents[1].glob("node-subject/*stat-t_*.dscalar.nii"))
    assert len(indexed_cifti_indices(session_t, "Contrast", "SvN")) == 1
    assert load_indexed_cifti_map(subject_t, "Contrast", "SvN").shape == (
        16 if domain == "surface" else 8,
    )
    before = path.stat().st_mtime_ns
    run_module(**kwargs)
    assert path.stat().st_mtime_ns == before
    missing = next(Path(p) for p in document["public_outputs"] if p.endswith(".svg"))
    missing.unlink()
    assert not validate_completion(path)[0]
    run_module(**kwargs)
    assert missing.exists()
    old_definition = json.loads(path.read_text())["definition_fingerprint"]
    config["minimum_temporal_rank"] = 100
    run_module(**kwargs)
    assert json.loads(path.read_text())["definition_fingerprint"] != old_definition


def test_contrast_only_edit_reuses_compact_run_fits(tmp_path, monkeypatch):
    from nro.modules.contrasts import module

    root = _synthetic_project(tmp_path, "volume")
    config = ConfigStore().load_configuration("contrasts", "main").values
    config["noise_model"] = "ols"
    model = load_task_model("langlocSN/main")
    kwargs = dict(
        runs=discover_raw_runs(root / "sub-01"),
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=model,
        config=config,
        space="T1w",
        smoothing=0,
        work_root=tmp_path / "work",
    )
    output = run_module(**kwargs)
    first = read_public_json(output)
    arrays = {
        Path(path): Path(path).stat().st_mtime_ns
        for fit in first["source_fits"].values()
        for path in fit["arrays"].values()
    }

    def unexpected_refit(*args, **kwargs):
        raise AssertionError("A contrast-only edit refitted the time series")

    monkeypatch.setattr(module, "fit_glm", unexpected_refit)
    model["contrasts"]["SplusN"] = {"S": 0.5, "N": 0.5}
    run_module(**kwargs)

    updated = read_public_json(output)
    assert any(record["name"] == "SplusN" for record in updated["records"])
    assert arrays == {path: path.stat().st_mtime_ns for path in arrays}


@pytest.mark.parametrize("domain,smoothing", [("volume", 0), ("volume", 2), ("surface", 0)])
def test_branch_contrasts_reads_mixed_owners(tmp_path, domain, smoothing):
    import shutil

    from nro.orchestration.branches import BranchPaths
    from nro.orchestration.execution_context import ExecutionContext, InputBinding

    root = _synthetic_project(tmp_path / "BIDS", domain)
    paths = BranchPaths("feature/glm", root.parent, tmp_path / "WORK", tmp_path / "NRO_DEV")
    dev = BranchPaths("dev", paths.bids, paths.work, paths.development)
    runs = discover_raw_runs(root / "sub-01")
    directory = root / "derivatives/nro/func/main/sub-01/ses-01/func"
    other = dev.output_project("demo") / "derivatives/nro/func/main/sub-01/ses-01/func"
    other.mkdir(parents=True)
    for path in directory.glob(runs[1].stem + "_*"):
        shutil.move(path, other / path.name)
    context = ExecutionContext(
        paths,
        "demo",
        "contrasts:test",
        (
            InputBinding("main", "func:1", 1, directory, directory, runs[0].stem),
            InputBinding("dev", "func:2", 1, directory, other, runs[1].stem),
        ),
    )
    before = {p: p.read_bytes() for folder in (directory, other) for p in folder.iterdir()}
    config = ConfigStore().load_configuration("contrasts", "main").values
    config["noise_model"] = "ols"
    output = run_module(
        runs=runs,
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=load_task_model("langlocSN/main"),
        config=config,
        space="T1w" if domain == "volume" else "fsnative",
        smoothing=smoothing,
        work_root=paths.work / "demo/derivatives/nro/contrasts/main",
        execution_context=context,
    )
    assert validate_completion(output)[0]
    context.require_output(output)
    for path in read_public_json(output)["public_outputs"]:
        context.require_output(Path(path))
    assert {p: p.read_bytes() for folder in (directory, other) for p in folder.iterdir()} == before


def test_all_censored_run_is_an_explicit_omission(tmp_path):
    root = _synthetic_project(tmp_path, "volume")
    config = ConfigStore().load_configuration("contrasts", "main").values
    for path in root.glob("derivatives/nro/func/main/sub-01/ses-01/func/*confounds_timeseries.tsv"):
        frame = pd.read_csv(path, sep="\t")
        frame["motion_outlier00"] = 1
        frame.to_csv(path, sep="\t", index=False)
    path = run_module(
        runs=discover_raw_runs(root / "sub-01"),
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=load_task_model("langlocSN/main"),
        config=config,
        space="T1w",
        smoothing=0,
        work_root=tmp_path / "work",
    )
    result = json.loads(path.read_text())
    assert validate_completion(path)[0]
    assert not result["records"]
    assert len(result["omissions"]) == 2
    assert all(
        record["reason"] == "unidentifiable_temporal_model" for record in result["omissions"]
    )


def test_run_groupby_and_inherited_events(tmp_path):
    from nro.engine.bids import resolve_bids_table
    from nro.modules.contrasts.models import validate_run_groups

    root = _synthetic_project(tmp_path, "volume")
    runs = discover_raw_runs(root / "sub-01")
    node = load_model("langlocSN/main")["Nodes"][0]
    node["GroupBy"] = ["subject", "task"]
    with pytest.raises(ValueError, match="uniquely identify"):
        validate_run_groups(runs, node, "01")
    shared = root / "task-langlocSN_events.tsv"
    shared.write_text("onset\tduration\n0\t1\n")
    local = resolve_bids_table(runs[0].path, suffix="events")
    assert local != shared
    local.unlink()
    assert resolve_bids_table(runs[0].path, suffix="events") == shared


def test_functional_inputs_use_canonical_preprocessed_output(tmp_path):
    from nro.modules.contrasts.module import functional_paths

    root = _synthetic_project(tmp_path, "volume")
    run = discover_raw_runs(root / "sub-01")[0]
    assert "desc-preproc_bold" in functional_paths(root, "main", run, "T1w")[0].name


def test_absent_named_dummy_contrast_is_recorded():
    from nro.modules.contrasts.estimation import run_records

    config = ConfigStore().load_configuration("contrasts", "main").values
    node = load_model("langlocSN/main")["Nodes"][0]
    node["Model"]["X"] = ["trial_type.N"]
    node.pop("Contrasts")
    node["DummyContrasts"] = {"Test": "t", "Contrasts": ["trial_type.N"]}
    events = pd.DataFrame({"onset": [1], "duration": [5], "trial_type": ["S"]})
    design = build_design(node, events, pd.DataFrame({"csf": np.zeros(90)}), 1, config)
    records, omissions = run_records(node, design.names, design, "run", {"subject": "01"})
    assert not records
    assert omissions[0]["contrast"] == "trial_type.N"
    assert omissions[0]["reason"] == "missing_condition"


def test_planner_targets_dependencies_runtime_and_purge_isolation(tmp_path):
    import yaml

    from nro.bin.purge import _work_item_paths
    from nro.orchestration.planner import build_subject_work_items
    from nro.orchestration.registry import Registry

    root = _synthetic_project(tmp_path / "bids", "volume")
    anatomy = root / "sub-01/anat/sub-01_T1w.nii.gz"
    anatomy.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.float32), np.eye(4)), anatomy)
    workflow = ConfigStore().resolve("main")
    registry = Registry.for_project("demo", bids_root=root.parent)
    registered = registry.register_workflow(workflow)
    specs = build_subject_work_items(
        project="demo",
        participant="01",
        module="contrasts",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=root.parent,
        spaces=("fsnative", "T1w"),
        smoothing_levels=(0, 2),
    )
    targets = [s for s in specs if s.module == "contrasts"]
    assert len(targets) == 4
    assert len({target.output_root for target in targets}) == 1
    assert {s.module for s in specs} == {"anat", "func", "contrasts"}
    assert all(len(s.dependencies) == 3 for s in targets)
    assert {(s.entities["space"], s.entities["smoothing"]) for s in targets} == {
        ("fsnative", "0"),
        ("fsnative", "2"),
        ("T1w", "0"),
        ("T1w", "2"),
    }
    target = targets[0]
    runtime = yaml.safe_load(target.runtime_config.read_text())
    assert "func_ica_aroma" not in runtime
    ids = registry.register_work_items(specs)
    row = next(row for row in registry.work_item_rows() if row["id"] == ids[target.key])
    output = target.expected_outputs[0]
    output.parent.mkdir(parents=True)
    output.write_text("{}")
    other = output.with_name(output.name.replace("model-main", "model-other"))
    other.write_text("{}")
    controlled, _ = _work_item_paths(row, registry=registry, work_root=tmp_path / "work")
    assert output in controlled
    assert other not in controlled


def test_bootstrap_discovers_existing_contrasts_without_demand(tmp_path):
    from nro.modules.contrasts.paths import artifact_root, work_item_prefix
    from nro.orchestration.discovery import register_existing_artifacts
    from nro.orchestration.registry import Registry

    root = _synthetic_project(tmp_path / "bids", "volume")
    anatomy = root / "sub-01/anat/sub-01_T1w.nii.gz"
    anatomy.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.float32), np.eye(4)), anatomy)
    registry = Registry.for_project("demo", bids_root=root.parent)
    registered = registry.register_workflow(ConfigStore().resolve("main"))
    directory = (
        artifact_root(root, registered.directories["contrasts"], "01") / "task-langlocSN/node-run"
    )
    directory.mkdir(parents=True)
    prefix = work_item_prefix("01", "langlocSN/main", "T1w", 0)
    (directory / f"{prefix}_partial.txt").write_text("partial artifact")
    register_existing_artifacts(registry, bids_root=root.parent, inventory={"demo": ("01",)})
    assert any(row["module"] == "contrasts" for row in registry.work_item_rows())
    with registry.connection() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 0


@pytest.fixture
def task_store(tmp_path, monkeypatch):
    import yaml

    from nro.modules.contrasts import task_models

    source = load_task_model("langlocSN/main")
    root = tmp_path / "configuration"
    monkeypatch.setattr(task_models, "definitions_roots", lambda: (root,))
    for task, variant, membership in (
        ("langlocSN", "main", ["main"]),
        ("langlocSN", "dev", ["dev", "experiment"]),
        ("other", "main", ["experiment"]),
        ("other", "unassigned", []),
    ):
        path = root / "contrasts" / task / f"{variant}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump({**source, "model_set": membership}))
    return root


def test_model_set_default_and_explicit_selection(task_store):
    from nro.modules.contrasts.task_models import select_models

    assert set(select_models()) == {"langlocSN/main"}
    assert set(select_models(models=("dev",))) == {"langlocSN/dev"}
    assert set(select_models(models=("main",))) == {"langlocSN/main", "other/main"}
    assert set(select_models(model_sets=("experiment",))) == {"langlocSN/dev", "other/main"}
    assert set(select_models(tasks=("langlocSN",), model_sets=("experiment",))) == {"langlocSN/dev"}
    assert not select_models(models=("dev",), model_sets=("main",))
    assert len(select_models(model_sets=())) == 4


def test_task_models_use_nearest_definition_in_inheritance_chain(task_store, tmp_path, monkeypatch):
    import yaml

    from nro.modules.contrasts import task_models

    child = tmp_path / "child"
    (child / "contrasts/langlocSN").mkdir(parents=True)
    inherited = task_models.load_task_model("langlocSN/main", task_store / "contrasts")
    (child / "contrasts/langlocSN/main.yml").write_text(
        yaml.safe_dump({**inherited, "description": "child"})
    )
    monkeypatch.setattr(
        task_models,
        "definitions_roots",
        lambda: (child, task_store),
    )

    assert task_models.load_task_model("langlocSN/main")["description"] == "child"
    assert "other/main" in task_models.select_models(model_sets=())


def test_shared_model_selectors_preserve_task_variant_pairs(task_store):
    from nro.bin.run import build_parser
    from nro.engine.cli import core_selection, matches_work_item_selectors

    selection = core_selection(
        build_parser().parse_args(
            [
                "-m",
                "contrasts",
                "--analysis",
                "langlocSN",
                "--task",
                "langlocSN",
                "--model-set",
                "experiment",
                "--run",
                "task=langlocSN,other",
                "-s",
                "T1w",
                "-S",
                "0",
            ]
        )
    )
    assert selection.runs == {"task": ("langlocSN",)}
    assert selection.analyses == ("langlocSN",)
    entities = {"task": "langlocSN", "model": "dev", "space": "T1w", "smoothing": "0"}
    assert matches_work_item_selectors(entities, selection.work_item_entities)
    assert not matches_work_item_selectors(
        {**entities, "model": "main"}, selection.work_item_entities
    )
    with pytest.raises(ValueError, match="disjoint"):
        core_selection(build_parser().parse_args(["--task", "other", "--run", "task=langlocSN"]))
    assert matches_work_item_selectors(entities, {"model": ("langlocSN/dev",)})


def test_model_membership_does_not_change_contract_or_configuration(task_store, tmp_path):
    import yaml

    from nro.modules.contrasts.task_models import model_contract, scientific_model
    from nro.orchestration.manifests import _current_contract, assess_registry
    from nro.orchestration.planner import build_subject_work_items
    from nro.orchestration.registry import Registry

    root = _synthetic_project(tmp_path / "bids", "volume")
    anatomy = root / "sub-01/anat/sub-01_T1w.nii.gz"
    anatomy.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.float32), np.eye(4)), anatomy)
    workflow = ConfigStore().resolve("main")
    assert not {"models", "task", "model_documents"}.intersection(
        workflow.configuration("contrasts").values
    )
    registry = Registry.for_project("demo", bids_root=root.parent)
    registered = registry.register_workflow(workflow)
    kwargs = dict(
        project="demo",
        participant="01",
        module="contrasts",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=root.parent,
        spaces=("T1w",),
        smoothing_levels=(0,),
        models=("main", "dev"),
    )
    specs = build_subject_work_items(**kwargs)
    targets = {s.entities["model"]: s for s in specs if s.module == "contrasts"}
    assert set(targets) == {"main", "dev"}
    ids = registry.register_work_items(specs)
    with registry.connection(write=True) as db:
        db.execute("UPDATE work_items SET artifact_state='fresh'")
    model = load_task_model("langlocSN/main")
    scientific = scientific_model(model)
    path = task_store / "contrasts/langlocSN/main.yml"
    path.write_text(
        yaml.safe_dump({**model, "model_set": ["experiment"], "description": "New description"})
    )
    assert model_contract(targets["main"].entities)["task_model"] == scientific
    updated = build_subject_work_items(**kwargs)
    assert [s.as_record() for s in specs] == [s.as_record() for s in updated]
    registry.register_work_items(updated)
    assert all(row["artifact_state"] == "fresh" for row in registry.work_item_rows())
    for spec in targets.values():
        assert not _current_contract(spec.as_record())[2]
        assert path not in spec.input_paths
    changed = load_task_model("langlocSN/main")
    changed["contrasts"]["SvN"]["S"] = 1
    path.write_text(yaml.safe_dump(changed))
    assert _current_contract(targets["main"].as_record())[2]
    assert not _current_contract(targets["dev"].as_record())[2]
    assert ConfigStore().resolve("main").fingerprint == workflow.fingerprint
    assess_registry(registry, projects=["demo"])
    row = next(r for r in registry.work_item_rows() if r["id"] == ids[targets["main"].key])
    command = json.loads(row["command_json"])
    snapshot = json.loads(command[command.index("--model-definition") + 1])
    assert snapshot == scientific_model(changed)


@pytest.mark.parametrize("edit", ["membership", "qualified", "defaults", "advanced", "execution"])
def test_equivalent_model_edit_does_not_rerun_completed_module(tmp_path, edit):
    root = _synthetic_project(tmp_path, "volume")
    config = ConfigStore().load_configuration("contrasts", "main").values
    config["noise_model"] = "ols"
    source = load_task_model("langlocSN/main")
    kwargs = dict(
        runs=discover_raw_runs(root / "sub-01"),
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=source,
        config=config,
        space="T1w",
        smoothing=0,
        work_root=tmp_path / "work",
    )
    output = run_module(**kwargs)
    before = {p: Path(p).stat().st_mtime_ns for p in read_public_json(output)["public_outputs"]}
    if edit == "membership":
        source["model_set"] = ["development"]
        source["description"] = "Edited without changing the analysis"
    elif edit == "qualified":
        source["contrasts"] = {
            name: {f"trial_type.{key}": value for key, value in weights.items()}
            for name, weights in source["contrasts"].items()
        }
    elif edit == "defaults":
        source.update(hrf="spm", hrf_overrides={})
    elif edit == "execution":
        config["spatial_block_size"] = 4
    else:
        from nro.modules.contrasts.task_models import scientific_model

        kwargs["model"] = scientific_model(source)
    run_module(**kwargs)
    assert before == {p: Path(p).stat().st_mtime_ns for p in before}
    compiled_path = next(
        Path(p) for p in before if p.endswith("_statsmodel.json") and "run-01" in p
    )
    compiled = json.loads(compiled_path.read_text())
    rules = compiled["Nodes"][0]["Model"]["Software"]["nro"]
    assert rules["outlier_columns"] == ["motion_outlier00"]
    assert "csf" in compiled["Nodes"][0]["Model"]["X"]
    assert not any("model_set" in json.dumps(d) for d in (compiled, json.loads(output.read_text())))


def test_configured_global_signal_is_a_contrasts_nuisance_regressor():
    config = dict(ConfigStore().load_configuration("contrasts", "main").values)
    assert "global_signal" not in config["confounds_regex"]
    config["confounds_regex"] = r"^(csf|global_signal)$"
    source = {
        "predictors": ["trial_type.*"],
        "transformations": [{"Name": "Factor", "Input": "trial_type"}],
        "contrasts": {"S": {"trial_type.S": 1}},
    }
    events = pd.DataFrame(
        {"onset": [5, 25, 45, 65], "duration": [5] * 4, "trial_type": ["S", "N", "S", "N"]}
    )
    rng = np.random.default_rng(0)
    confounds = pd.DataFrame({"csf": rng.normal(size=100), "global_signal": rng.normal(size=100)})

    model = compile_model(source, "task/main", config, sessions=False)
    design = build_design(model["Nodes"][0], events, confounds, 1, config)

    rules = design.metadata["StatsModelNode"]["Model"]["Software"]["nro"]
    assert rules["nuisance_columns"] == ["csf", "global_signal"]


def test_event_transforms_and_hrf_are_source_aware():
    config = ConfigStore().load_configuration("contrasts", "main").values
    source = {
        "predictors": ["trial_type.*", "modulator"],
        "hrf": "spm",
        "hrf_overrides": {"modulator": None},
        "transformations": [
            {"Name": "Factor", "Input": "trial_type"},
            {
                "Name": "Scale",
                "Input": "response",
                "Demean": True,
                "Rescale": False,
                "Groupby": ["trial_type"],
                "Output": "centered",
            },
            {"Name": "Product", "Input": ["trial_type.S", "centered"], "Output": "modulator"},
        ],
        "contrasts": {"S": {"trial_type.S": 1}, "modulation": {"modulator": 1}},
    }
    events = pd.DataFrame(
        {
            "onset": [5, 25, 45, 65],
            "duration": [5] * 4,
            "trial_type": ["S", "N", "S", "N"],
            "response": [1.0, 10.0, 3.0, 20.0],
        }
    )
    confounds = pd.DataFrame(
        {"csf": np.arange(100, dtype=float), "global_signal": np.arange(100, dtype=float)}
    )
    model = compile_model(source, "task/main", config, sessions=False)
    assert [n["Level"] for n in model["Nodes"]] == ["Run", "Subject"]
    design = build_design(model["Nodes"][0], events, confounds, 1, config)
    resolved = design.metadata["StatsModelNode"]
    from nro.modules.contrasts.models import event_design

    sampled = event_design(resolved, events, confounds, 1)
    assert_allclose(sampled["csf"], confounds["csf"])
    assert_allclose(sampled["modulator"].iloc[5:10], -1)
    assert sampled["trial_type.S"].iloc[10] != 0
    assert "global_signal" not in sampled
    assert design.metadata["PredictorSources"]["modulator"] == "events.tsv"
    assert design.metadata["PredictorSources"]["csf"] == "confounds.tsv"


@pytest.mark.parametrize(
    "field", ["confounds_regex", "models", "task", "levels", "noise_model", "Nodes"]
)
def test_model_yaml_rejects_wrong_ownership(field):
    from nro.modules.contrasts.task_models import validate_task_model

    with pytest.raises(ValueError, match="Unsupported contrasts definition"):
        validate_task_model({**load_task_model("langlocSN/main"), field: "anything"})


def test_advanced_blocks_are_validated_and_cannot_select_confounds():
    config = ConfigStore().load_configuration("contrasts", "main").values
    source = {
        "predictors": ["trial_type.*"],
        "statsmodels": {
            "Transformations": {
                "Transformer": "pybids-transforms-v1",
                "Instructions": [{"Name": "Factor", "Input": "trial_type"}],
            },
            "Contrasts": [
                {"Name": "S", "ConditionList": ["trial_type.S"], "Weights": [1], "Test": "t"}
            ],
        },
    }
    assert compile_model(source, "task/main", config)["Nodes"][0]["Contrasts"][0]["Name"] == "S"
    from nro.modules.contrasts.task_models import validate_task_model

    with pytest.raises(ValueError, match="not both"):
        validate_task_model({**source, "conditions": "trial_type"})
    source = {"predictors": ["csf"], "contrasts": {"csf": {"csf": 1}}}
    node = compile_model(source, "task/main", config)["Nodes"][0]
    events = pd.DataFrame({"onset": [0], "duration": [1], "trial_type": ["A"]})
    with pytest.raises(ValueError, match="does not match"):
        build_design(node, events, pd.DataFrame({"csf": np.ones(100)}), 1, config)


def test_exact_outliers_bypass_nuisance_rank_cap():
    config = ConfigStore().load_configuration("contrasts", "main").values
    config["minimum_temporal_rank"] = 1000
    model = load_model("langlocSN/main", config)
    events = pd.DataFrame({"onset": [0, 20], "duration": [2, 2], "trial_type": ["S", "N"]})
    confounds = pd.DataFrame(
        {"csf": np.arange(80, dtype=float), "motion_outlier00": [1] + [0] * 79}
    )
    design = build_design(model["Nodes"][0], events, confounds, 1, config)
    assert design.metadata["NuisancePCs"] == 0
    assert design.retained.sum() == 79
    assert "motion_outlier00" not in design.metadata["NuisanceCandidates"]


def test_compiled_contrasts_commute_when_all_conditions_share_runs():
    from types import SimpleNamespace

    from nro.modules.contrasts.estimation import evaluate_recipe, run_records

    model = load_model("langlocSN/main")
    fits = _fits()
    records = []
    for key in fits:
        run, _ = run_records(
            model["Nodes"][0],
            ["intercept", "trial_type.S", "trial_type.N", "other"],
            SimpleNamespace(is_estimable=lambda _: True),
            key,
            {"subject": "01"},
        )
        records.extend(run)
    pooled, omitted = meta_records(
        model["Nodes"][-1], records, model["Edges"][-1], weighting="equal"
    )
    assert not omitted
    result = evaluate_recipe(
        next(r["recipe"] for r in pooled if r["name"] == "SvN"), fits
    ).evaluate(fits)
    per_run = [evaluate_recipe(r["recipe"], fits) for r in records if r["name"] == "SvN"]
    expected = aggregate(per_run, fits, weighting="equal").evaluate(fits)
    for statistic in result:
        assert_allclose(result[statistic], expected[statistic], rtol=1e-12)


def test_disjoint_conditions_produce_subject_contrast_but_no_run_contrasts(tmp_path):
    root = _synthetic_project(tmp_path, "volume")
    config = ConfigStore().load_configuration("contrasts", "main").values
    config["noise_model"] = "ols"
    for index, path in enumerate(sorted(root.glob("sub-01/ses-01/func/*events.tsv"))):
        events = pd.read_csv(path, sep="\t")
        events["trial_type"] = "S" if index == 0 else "N"
        events.to_csv(path, sep="\t", index=False)
    model = load_task_model("langlocSN/main")
    model["contrasts"] = {"SvN": {"S": 0.5, "N": -0.5}}
    output = run_module(
        runs=discover_raw_runs(root / "sub-01"),
        participant="01",
        project_root=root,
        func_id="main",
        anat_id="main",
        config_id="main",
        model_id="langlocSN/main",
        model=model,
        config=config,
        space="T1w",
        smoothing=0,
        work_root=tmp_path / "work",
    )
    result = json.loads(output.read_text())
    assert not list(output.parents[2].glob("ses-*/task-langlocSN/node-run/*stat-t_*.dscalar.nii"))
    subject_t = next(output.parents[1].glob("node-subject/*stat-t_*.dscalar.nii"))
    assert indexed_cifti_indices(subject_t, "Contrast", "SvN") == (0,)
    assert not list(output.parents[2].rglob("*contrast-nroEffect*"))
    assert sum(o["contrast"] == "SvN" for o in result["omissions"]) == 2


def test_public_adoption_checks_scientific_model_not_set(tmp_path):
    from nro.modules.contrasts.contract import contrasts_output_contract
    from nro.modules.contrasts.task_models import scientific_model
    from nro.orchestration.manifests import (
        _public_derivative_completion,
        _PublicDerivativeContractMismatch,
    )

    source = load_task_model("langlocSN/main")
    scientific = scientific_model(source)
    path = tmp_path / "test_manifest.json"
    path.write_text(
        json.dumps(
            {
                "complete": True,
                "task_model": source,
                "output_metadata_contract": contrasts_output_contract(),
                "public_outputs": [],
            }
        )
    )
    row = {
        "module": "contrasts",
        "output_root": str(tmp_path),
        "expected_outputs_json": json.dumps([str(path)]),
        "artifact_contract_json": json.dumps({"processing": {"task_model": scientific}}),
    }
    assert _public_derivative_completion(row)[0] is not None
    source["model_set"] = ["development"]
    row["artifact_contract_json"] = json.dumps(
        {"processing": {"task_model": scientific_model(source)}}
    )
    assert _public_derivative_completion(row)[0] is not None
    source["contrasts"]["SvN"]["S"] = 1
    row["artifact_contract_json"] = json.dumps(
        {"processing": {"task_model": scientific_model(source)}}
    )
    with pytest.raises(_PublicDerivativeContractMismatch, match="contrasts definition differs"):
        _public_derivative_completion(row)


def test_invalid_unselected_development_model_does_not_block_main(task_store):
    import yaml

    from nro.modules.contrasts.task_models import select_models

    path = task_store / "contrasts/langlocSN/dev.yml"
    path.write_text(yaml.safe_dump({"model_set": "dev", "not_implemented_yet": True}))
    assert set(select_models()) == {"langlocSN/main"}
    with pytest.raises(ValueError, match="Unsupported contrasts definition"):
        select_models(model_sets=("dev",))


def test_reference_levels_and_constant_group_handling():
    from nro.modules.contrasts.transforms import event_variables

    events = pd.DataFrame({"trial_type": ["A", "B", "A"], "x": [2.0, 2.0, 2.0]})
    transformed, _, _ = event_variables(
        events,
        {
            "Instructions": [
                {
                    "Name": "Factor",
                    "Input": "trial_type",
                    "Constraint": "drop_one",
                    "RefLevel": "A",
                },
                {"Name": "Demean", "Input": "x"},
            ]
        },
    )
    assert "trial_type.A" not in transformed
    assert_allclose(transformed["trial_type.B"], [0, 1, 0])
    assert_allclose(transformed["x"], 0)
    with pytest.raises(ValueError, match="constant"):
        event_variables(events, {"Instructions": [{"Name": "Scale", "Input": "x"}]})
    with pytest.raises(ValueError, match="explicit RefLevel"):
        event_variables(
            events,
            {"Instructions": [{"Name": "Factor", "Input": "trial_type", "Constraint": "drop_one"}]},
        )


def test_rename_maps_and_collapses_event_variables():
    from nro.modules.contrasts.models import event_design
    from nro.modules.contrasts.transforms import canonical_transform, event_variables

    factor = {"Name": "Factor", "Input": "trial_type"}
    rename = {
        "Name": "Rename",
        "Input": ["trial_type.S", "trial_type.N", "trial_type.NW"],
        "Output": ["S", "N", "N"],
    }
    events = pd.DataFrame({"trial_type": ["S", "NW", "S", "W"]})
    sparse, absent, _ = event_variables(events, {"Instructions": [factor, rename]})
    assert set(sparse) == {"S", "N", "trial_type.W"}
    assert_allclose(sparse["S"], [1, 0, 1, 0])
    assert_allclose(sparse["N"], [0, 1, 0, 0])
    assert absent.allows("N") and absent.allows("trial_type.J") and not absent.allows("Nx")

    both = pd.DataFrame({"trial_type": ["N", "NW", "S"]})
    sparse, _, _ = event_variables(both, {"Instructions": [factor, rename]})
    assert_allclose(sparse["N"], [1, 1, 0])

    # A renamed output that this run lacks behaves like an absent factor level.
    missing = {"Name": "Rename", "Input": ["trial_type.J"], "Output": ["J"]}
    node = {
        "Transformations": {"Instructions": [factor, missing]},
        "Model": {"X": ["J", "trial_type.S", 1]},
    }
    timed = pd.DataFrame({"onset": [0.0, 4.0], "duration": [2.0, 2.0], "trial_type": ["S", "W"]})
    design = event_design(node, timed, pd.DataFrame(index=np.arange(10)), 1.0)
    assert list(design) == ["trial_type.S", "intercept"]

    assert canonical_transform({"Name": "Rename", "Input": "a", "Output": "b"}) == {
        "Name": "Rename",
        "Input": ["a"],
        "Output": ["b"],
    }
    numeric = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})

    def rename(inputs, outputs):
        instruction = {"Name": "Rename", "Input": inputs, "Output": outputs}
        return event_variables(numeric, {"Instructions": [instruction]})[0]

    with pytest.raises(ValueError, match="one Output name for each Input"):
        rename(["x", "y"], "z")
    with pytest.raises(ValueError, match="distinct exact variable names"):
        rename(["x*"], ["z"])
    with pytest.raises(ValueError, match="output already exists: y"):
        rename(["x"], ["y"])
    with pytest.raises(ValueError, match="does not match an event variable: q"):
        rename(["q"], ["z"])
    swapped = rename(["x", "y"], ["y", "x"])
    assert_allclose(swapped["y"], [1, 2])
    assert_allclose(swapped["x"], [3, 4])


def test_replace_merges_categories_before_factor():
    from nro.modules.contrasts.models import event_design
    from nro.modules.contrasts.transforms import canonical_transform, event_variables

    mapping = {f"S_{i}": "S" for i in range(1, 9)} | {"NW": "N"}
    mapping |= {f"N_{i}": "N" for i in range(1, 9)}
    replace = {"Name": "Replace", "Input": "trial_type", "Replace": mapping}
    factor = {"Name": "Factor", "Input": "trial_type"}
    blocks = pd.DataFrame({"trial_type": ["S_1", "N_1", "S_2", "N_2", "W"]})
    sparse, absent, _ = event_variables(blocks, {"Instructions": [replace, factor]})
    assert set(sparse) == {"trial_type.S", "trial_type.N", "trial_type.W"}
    assert_allclose(sparse["trial_type.S"], [1, 0, 1, 0, 0])
    assert_allclose(sparse["trial_type.N"], [0, 1, 0, 1, 0])
    # Mapping keys that a run lacks change nothing.
    plain = pd.DataFrame({"trial_type": ["S", "NW", None]})
    sparse, _, _ = event_variables(plain, {"Instructions": [replace, factor]})
    assert set(sparse) == {"trial_type.S", "trial_type.N"}
    assert_allclose(sparse["trial_type.N"], [0, 1, 0])

    # The design matches the equivalent repeated-output Rename.
    rename = {
        "Name": "Rename",
        "Input": [f"trial_type.{k}" for k in mapping],
        "Output": list(mapping.values()),
    }
    timed = blocks.assign(onset=[0.0, 10.0, 20.0, 30.0, 40.0], duration=4.0)
    frames = pd.DataFrame(index=np.arange(30))
    replaced = event_design(
        {
            "Transformations": {"Instructions": [replace, factor]},
            "Model": {"X": ["trial_type.S", "trial_type.N", 1]},
        },
        timed,
        frames,
        2.0,
    )
    renamed = event_design(
        {"Transformations": {"Instructions": [factor, rename]}, "Model": {"X": ["S", "N", 1]}},
        timed,
        frames,
        2.0,
    )
    assert_allclose(replaced.to_numpy(), renamed.to_numpy())

    # Replacement is simultaneous, so swapped labels do not chain.
    swap = {"Name": "Replace", "Input": "trial_type", "Replace": {"A": "B", "B": "A"}}
    sparse, _, _ = event_variables(
        pd.DataFrame({"trial_type": ["A", "B", "B"]}), {"Instructions": [swap, factor]}
    )
    assert_allclose(sparse["trial_type.A"], [0, 1, 1])

    numeric = pd.DataFrame({"code": [1, 2, 3], "label": ["a", "b", "c"]})
    recode = {"Name": "Replace", "Input": "code", "Replace": {1: 10, 3: 30.5}}
    sparse, _, _ = event_variables(numeric, {"Instructions": [recode]})
    assert_allclose(sparse["code"], [10, 2, 30.5])

    assert canonical_transform(
        {"Name": "Replace", "Input": "trial_type", "Replace": {"b": "x", "a": "x"}}
    ) == canonical_transform(
        {
            "Name": "Replace",
            "Input": ["trial_type"],
            "Replace": {"a": "x", "b": "x"},
            "Attribute": "value",
        }
    )

    def run(instructions, events=numeric):
        return event_variables(events, {"Instructions": instructions})

    with pytest.raises(ValueError, match="Replace must precede Factor of trial_type"):
        run([factor, replace], blocks)
    with pytest.raises(ValueError, match="only Attribute: value"):
        run([{**recode, "Attribute": "onset"}])
    with pytest.raises(ValueError, match="Missing event column for Replace: q"):
        run([{**recode, "Input": "q"}])
    with pytest.raises(ValueError, match="distinct exact column names"):
        run([{**recode, "Input": "co*"}])
    with pytest.raises(ValueError, match="nonempty mapping"):
        run([{**recode, "Replace": {}}])
    with pytest.raises(ValueError, match="nonempty strings or finite numbers"):
        run([{**recode, "Replace": {1: True}}])
    with pytest.raises(ValueError, match="column code must be numbers"):
        run([{**recode, "Replace": {1: "one"}}])
    with pytest.raises(ValueError, match="column label must be strings"):
        run([{**recode, "Input": "label", "Replace": {1: "one"}}])
    convolve = {"Name": "Convolve", "Input": "code"}
    with pytest.raises(ValueError, match="precede convolution"):
        run([convolve, recode])


def test_node_prefixes_keep_the_task_only_for_multi_task_models(tmp_path: Path) -> None:
    prefix = "sub-01_task-taskB_model-main_smoothing-2_space-fsnative"
    node = {"Name": "run", "Level": "Run"}
    stem = "sub-01_ses-1_task-taskB_run-01_bold"

    single = node_prefix(tmp_path, prefix, node, run_stem=stem)
    pooled = node_prefix(tmp_path, prefix, node, run_stem=stem, pooled_tasks=True)
    other = node_prefix(
        tmp_path, prefix, node, run_stem=stem.replace("taskB", "taskA"), pooled_tasks=True
    )

    assert single.name == f"{prefix}_node-run_ses-1_run-01"
    assert pooled.name == f"{prefix}_node-run_ses-1_task-taskB_run-01"
    assert other.name == f"{prefix}_node-run_ses-1_task-taskA_run-01"
    assert single.parent == pooled.parent == other.parent == tmp_path / "ses-1/task-taskB/node-run"


def test_missing_predictor_values_are_refused() -> None:
    from nro.modules.contrasts.models import event_design

    node = {
        "Model": {
            "X": ["pause", 1],
            "HRF": {"Variables": ["pause"], "Model": "spm"},
        }
    }
    events = pd.DataFrame(
        {"onset": [2.0, 4.0, 6.0], "duration": [0.0] * 3, "pause": [0.2, np.nan, 0.1]}
    )
    confounds = pd.DataFrame(index=np.arange(20))
    with pytest.raises(ValueError, match="pause has 1 missing or non-finite values"):
        event_design(node, events, confounds, 2.0)

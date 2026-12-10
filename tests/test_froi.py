import math

import numpy as np
import pytest

from nro.engine.linear_estimates import (
    RunFit,
    evaluate_maps,
    recipe_runs,
    restrict_recipe,
)
from nro.modules.froi.definitions import (
    parse_source,
    scientific_definition,
    select_definitions,
    validate_definition,
)
from nro.modules.froi.folds import FoldError, evaluate_subset, plan_folds
from nro.modules.froi.group import group_statistics
from nro.modules.froi.inference import adjust_p, t_to_p, t_to_z
from nro.modules.froi.selection import (
    location_weights,
    select_locations,
    selection_score,
    weighted_mean,
)

MINIMAL = {
    "select": {"source": "contrast:language/main:S-N", "criterion": {"top_percent": 10}},
    "evaluate": ["contrast:language/main:S", "contrast:language/main:N"],
}


def test_definition_defaults_are_filled_in() -> None:
    definition = validate_definition(MINIMAL)

    assert definition["parcels"] is None
    assert definition["select"] == {
        "source": "contrast:language/main:S-N",
        "statistic": "t",
        "sign": "positive",
        "criterion": {"top_percent": 10.0},
        "crossvalidate": "auto",
    }
    assert definition["weighting"] == "binary"
    assert definition["correction"] == "fdr"
    assert definition["subjects"] == {"include": "all"}
    assert [e["label"] for e in definition["evaluate"]] == ["S", "N"]
    assert all(e["statistic"] == "effect" for e in definition["evaluate"])


def test_scientific_definition_ignores_set_membership_and_description() -> None:
    labeled = {**MINIMAL, "froi_set": ["main", "pilot"], "description": "language fROIs"}

    assert scientific_definition(labeled) == scientific_definition(MINIMAL)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"select": {"source": "network:network005", "criterion": {"top_count": 5}}}, "heuristic"),
        ({"select": {"source": "network:lana", "criterion": {"p": 0.001}}}, "contrast source"),
        ({"select": {"source": "contrast:language/main:S-N", "criterion": {}}}, "exactly one"),
        (
            {"select": {**MINIMAL["select"], "statistic": "effect", "criterion": {"p": 0.05}}},
            "t or z",
        ),
        ({"evaluate": ["contrast:language/main:S", "contrast:other/main:S"]}, "unique"),
        ({"compare": ["S - X"]}, "two different"),
        (
            {
                "select": {"source": "network:lana", "criterion": {"top_percent": 10}},
                "evaluate": ["network:lana"],
            },
            "cannot be both",
        ),
        ({"weighting": "soft"}, "weighting"),
        ({"unknown": 1}, "Unsupported"),
    ],
)
def test_invalid_definitions_are_rejected(change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_definition({**MINIMAL, **change})


def test_sources_round_trip_and_name_their_module() -> None:
    contrast = parse_source("contrast:language/main:S-N@session")
    network = parse_source("network:lana")

    assert (contrast.module, contrast.model, contrast.contrast, contrast.node) == (
        "contrasts",
        "language/main",
        "S-N",
        "session",
    )
    assert parse_source(contrast.text) == contrast
    assert (network.module, network.label, network.text) == ("networks", "lana", "network:lana")


def test_definition_selection_uses_main_set_and_shadowing(tmp_path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    (first / "language").mkdir(parents=True)
    (second / "language").mkdir(parents=True)
    (first / "language" / "main.yml").write_text(
        "froi_set: pilot\nselect: {source: 'contrast:language/main:S-N', criterion: {top_count: 5}}\n"
        "evaluate: ['contrast:language/main:S']\n"
    )
    (second / "language" / "main.yml").write_text(
        "froi_set: main\nselect: {source: 'contrast:language/main:S-N', criterion: {top_count: 9}}\n"
        "evaluate: ['contrast:language/main:S']\n"
    )

    assert select_definitions(root=second).keys() == {"language/main"}
    assert select_definitions(root=first) == {}
    assert select_definitions(root=first, froi_sets=("pilot",)).keys() == {"language/main"}


def test_p_adjustments_match_known_values() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])

    np.testing.assert_allclose(adjust_p(p, "fdr")[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    np.testing.assert_allclose(adjust_p(p, "holm")[:4], [0.04, 0.09, 0.09, 0.2])
    np.testing.assert_allclose(adjust_p(p, "bonferroni")[:4], [0.04, 0.16, 0.12, 0.8])
    assert all(math.isnan(adjust_p(p, method)[4]) for method in ("fdr", "holm", "none"))


def test_t_conversions_follow_the_requested_tail() -> None:
    t = np.array([2.0, -2.0, 60.0, np.nan])
    dof = np.array([1e6, 1e6, 20.0, 20.0])

    z = t_to_z(t, dof)
    np.testing.assert_allclose(z[:2], [2.0, -2.0], atol=1e-4)
    assert np.isfinite(z[2]) and z[2] > 8
    assert math.isnan(z[3])
    p = t_to_p(t[:2], dof[:2], "positive")
    np.testing.assert_allclose(p, [0.02275, 0.97725], atol=1e-4)
    np.testing.assert_allclose(t_to_p(t[:2], dof[:2], "absolute"), [0.0455, 0.0455], atol=1e-4)


def test_top_percent_selection_stays_inside_the_region() -> None:
    score = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 9.0, np.nan, 0.0, -1.0, 6.0])
    region = np.array([True] * 5 + [False] + [True] * 4)

    selected = select_locations(score, region, {"top_percent": 25})

    assert np.flatnonzero(selected).tolist() == [0, 9]
    assert np.flatnonzero(select_locations(score, region, {"top_count": 1})).tolist() == [9]
    assert np.flatnonzero(
        select_locations(score, region, {"threshold": {"value": 3.5}})
    ).tolist() == [0, 1, 9]


def test_p_criterion_corrects_within_the_region() -> None:
    t = np.array([10.0, 3.0, 0.0, 10.0])
    maps = {"t": t, "dof": np.full(4, 100.0)}
    region = np.array([True, True, True, False])

    uncorrected = select_locations(
        t, region, {"p": {"value": 0.005, "correction": "none"}}, maps=maps
    )
    corrected = select_locations(
        t, region, {"p": {"value": 0.001, "correction": "bonferroni"}}, maps=maps
    )

    assert uncorrected.tolist() == [True, True, False, False]
    assert corrected.tolist() == [True, False, False, False]


def test_weighting_and_regional_means() -> None:
    score = selection_score({"effect": np.array([2.0, -1.0, 4.0])}, "effect", "negative")
    selected = np.array([True, True, False])
    values = np.array([1.0, 3.0, 100.0])

    assert score.tolist() == [-2.0, 1.0, -4.0]
    assert weighted_mean(values, location_weights(selected, score, "binary")) == (2.0, 2)
    assert weighted_mean(values, location_weights(selected, score, "continuous")) == (3.0, 1)
    assert math.isnan(weighted_mean(values, np.zeros(3))[0])


def _write_fit(tmp_path, key: str, beta: np.ndarray) -> dict:
    fit = RunFit(
        beta=beta,
        residual_variance=np.ones(beta.shape[1]),
        groups=np.zeros(beta.shape[1], dtype=int),
        covariance=np.eye(beta.shape[0])[None],
        dof=50.0,
        ar_coefficients=np.zeros(1),
    )
    paths = {}
    for name in ("beta", "residual_variance", "groups", "covariance", "ar_coefficients"):
        path = tmp_path / f"{key}_{name}.npy"
        np.save(path, getattr(fit, name))
        paths[name] = str(path)
    return {"arrays": paths, "dof": fit.dof}


def _subject_recipe(runs: list[str]) -> dict:
    """Mirror a contrasts subject recipe: pool each condition, then subtract."""

    def pooled(column: int) -> dict:
        weights = [1.0 if index == column else 0.0 for index in range(2)]
        return {
            "kind": "equal",
            "inputs": [{"kind": "run", "run": run, "weights": weights} for run in runs],
        }

    return {"kind": "linear", "inputs": [pooled(0), pooled(1)], "weights": [1.0, -1.0]}


def test_restricted_recipe_matches_a_summary_built_from_fewer_runs(tmp_path) -> None:
    rng = np.random.default_rng(0)
    sources = {key: _write_fit(tmp_path, key, rng.normal(size=(2, 7))) for key in "abc"}
    full = _subject_recipe(["a", "b", "c"])

    restricted = restrict_recipe(full, frozenset({"a", "c"}))

    assert recipe_runs(restricted) == {"a", "c"}
    expected = evaluate_maps(_subject_recipe(["a", "c"]), sources, block_size=3)
    actual = evaluate_subset(full, sources, frozenset({"a", "c"}), block_size=4)
    for name in ("effect", "variance", "t", "dof"):
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-6)
    assert evaluate_subset(full, sources, frozenset({"z"}), block_size=4) is None


def test_folds_hold_out_shared_runs() -> None:
    selection = frozenset({"r1", "r2", "r3"})

    folds = plan_folds(selection, [selection], "auto")

    assert [fold.held_out for fold in folds] == ["r1", "r2", "r3"]
    assert folds[0].selection_runs == {"r2", "r3"}
    assert folds[0].evaluation_runs(selection) == {"r1"}
    assert folds[0].evaluation_runs(frozenset({"x1"})) == {"x1"}
    independent = plan_folds(selection, [frozenset({"x1"})], "auto")
    assert [fold.held_out for fold in independent] == [None]
    assert plan_folds(selection, [selection], "none")[0].evaluation_runs(selection) == selection
    with pytest.raises(FoldError):
        plan_folds(frozenset({"r1"}), [frozenset({"r1"})], "auto")


def test_group_statistics_test_each_parcel_and_comparison() -> None:
    rows = [
        {"participant": p, "parcel": parcel, "evaluation": label, "value": value}
        for p, s, n in (("01", 2.0, 1.0), ("02", 3.0, 1.5), ("03", 4.0, 0.5))
        for parcel in ("IFG", "MTG")
        for label, value in (("S", s), ("N", n if parcel == "IFG" else math.nan))
    ]

    result = group_statistics(rows, [{"name": "S-N", "first": "S", "second": "N"}], "fdr")

    by_key = {(r["parcel"], r["test"]): r for r in result}
    assert by_key[("IFG", "S")]["mean"] == pytest.approx(3.0)
    assert by_key[("IFG", "S")]["dof"] == 2
    assert by_key[("IFG", "S-N")]["mean"] == pytest.approx(2.0)
    assert by_key[("MTG", "N")]["n"] == 0
    assert by_key[("MTG", "S-N")]["n"] == 0
    s_family = [by_key[("IFG", "S")], by_key[("MTG", "S")]]
    assert s_family[0]["p_corrected"] == pytest.approx(s_family[0]["p"])
    assert all(row["correction"] == "fdr" for row in result)


def _planning_fixture(tmp_path, monkeypatch):
    import shutil

    import yaml

    from nro.definitions.migrations import refresh_manifest
    from nro.definitions.store import ConfigStore
    from nro.modules.contrasts import task_models
    from nro.modules.froi import definitions as froi_definitions
    from nro.orchestration.registry import Registry

    def write(path, content="x"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    bids = tmp_path / "bids"
    subject = bids / "demo" / "sub-01"
    write(subject / "anat/sub-01_T1w.nii.gz")
    for task in ("rest", "language"):
        write(subject / f"func/sub-01_task-{task}_run-1_bold.nii.gz")
        write(subject / f"func/sub-01_task-{task}_run-1_bold.json", "{}")
    write(subject / "func/sub-01_task-language_run-1_events.tsv", "onset\tduration\ttrial_type\n")
    definitions = tmp_path / "definitions"
    shutil.copytree(ConfigStore().root, definitions)
    write(
        definitions / "configs/dynconn/rest_dynconn.yml",
        yaml.safe_dump({"input_filter": {"task": "rest"}}),
    )
    write(definitions / "workflows/rest_workflow.yml", yaml.safe_dump({"dynconn": "rest"}))
    refresh_manifest(definitions)
    models = tmp_path / "store"
    write(
        models / "contrasts/language/main.yml",
        yaml.safe_dump(
            {
                "model_set": "main",
                "conditions": "trial_type",
                "contrasts": {"S": {"trial_type.S": 1}, "N": {"trial_type.N": 1}},
            }
        ),
    )
    write(
        models / "froi/language/main.yml",
        yaml.safe_dump(
            {
                "froi_set": "main",
                "select": {"source": "network:lana", "criterion": {"top_percent": 10}},
                "evaluate": ["contrast:language/main:S", "contrast:language/main:N"],
            }
        ),
    )
    monkeypatch.setattr(task_models, "definitions_roots", lambda: (models,))
    monkeypatch.setattr(froi_definitions, "definitions_roots", lambda: (models,))
    workflow = ConfigStore(definitions).resolve("rest")
    registry = Registry.for_project("demo", bids_root=bids)
    return bids, workflow, registry, registry.register_workflow(workflow)


def test_froi_plans_upstreams_as_their_own_requests_would(tmp_path, monkeypatch) -> None:
    from nro.orchestration.planner import build_subject_work_items

    bids, workflow, registry, registered = _planning_fixture(tmp_path, monkeypatch)

    def plan(module, **selection):
        return build_subject_work_items(
            project="demo",
            participant="01",
            module=module,
            workflow=workflow,
            registered=registered,
            registry=registry,
            bids_root=bids,
            spaces=("fsnative",),
            smoothing_levels=(2,),
            **selection,
        )

    froi = plan("froi")
    contrasts = plan("contrasts", models=("language/main",))
    networks = plan("networks")

    def by_module(items, module):
        return {item.key: item.work_item_contract for item in items if item.module == module}

    (item,) = [item for item in froi if item.module == "froi"]
    assert item.entities == {"froi": "language/main", "space": "fsnative", "smoothing": "2"}
    assert by_module(froi, "contrasts") == by_module(contrasts, "contrasts")
    assert by_module(froi, "networks") == by_module(networks, "networks")
    assert by_module(froi, "dynconn") == by_module(networks, "dynconn")
    assert set(item.dependencies) == {
        *by_module(contrasts, "contrasts"),
        *by_module(networks, "networks"),
        *(i.key for i in froi if i.module == "anat"),
    }
    assert item.work_item_contract["processing"]["froi_definition"]["select"]["source"] == (
        "network:lana"
    )
    assert registered.lineage_fingerprints["froi"] not in {
        registered.lineage_fingerprints["contrasts"],
        registered.lineage_fingerprints["networks"],
    }


def test_froi_request_ends_in_one_dataset_item_over_its_participants(tmp_path, monkeypatch) -> None:
    import shutil

    from nro.orchestration.planner import Planner

    bids, workflow, registry, registered = _planning_fixture(tmp_path, monkeypatch)
    shutil.copytree(bids / "demo/sub-01", bids / "demo/sub-02")
    for path in sorted((bids / "demo/sub-02").rglob("sub-01_*")):
        path.rename(path.with_name(path.name.replace("sub-01", "sub-02")))

    result = Planner(registry, bids_root=bids).plan(
        projects=("demo",),
        requested_participants=(),
        modules=("froi",),
        workflows={"rest": workflow},
        registered_workflows={"rest": registered},
        selectors=None,
        spaces=("fsnative",),
        smoothing_levels=(2,),
        memory_gb=32,
        max_memory_gb=256,
    )

    (request,) = result.requests
    (terminal,) = request.terminal_keys
    dataset = result.work_items[terminal]
    subjects = [item for item in request.work_items if item.module == "froi" and item.participant]
    assert dataset.is_project_scope and dataset.participant == ""
    assert dataset.entities["node"] == "dataset"
    assert set(dataset.dependencies) == {item.key for item in subjects}
    assert dataset.work_item_contract["processing"]["participants"] == ["01", "02"]
    assert request.participants == ("01", "02")
    assert dataset.output_root.parts[-2:] == ("froi-languageMain", "node-dataset")


def _publish_contrasts(root, participant: str, seed: int):
    """Write a contrasts completion and node-subject manifest over three runs."""
    import json

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    runs = [f"sub-{participant}_task-language_run-{i}" for i in (1, 2, 3)]
    fits = {run: _write_fit(root, run, rng.normal(size=(2, 10)) + [[2.0], [0.5]]) for run in runs}

    def pooled(column: int) -> dict:
        weights = [1.0 if index == column else 0.0 for index in range(2)]
        return {
            "kind": "equal",
            "inputs": [{"kind": "run", "run": r, "weights": weights} for r in runs],
        }

    records = [
        {"name": "S", "recipe": pooled(0)},
        {"name": "N", "recipe": pooled(1)},
        {
            "name": "SvN",
            "recipe": {"kind": "linear", "inputs": [pooled(0), pooled(1)], "weights": [1.0, -1.0]},
        },
    ]
    node = root / "task-language" / "node-subject" / f"sub-{participant}_node-subject_manifest.json"
    node.parent.mkdir(parents=True)
    node.write_text(
        json.dumps(
            {
                "records": records,
                "omissions": [],
                "source_fits": fits,
                "geometry": {"domain": "surface", "counts": [5, 5]},
            }
        )
    )
    completion = root / "task-language" / "node-run" / "completion_manifest.json"
    completion.parent.mkdir(parents=True)
    completion.write_text(json.dumps({"public_outputs": [str(node)]}))
    return completion, fits, records


def _publish_networks(path, values: np.ndarray):
    import nibabel as nib

    from nro.engine.cifti import write_indexed_cifti_sidecar
    from nro.modules.froi.layout import Layout, write_maps

    write_maps(path, ["Network 1"], [values], Layout("surface", counts=(5, 5)))
    assert isinstance(nib.load(str(path)).header.get_axis(0), nib.cifti2.ScalarAxis)
    write_indexed_cifti_sidecar(
        path,
        [{"Name": "Network 1", "Network": 1, "Labels": ["network001", "lana001"]}],
        lookup_fields=("Network", "Labels", "Name"),
    )


def test_participant_values_cross_validate_with_held_out_runs(tmp_path) -> None:
    from nro.modules.froi.compute import AVERAGE_FOLD, Inputs, participant_values

    completion, fits, records = _publish_contrasts(tmp_path, "01", seed=1)
    definition = validate_definition(
        {
            "select": {"source": "contrast:language/main:SvN", "criterion": {"top_count": 3}},
            "evaluate": ["contrast:language/main:S", "contrast:language/main:N"],
        }
    )

    rows, weights, layout = participant_values(
        definition, "01", Inputs(contrasts={"language/main": completion}), block_size=4
    )

    runs = sorted(fits)
    assert [row["fold"] for row in rows if row["evaluation"] == "S"] == [*runs, AVERAGE_FOLD]
    held_out = runs[0]
    selection = evaluate_subset(records[2]["recipe"], fits, frozenset(runs[1:]), block_size=4)
    chosen = np.argsort(-selection["t"], kind="stable")[:3]
    evaluation = evaluate_subset(records[0]["recipe"], fits, frozenset({held_out}), block_size=4)
    first = next(row for row in rows if row["fold"] == held_out and row["evaluation"] == "S")
    assert first["value"] == pytest.approx(evaluation["effect"][chosen].mean())
    assert first["selected"] == first["locations"] == 3
    average = next(r for r in rows if r["fold"] == AVERAGE_FOLD and r["evaluation"] == "S")
    folds = [r["value"] for r in rows if r["evaluation"] == "S" and r["fold"] != AVERAGE_FOLD]
    assert average["value"] == pytest.approx(np.mean(folds))
    assert set(weights) == {f"region_fold-{run}" for run in runs}
    assert layout.size == 10


def test_network_selection_and_omissions(tmp_path) -> None:
    from nro.modules.froi.compute import Inputs, Omission, participant_values

    completion, _, _ = _publish_contrasts(tmp_path, "01", seed=2)
    networks = tmp_path / "networks.dscalar.nii"
    membership = np.linspace(0, 1, 10)
    membership[0] = np.nan
    _publish_networks(networks, membership)
    inputs = Inputs(contrasts={"language/main": completion}, networks=networks)
    definition = validate_definition(
        {
            "select": {"source": "network:lana", "criterion": {"threshold": 0.5}},
            "evaluate": ["contrast:language/main:S"],
            "weighting": "continuous",
        }
    )

    rows, weights, _ = participant_values(definition, "01", inputs, block_size=4)

    assert {row["fold"] for row in rows} == {"all", "average"}
    np.testing.assert_allclose(
        weights["region_fold-all"], np.where(membership > 0.5, membership, 0.0)
    )
    missing = {**definition, "select": {**definition["select"], "source": "network:dna"}}
    with pytest.raises(Omission, match="dna001"):
        participant_values(missing, "01", inputs, block_size=4)
    absent = {
        **definition,
        "evaluate": [{"source": "contrast:language/main:X", "label": "X", "statistic": "effect"}],
    }
    with pytest.raises(Omission, match="not estimable"):
        participant_values(absent, "01", inputs, block_size=4)


def test_subject_and_dataset_steps_publish_tables(tmp_path) -> None:
    from nro.modules.froi.compute import Inputs, read_table
    from nro.modules.froi.contract import dataset_output_paths
    from nro.modules.froi.module import build_module, dataset_step, subject_step

    definition = validate_definition(
        {
            "select": {"source": "contrast:language/main:SvN", "criterion": {"top_percent": 30}},
            "evaluate": ["contrast:language/main:S", "contrast:language/main:N"],
            "compare": ["S - N"],
        }
    )
    manifests = {}
    for index, participant in enumerate(("01", "02", "03")):
        completion, _, _ = _publish_contrasts(tmp_path / participant, participant, seed=10 + index)
        step, manifests[participant] = subject_step(
            identifier="language/main",
            definition=definition,
            participant=participant,
            space="fsnative",
            smoothing=0,
            inputs=Inputs(contrasts={"language/main": completion}),
            output_root=tmp_path / "froi" / f"sub-{participant}",
            prefix=f"sub-{participant}_froi-languageMain",
            block_size=8,
        )
        build_module(step).execute_graph()

    step, manifest = dataset_step(
        identifier="language/main",
        definition=definition,
        participants=["01", "02", "03"],
        space="fsnative",
        smoothing=0,
        subject_manifests=manifests,
        output_root=tmp_path / "froi" / "node-dataset",
        prefix="froi-languageMain_node-dataset",
    )
    build_module(step).execute_graph()

    paths = dataset_output_paths(
        tmp_path / "froi" / "node-dataset", "froi-languageMain_node-dataset"
    )
    statistics = {row["test"]: row for row in read_table(paths["statistics"])}
    assert set(statistics) == {"S", "N", "S-N"}
    assert statistics["S"]["n"] == "3"
    assert statistics["S"]["mean"] > statistics["N"]["mean"]
    assert len(read_table(paths["values"])) == 6
    assert manifest.is_file()


def test_fsaverage_region_uses_the_template_cortex_mask() -> None:
    from nro.modules.froi.compute import default_region
    from nro.modules.froi.layout import Layout

    layout = Layout("surface", counts=(3, 3))
    cortex = np.array([True, False, True, True, True, False])

    assert default_region(layout, None, cortex).tolist() == cortex.tolist()
    assert default_region(layout, None).all()
    with pytest.raises(ValueError, match="does not match"):
        default_region(Layout("surface", counts=(2, 2)), None, cortex)


def test_fsaverage_cortex_mask_reads_desikan_unknown_as_medial_wall(tmp_path) -> None:
    import nibabel as nib

    from nro.engine.templates import FSAVERAGE_DENSITIES, fsaverage_cortex_mask

    density, count = FSAVERAGE_DENSITIES["fsaverage6"]
    keys = np.zeros(count, dtype=np.int32)
    keys[: count // 2] = 1
    for hemi in ("L", "R"):
        table = nib.gifti.GiftiLabelTable()
        for key, name in ((0, "unknown"), (1, "precentral")):
            label = nib.gifti.GiftiLabel(key)
            label.label = name
            table.labels.append(label)
        image = nib.gifti.GiftiImage(labeltable=table)
        image.add_gifti_data_array(nib.gifti.GiftiDataArray(keys, intent="NIFTI_INTENT_LABEL"))
        path = (
            tmp_path
            / "tpl-fsaverage"
            / f"tpl-fsaverage_hemi-{hemi}_den-{density}_atlas-Desikan2006_seg-aparc_dseg.label.gii"
        )
        path.parent.mkdir(exist_ok=True)
        nib.save(image, path)

    mask = fsaverage_cortex_mask("fsaverage6", roots=(tmp_path,))

    assert mask.size == 2 * count
    assert mask.sum() == 2 * (count // 2)


def test_definitions_with_colliding_output_labels_are_rejected(tmp_path) -> None:
    text = (
        "select: {source: 'contrast:language/main:S-N', criterion: {top_count: 5}}\n"
        "evaluate: ['contrast:language/main:S']\n"
    )
    for identifier in ("a-b/c", "a/b-c"):
        path = tmp_path / f"{identifier}.yml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    with pytest.raises(ValueError, match="froi-aBC"):
        select_definitions(root=tmp_path, froi_sets=())


def _parcel_catalog(tmp_path, monkeypatch):
    """Install a two-set synthetic catalog: one label image and one zip of binary masks."""
    import gzip
    import hashlib
    import zipfile

    import nibabel as nib

    from nro.engine import parcels

    root = tmp_path / "templates"
    directory = root / parcels.PARCEL_DIRECTORY
    directory.mkdir(parents=True)
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[:2] = 1
    labels[2:, :2] = 3
    nib.save(nib.Nifti1Image(labels, np.eye(4)), directory / "labels.nii")
    masks = {}
    with zipfile.ZipFile(directory / "masks.zip", "w") as archive:
        for name, block in (("A", np.s_[:3]), ("B", np.s_[2:])):
            data = np.zeros((4, 4, 4), dtype=np.uint8)
            data[block] = 1
            content = gzip.compress(nib.Nifti1Image(data, np.eye(4)).to_bytes())
            archive.writestr(f"{name}_binary.nii.gz", content)
            masks[f"{name}_binary.nii.gz"] = [name, hashlib.md5(content).hexdigest()]
    catalog = {
        "labels": {
            "source": "https://example.org/labels.nii",
            "file": "labels.nii",
            "md5": parcels.md5(directory / "labels.nii"),
            "regions": {"1": "front", "3": "back"},
        },
        "masks": {
            "source": "https://example.org/masks.zip",
            "file": "masks.zip",
            "md5": parcels.md5(directory / "masks.zip"),
            "members": masks,
        },
    }
    monkeypatch.setattr(parcels, "parcel_catalog", lambda: catalog)
    return root, catalog


def test_parcel_sets_load_labels_and_overlapping_masks(tmp_path, monkeypatch) -> None:
    from nro.engine.parcels import parcel_images, project_parcels

    root, _ = _parcel_catalog(tmp_path, monkeypatch)
    labels = parcel_images("labels", root)
    assert list(labels) == ["front", "back"]
    assert int(np.asarray(labels["front"].dataobj).sum()) == 32
    masks = project_parcels(parcel_images("masks", root), shape=(4, 4, 4), affine=np.eye(4))
    assert masks["A"].sum() == 48 and masks["B"].sum() == 32
    assert (masks["A"] & masks["B"]).sum() == 16
    with pytest.raises(ValueError, match="either a volume grid or surface meshes"):
        project_parcels(labels)


def test_parcel_install_verifies_existing_downloads(tmp_path, monkeypatch) -> None:
    import shutil

    from nro.engine import parcels

    root, catalog = _parcel_catalog(tmp_path, monkeypatch)
    source = tmp_path / "source"
    shutil.copytree(root / parcels.PARCEL_DIRECTORY, source)
    (root / parcels.PARCEL_DIRECTORY / "labels.nii").unlink()
    fetched = []

    def download(url, target, *, md5):
        fetched.append(url)
        shutil.copy(source / target.name, target)
        assert parcels.md5(target) == md5

    parcels.install_parcels(root, download)
    assert fetched == [catalog["labels"]["source"]]
    (root / parcels.PARCEL_DIRECTORY / "masks.zip").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs from its pinned download"):
        parcels.install_parcels(root, download)
    with pytest.raises(RuntimeError, match="differs from its pinned download"):
        parcels.parcel_images("masks", root)


def test_participant_values_report_each_parcel_inside_the_region(tmp_path, monkeypatch) -> None:
    from nro.engine import parcels
    from nro.modules.froi.compute import AVERAGE_FOLD, Inputs, participant_values

    monkeypatch.setattr(parcels, "parcel_set_names", lambda: ("demo",))
    completion, _, _ = _publish_contrasts(tmp_path, "01", seed=3)
    definition = validate_definition(
        {
            "parcels": "demo",
            "select": {"source": "contrast:language/main:SvN", "criterion": {"top_count": 2}},
            "evaluate": ["contrast:language/main:S"],
        }
    )
    left = np.arange(10) < 5
    cortex = np.ones(10, dtype=bool)
    cortex[[0, 9]] = False

    def project(name, layout):
        assert name == "demo" and layout.size == 10
        return {"left": left, "right": ~left}

    rows, weights, _ = participant_values(
        definition,
        "01",
        Inputs(contrasts={"language/main": completion}, cortex=cortex, parcels=project),
        block_size=4,
    )
    averages = {r["parcel"]: r for r in rows if r["fold"] == AVERAGE_FOLD}
    assert set(averages) == {"left", "right"}
    for name, mask in (("left", left & cortex), ("right", ~left & cortex)):
        chosen = [w for key, w in weights.items() if key.startswith(f"{name}_fold-")]
        assert chosen and all(not np.any(w[~mask]) for w in chosen)
    with pytest.raises(ValueError, match="parcels must name a parcel set"):
        validate_definition({**definition, "parcels": "unknown"})


def _publish_statmaps(completion, fits, records) -> None:
    """Add node statmaps, as `contrasts` publishes them, to a fixture's node manifest."""
    import json
    from pathlib import Path

    from nro.engine.cifti import write_indexed_cifti_sidecar
    from nro.modules.froi.layout import Layout, write_maps

    node = Path(json.loads(completion.read_text())["public_outputs"][0])
    manifest = json.loads(node.read_text())
    maps = [evaluate_subset(r["recipe"], fits, frozenset(fits), block_size=4) for r in records]
    outputs = []
    for statistic in ("effect", "variance", "t", "dof"):
        path = node.with_name(f"node-subject_stat-{statistic}_statmap.dscalar.nii")
        names = [r["name"] for r in records]
        write_maps(path, names, [m[statistic] for m in maps], Layout("surface", counts=(5, 5)))
        write_indexed_cifti_sidecar(
            path, [{"Name": n, "Contrast": n} for n in names], lookup_fields=("Contrast",)
        )
        outputs.append(str(path))
    node.write_text(json.dumps({**manifest, "public_outputs": outputs}))


def test_whole_summaries_are_read_from_published_statmaps(tmp_path, monkeypatch) -> None:
    from nro.modules.froi import compute
    from nro.modules.froi.compute import AVERAGE_FOLD, Inputs, participant_values

    completion, fits, records = _publish_contrasts(tmp_path, "01", seed=4)
    definition = validate_definition(
        {
            "select": {
                "source": "contrast:language/main:SvN",
                "criterion": {"top_count": 3},
                "crossvalidate": "none",
            },
            "evaluate": ["contrast:language/main:S"],
        }
    )
    inputs = Inputs(contrasts={"language/main": completion})
    rebuilt, _, _ = participant_values(definition, "01", inputs, block_size=4)
    _publish_statmaps(completion, fits, records)
    rebuilds = []
    original = compute.evaluate_subset
    monkeypatch.setattr(
        compute, "evaluate_subset", lambda *a, **k: rebuilds.append(a[2]) or original(*a, **k)
    )
    published, _, _ = participant_values(definition, "01", inputs, block_size=4)
    assert rebuilds == []
    for left, right in zip(rebuilt, published, strict=True):
        assert left["value"] == pytest.approx(right["value"], rel=1e-5)
    held_out = validate_definition(
        {**definition, "select": {**definition["select"], "crossvalidate": "leave-one-run-out"}}
    )
    rows, _, _ = participant_values(held_out, "01", inputs, block_size=4)
    assert rebuilds and all(len(runs) < len(fits) for runs in rebuilds)
    assert {r["fold"] for r in rows} == {*fits, AVERAGE_FOLD}


def test_parcels_warp_together_without_losing_overlaps(tmp_path, monkeypatch) -> None:
    from nibabel.processing import resample_from_to

    from nro.engine.parcels import _warp_together, parcel_images

    root, _ = _parcel_catalog(tmp_path, monkeypatch)
    images = parcel_images("masks", root)
    target = (np.zeros((6, 6, 6)).shape, np.diag([0.5, 0.5, 0.5, 1.0]))
    calls = []

    def warp(image):
        calls.append(image)
        return resample_from_to(image, target, order=0)

    together = _warp_together(images, warp)
    assert len(calls) == 1
    for region, image in images.items():
        alone = np.asarray(resample_from_to(image, target, order=0).dataobj) > 0
        assert np.array_equal(np.asarray(together[region].dataobj) > 0, alone)


def test_native_surface_parcels_warp_onto_a_coarse_t1w_grid() -> None:
    import nibabel as nib

    from nro.engine.parcels import SURFACE_WARP_SPACING_MM, _coarse_grid

    affine = np.diag([0.5, 0.5, 0.8, 1.0])
    affine[:3, 3] = [-10.0, 20.0, 5.0]
    fine = nib.Nifti1Image(np.zeros((40, 41, 10), dtype=np.uint8), affine)
    coarse = _coarse_grid(fine)
    assert np.allclose(coarse.header.get_zooms(), SURFACE_WARP_SPACING_MM)
    assert coarse.shape == (10, 11, 4)

    def corner(image):
        return image.affine @ np.array([-0.5, -0.5, -0.5, 1.0])

    assert np.allclose(corner(coarse), corner(fine))


def test_threshold_relaxes_to_keep_a_minimum_share_of_the_region() -> None:
    score = np.array([0.9, 0.6, 0.45, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0, np.nan])
    region = np.ones(10, dtype=bool)
    strict = {"threshold": {"value": 0.5, "minimum_percent": 10}}
    assert np.flatnonzero(select_locations(score, region, strict)).tolist() == [0, 1]
    relaxed = {"threshold": {"value": 0.5, "minimum_percent": 40}}
    # Nine finite candidates: 40% keeps ceil(3.6) = 4 locations.
    assert np.flatnonzero(select_locations(score, region, relaxed)).tolist() == [0, 1, 2, 3]
    plain = {"threshold": {"value": 0.5}}
    assert np.flatnonzero(select_locations(score, region, plain)).tolist() == [0, 1]


def test_network_selection_defaults_to_a_relaxing_r_threshold() -> None:
    definition = validate_definition(
        {"select": {"source": "network:lang"}, "evaluate": ["contrast:language/main:S"]}
    )
    assert definition["select"]["criterion"] == {"threshold": {"value": 0.5, "minimum_percent": 1}}
    assert validate_definition(
        {
            "select": {"source": "network:lang", "criterion": {"threshold": 0.3}},
            "evaluate": ["contrast:language/main:S"],
        }
    )["select"]["criterion"] == {"threshold": {"value": 0.3}}
    with pytest.raises(ValueError, match="exactly one of"):
        validate_definition(
            {"select": {"source": "contrast:language/main:SvN"}, "evaluate": ["network:lang"]}
        )
    with pytest.raises(ValueError, match="minimum_percent must be in"):
        validate_definition(
            {
                "select": {
                    "source": "network:lang",
                    "criterion": {"threshold": {"value": 0.5, "minimum_percent": 0}},
                },
                "evaluate": ["contrast:language/main:S"],
            }
        )


def test_threshold_floor_can_be_an_absolute_count() -> None:
    score = np.array([0.9, 0.6, 0.45, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0, np.nan])
    region = np.ones(10, dtype=bool)
    counted = {"threshold": {"value": 0.5, "minimum_count": 3}}
    assert np.flatnonzero(select_locations(score, region, counted)).tolist() == [0, 1, 2]
    both = {"threshold": {"value": 0.5, "minimum_percent": 40, "minimum_count": 3}}
    assert np.flatnonzero(select_locations(score, region, both)).tolist() == [0, 1, 2, 3]
    capped = {"threshold": {"value": 0.5, "minimum_count": 50}}
    assert select_locations(score, region, capped).sum() == 9
    with pytest.raises(ValueError, match="minimum_count must be a positive integer"):
        validate_definition(
            {
                "select": {
                    "source": "network:lang",
                    "criterion": {"threshold": {"value": 0.5, "minimum_count": 0}},
                },
                "evaluate": ["contrast:language/main:S"],
            }
        )

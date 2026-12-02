"""Compiled model equivalence and the boundaries of freshness normalization."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from nro.definitions.store import ConfigStore, fingerprint
from nro.modules.contrasts.compiler import compile_model
from nro.modules.contrasts.contract import (
    _matches_definition,
    definition_fingerprint,
    estimation_fingerprint,
)
from nro.modules.contrasts.task_models import scientific_model
from nro.orchestration.catalog import canonical_contract
from nro.orchestration.manifests import _completion_matches_contract


def _source():
    return {
        "conditions": "trial_type",
        "contrasts": {"E": {"E": 1}, "EvH": {"E": "1/2", "H": "-1/2"}},
    }


def test_canonical_model_is_cached_data_free_and_mutation_safe(monkeypatch):
    from nro.modules.contrasts import task_models

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Canonicalization must not read files")

    monkeypatch.setattr(Path, "read_text", unexpected_read)
    task_models._canonical_model.cache_clear()
    source = _source()
    result = scientific_model(source)
    cached = task_models._canonical_model.cache_info()
    assert scientific_model({**source, "model_set": ["dev"], "description": "A note"}) == result
    assert task_models._canonical_model.cache_info().hits == cached.hits + 1
    assert scientific_model(result) == result
    result["statsmodels"]["Contrasts"].clear()
    assert len(scientific_model(source)["statsmodels"]["Contrasts"]) == 2
    assert source == _source()


@pytest.mark.parametrize("form", ["qualified", "explicit_defaults", "advanced", "mapping_order"])
def test_authoring_forms_compile_identically(form):
    source = _source()
    variant = deepcopy(source)
    if form == "qualified":
        variant["contrasts"] = {
            "E": {"trial_type.E": 1.0},
            "EvH": {"trial_type.E": 0.5, "trial_type.H": -0.5},
        }
    elif form == "explicit_defaults":
        variant.update(hrf="glover", hrf_overrides={})
    elif form == "advanced":
        variant = scientific_model(source)
    else:
        variant["contrasts"] = dict(reversed(list(variant["contrasts"].items())))
    assert fingerprint(scientific_model(source)) == fingerprint(scientific_model(variant))
    config = ConfigStore().load_configuration("contrasts", "main").values
    assert compile_model(source, "task/main", config) == compile_model(variant, "task/main", config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hrf", "spm"),
        ("hrf_overrides", {"trial_type.E": None}),
        ("contrasts", {"E": {"E": 2}, "EvH": {"E": 1, "H": -1}}),
    ],
)
def test_scientific_changes_remain_distinct(field, value):
    source = _source()
    assert scientific_model(source) != scientific_model({**source, field: value})


def test_estimation_identity_excludes_contrasts_but_includes_hrf():
    config = ConfigStore().load_configuration("contrasts", "main").values
    original = compile_model(_source(), "task/main", config)
    contrasts = compile_model(
        {**_source(), "contrasts": {"H": {"H": 1}, "HvE": {"H": 1, "E": -1}}},
        "task/main",
        config,
    )
    changed_hrf = compile_model({**_source(), "hrf": "spm"}, "task/main", config)
    assert estimation_fingerprint(original, config) == estimation_fingerprint(contrasts, config)
    assert estimation_fingerprint(original, config) != estimation_fingerprint(changed_hrf, config)


def test_task_models_reject_module_owned_aggregation():
    from nro.modules.contrasts.task_models import validate_task_model

    with pytest.raises(ValueError, match="aggregation"):
        validate_task_model({**_source(), "aggregation": {"weighting": "equal"}})


def test_explicit_sequence_order_is_preserved():
    source = {
        "predictors": ["a", "b"],
        "transformations": [{"Name": "Demean", "Input": "a"}, {"Name": "Scale", "Input": "a"}],
        "contrasts": {"a": {"a": 1}, "b": {"b": 1}},
    }
    for key in ("predictors", "transformations"):
        assert scientific_model(source) != scientific_model({**source, key: source[key][::-1]})
    canonical = scientific_model(source)
    reordered = deepcopy(canonical)
    reordered["statsmodels"]["Contrasts"].reverse()
    assert scientific_model(reordered) != canonical
    explicit = deepcopy(source)
    explicit["transformations"] = [
        {"Name": "Demean", "Input": ["a"], "Groupby": []},
        {"Name": "Scale", "Input": ["a"], "Groupby": [], "Demean": True, "Rescale": True},
    ]
    assert scientific_model(explicit) == canonical


def test_recorded_contracts_normalize_without_loading_current_model():
    contract = {
        "module": "contrasts",
        "processing": {"task_model": _source(), "other_policy": "unchanged"},
    }
    completion = {"artifact_contract": contract, "artifact_fingerprint": fingerprint(contract)}
    expected = fingerprint(canonical_contract(contract))
    assert completion["artifact_fingerprint"] != expected
    assert _completion_matches_contract(completion, expected)
    changed = deepcopy(contract)
    changed["processing"]["task_model"]["hrf"] = "spm"
    assert not _completion_matches_contract(completion, fingerprint(canonical_contract(changed)))
    completion["artifact_fingerprint"] = "corrupt"
    assert not _completion_matches_contract(completion, expected)
    assert not _completion_matches_contract({}, expected)


def test_registry_preview_assessment_and_registration_accept_equivalent_recorded_model(
    tmp_path, monkeypatch
):
    import yaml

    from nro.modules.contrasts import task_models
    from nro.orchestration.artifact_records import file_record
    from nro.orchestration.catalog import module_descriptor
    from nro.orchestration.contracts import WorkItemSpec
    from nro.orchestration.manifests import assess_registry, preview_registry
    from nro.orchestration.registry import Registry

    model_path = tmp_path / "model.yml"
    model_path.write_text(yaml.safe_dump(_source()))
    monkeypatch.setattr(task_models, "model_path", lambda identifier: model_path)
    (tmp_path / "bids/demo/sub-01").mkdir(parents=True)
    registry = Registry.for_project("demo", bids_root=tmp_path / "bids")
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    output = tmp_path / "bids/demo/derivatives/nro/contrasts/main/sub-01" / "output.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("synthetic completed derivative")
    entities = {"task": "task", "model": "main", "space": "T1w", "smoothing": "0"}
    spec = WorkItemSpec.create(
        key="contrasts:" + "a" * 64,
        module="contrasts",
        project="demo",
        participant="01",
        entities=entities,
        scope="subject",
        module_lineage_id=registered.lineages["contrasts"],
        config_fingerprint=workflow.configuration("contrasts").scientific_fingerprint,
        directory_label=registered.directory_for("contrasts"),
        runtime_config=registry.runtime_config_path(registered, "contrasts"),
        command=(sys.executable, "-m", "nro.modules.contrasts"),
        dependencies=(),
        input_paths=(),
        output_root=output.parent,
        output_prefix=None,
        resource_class="large",
        expected_outputs=(output,),
        processing=module_descriptor("contrasts").processing_for(entities),
    )
    work_item_id = registry.register_work_items((spec,))[spec.key]
    row = registry.work_item_rows()[0]
    recorded = spec.work_item_contract
    recorded["processing"]["task_model"] = _source()
    old_fingerprint = fingerprint(recorded)

    def record_source_contract():
        with registry.connection(write=True) as db:
            db.execute(
                "UPDATE work_items SET artifact_fingerprint=?, artifact_state='fresh' WHERE id=?",
                (old_fingerprint, work_item_id),
            )
            db.execute(
                "UPDATE work_item_payloads SET artifact_contract_json=? WHERE work_item_id=?",
                (json.dumps(recorded), work_item_id),
            )

    record_source_contract()
    completed = file_record(output)
    with registry.connection(write=True) as db:
        db.execute(
            """INSERT INTO completions
                   SELECT ?,NULL,?,?,?,?,?,c.config_id,c.config_fingerprint,
                          c.lineage_fingerprint,c.resolved_yaml,?,?
                   FROM module_lineages c WHERE c.id=?""",
            (
                work_item_id,
                1,
                "2026-01-01T00:00:00+00:00",
                row["revision_fingerprint"],
                json.dumps(recorded),
                old_fingerprint,
                "{}",
                "[]",
                row["module_lineage_id"],
            ),
        )
        db.execute(
            """INSERT INTO artifacts(
                   work_item_id,attempt_id,direction,path,size,mtime_ns,
                   digest_algorithm,digest,metadata_json
               ) VALUES (?,NULL,'output',?,?,?,?,?, '{}')""",
            (
                work_item_id,
                completed["path"],
                completed["size"],
                completed["mtime_ns"],
                "sha256",
                completed["sha256"],
            ),
        )
    stamp = output.stat().st_mtime_ns
    assert preview_registry(registry)[work_item_id][0] == "fresh"
    assert registry.work_item_rows()[0]["artifact_fingerprint"] == old_fingerprint
    assert assess_registry(registry)[work_item_id][0] == "fresh"
    assert registry.work_item_rows()[0]["artifact_fingerprint"] == spec.contract_fingerprint
    record_source_contract()
    registry.register_work_items((spec,))
    assert registry.work_item_rows()[0]["artifact_state"] == "fresh"
    assert assess_registry(registry)[work_item_id][0] == "fresh"
    assert output.stat().st_mtime_ns == stamp
    model_path.write_text(yaml.safe_dump({**_source(), "hrf": "spm"}))
    assert preview_registry(registry)[work_item_id][0] == "stale"
    assert assess_registry(registry)[work_item_id][0] == "stale"


@pytest.mark.parametrize("runs", [None, ["run-01", "run-02"]])
def test_saved_compiled_definitions_preserve_run_set_and_configuration(runs):
    config = ConfigStore().load_configuration("contrasts", "main").values
    expected = {"model": compile_model(_source(), "task/main", config), "config": config}
    if runs is not None:
        expected["runs"] = runs
    recorded = deepcopy(expected)
    factor = recorded["model"]["Nodes"][0]["Transformations"]["Instructions"][0]
    factor["Input"] = "trial_type"
    del factor["Constraint"]
    manifest = {
        "model_document": recorded["model"],
        "configuration": config,
        "definition_fingerprint": definition_fingerprint(recorded),
    }
    assert _matches_definition(manifest, expected)
    if runs is not None:
        assert not _matches_definition(manifest, {**expected, "runs": ["run-01"]})
    assert not _matches_definition(
        manifest,
        {
            **expected,
            "config": {**config, "noise_model": "ols" if config["noise_model"] == "ar1" else "ar1"},
        },
    )
    changed = deepcopy(expected)
    changed["model"]["Nodes"][0]["Contrasts"][0]["Weights"] = [2]
    assert not _matches_definition(manifest, changed)
    assert json.loads(json.dumps(manifest)) == manifest

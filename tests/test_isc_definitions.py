from pathlib import Path

import pytest

from nro.definitions.migrations import refresh_manifest
from nro.definitions.repository import create_store, validate_store
from nro.modules.isc.definitions import (
    scientific_definition,
    select_definitions,
    validate_definition,
)


def test_definition_fills_defaults_and_scientific_identity_drops_membership() -> None:
    definition = validate_definition({"tasks": "movie", "isc_set": "main", "description": "x"})

    assert definition["tasks"] == ["movie"]
    assert definition["stimulus_columns"] == ["trial_type", "stim_file"]
    assert definition["timing_resolution_seconds"] == 0.01
    assert scientific_definition(definition) == {
        "tasks": ["movie"],
        "stimulus_columns": ["trial_type", "stim_file"],
        "timing_resolution_seconds": 0.01,
    }


@pytest.mark.parametrize(
    "value",
    [{}, {"tasks": []}, {"tasks": ["a"], "weighting": "equal"}, {"tasks": ["a"], "isc_set": 3}],
)
def test_invalid_definitions_are_rejected(value: dict) -> None:
    with pytest.raises(ValueError):
        validate_definition(value)


def test_selection_defaults_to_main_and_shadows_later_stores(tmp_path: Path, monkeypatch) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    (first / "isc").mkdir(parents=True)
    (second / "isc").mkdir(parents=True)
    (first / "isc" / "moth.yml").write_text("isc_set: pilot\ntasks: [moth]\n")
    (second / "isc" / "moth.yml").write_text("isc_set: main\ntasks: [moth]\n")
    (second / "isc" / "movie.yml").write_text("isc_set: main\ntasks: [movie]\n")
    monkeypatch.setattr("nro.modules.isc.definitions.definitions_roots", lambda: (first, second))

    assert select_definitions().keys() == {"movie"}
    assert select_definitions(isc_sets=("pilot",)).keys() == {"moth"}
    assert select_definitions(isc=("moth",)).keys() == {"moth"}
    with pytest.raises(ValueError, match="Unknown isc definition"):
        select_definitions(isc=("absent",))


def test_store_validation_counts_and_checks_isc_definitions(tmp_path: Path) -> None:
    root = tmp_path / "store"
    create_store(root)
    (root / "isc" / "moth.yml").write_text("isc_set: main\ntasks: [moth]\n")
    refresh_manifest(root)
    assert validate_store(root)["isc"] == 1

    (root / "isc" / "bad.yml").write_text("tasks: [moth]\nweighting: equal\n")
    refresh_manifest(root)
    with pytest.raises(ValueError, match="Unsupported isc definition fields"):
        validate_store(root)

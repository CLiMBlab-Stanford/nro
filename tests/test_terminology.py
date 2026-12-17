from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from nro.bin.gc import build_parser as gc_parser
from nro.bin.log import build_parser as log_parser
from nro.bin.purge import build_parser as purge_parser
from nro.bin.run import build_parser as run_parser
from nro.bin.status import build_parser as status_parser
from nro.bin.stop import build_parser as stop_parser
from nro.definitions.store import CONFIGURATION_CLASSES, ConfigStore
from nro.engine.paths import module_artifact_root
from nro.modules import MODULE_NAMES
from nro.orchestration.catalog import BUILTIN_MODULES, MODULES
from nro.orchestration.contracts import (
    ExecutionEnvelope,
    ExecutionRecipe,
    ResourceRequest,
    WorkItemContract,
    WorkItemIdentity,
    WorkItemSpec,
)
from nro.orchestration.registry import Registry
from nro.site import configuration as site
from nro.site.paths import registry_path

ROOT = Path(__file__).parents[1]


def test_code_defines_the_canonical_system_vocabulary() -> None:
    assert MODULE_NAMES == (
        "anat",
        "func",
        "clean",
        "dynconn",
        "microparcellation",
        "networks",
        "fcgradients",
        "contrasts",
        "froi",
        "isc",
        "tsnr",
    )
    assert CONFIGURATION_CLASSES == MODULES == MODULE_NAMES
    assert tuple(descriptor.name for descriptor in BUILTIN_MODULES) == MODULES


def test_module_artifact_roots_reject_unknown_or_unsafe_components(tmp_path: Path) -> None:
    expected = tmp_path / "derivatives" / "nro" / "clean" / "main"
    assert module_artifact_root(tmp_path, "clean", "main") == expected
    for module, module_id in (("unknown", "main"), ("clean", "../other"), ("clean", "")):
        with pytest.raises(ValueError):
            module_artifact_root(tmp_path, module, module_id)


def test_work_item_spec_has_the_documented_contract_hierarchy() -> None:
    annotations = WorkItemSpec.__annotations__
    assert annotations["identity"] == "WorkItemIdentity"
    assert annotations["contract"] == "WorkItemContract"
    assert annotations["execution"] == "ExecutionRecipe"
    assert annotations["resources"] == "ResourceRequest"
    assert ExecutionEnvelope.from_registry_row
    assert all(
        value.__doc__
        for value in (
            WorkItemIdentity,
            WorkItemContract,
            ExecutionRecipe,
            ResourceRequest,
            WorkItemSpec,
            ExecutionEnvelope,
        )
    )


def test_module_specific_planning_lives_with_each_scientific_module() -> None:
    assert not (ROOT / "nro" / "orchestration" / "work_items.py").exists()
    for module in MODULES:
        root = ROOT / "nro" / "modules" / module
        assert (root / "planning.py").is_file()
        assert not (ROOT / "nro" / module).exists()
    planner_source = (ROOT / "nro" / "orchestration" / "planner.py").read_text()
    for module in MODULES:
        package = f"nro.modules.{module}"
        assert f"from {package}" not in planner_source


def test_control_commands_select_modules_consistently() -> None:
    for parser_factory in (
        run_parser,
        status_parser,
        stop_parser,
        log_parser,
        purge_parser,
        gc_parser,
    ):
        parser = parser_factory()
        actions = {action.dest: action for action in parser._actions}
        assert actions["module"].option_strings == ["-m", "--module"]
        assert "job" not in actions


def test_control_commands_share_selection_vocabulary_but_keep_local_options() -> None:
    expected = {
        "participant": ["-p", "--participant"],
        "project": ["-P", "--project"],
        "module": ["-m", "--module"],
        "workflow": ["-w", "--workflow"],
        "lineage": ["-i", "--lineage"],
        "run": ["-r", "--run"],
        "space": ["-s", "--space"],
        "smoothing": ["-S", "--smoothing"],
    }
    for parser_factory in (
        run_parser,
        status_parser,
        stop_parser,
        log_parser,
        purge_parser,
        gc_parser,
    ):
        actions = {action.dest: action.option_strings for action in parser_factory()._actions}
        assert {name: actions[name] for name in expected} == expected

    assert "worker" in {action.dest for action in log_parser()._actions}
    assert "worker" not in {action.dest for action in status_parser()._actions}
    purge_actions = {action.dest: action for action in purge_parser()._actions}
    assert purge_actions["logs"].option_strings == ["-l", "--logs"]
    assert purge_actions["excluded"].option_strings == ["--excluded"]
    assert purge_actions["force"].option_strings == ["-f", "--force"]
    assert "-p" not in {
        option
        for action in run_parser()._actions
        if action.dest == "partition"
        for option in action.option_strings
    }


def test_primary_user_commands_live_in_bin() -> None:
    for name in (
        "run",
        "status",
        "stop",
        "log",
        "set",
        "purge",
        "gc",
        "publish",
        "qc",
        "scene",
        "render",
    ):
        assert (ROOT / "nro" / "bin" / f"{name}.py").is_file()
        assert not (ROOT / "nro" / f"{name}.py").exists()
        if name != "publish":
            assert not (ROOT / "nro" / "orchestration" / f"{name}.py").exists()
    publication_api = (ROOT / "nro" / "orchestration" / "publish.py").read_text()
    assert "def main(" not in publication_api
    assert (ROOT / "nro" / "qc" / "__main__.py").is_file()
    assert (ROOT / "nro" / "qc" / "engine.py").is_file()
    assert not (ROOT / "nro" / "qc.py").exists()
    assert not (ROOT / "nro" / "registration_qc").exists()


def test_module_catalog_owns_canonical_execution_entrypoints() -> None:
    from nro.orchestration.catalog import MODULES, module_descriptor

    assert {module_descriptor(name).execution_module for name in MODULES} == {
        f"nro.modules.{name}" for name in MODULES
    }


def test_default_registry_is_lab_wide(monkeypatch) -> None:
    from nro.orchestration.control_paths import ControlPaths

    monkeypatch.setattr(ControlPaths, "require_current_layout", lambda self: None)
    registry = Registry.for_project("nptl")
    assert registry.paths.control == registry_path()
    assert Path(site.DEFAULTS["registry"]) == site.LAB / ".nro"
    assert registry.paths.database == registry_path() / "shared/scheduler/registry.sqlite3"


def test_workflow_api_exposes_configurations_by_class() -> None:
    workflow = ConfigStore().resolve("main")

    assert set(workflow.configurations) == set(CONFIGURATION_CLASSES)
    assert workflow.configuration("anat").configuration_class == "anat"
    assert workflow.configuration("func").configuration_class == "func"
    assert not hasattr(workflow, "stages")


def test_fresh_registry_uses_class_and_module_columns(tmp_path: Path) -> None:
    registry = Registry.for_project("demo", bids_root=tmp_path / "bids")
    registry.initialize()

    with sqlite3.connect(registry.paths.database) as connection:
        columns = {
            table: {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
            for table in ("module_lineages", "workflow_bindings", "requests", "work_items")
        }

    assert "configuration_class" in columns["module_lineages"]
    assert "configuration_class" in columns["workflow_bindings"]
    assert "target_module" in columns["requests"]
    assert "module" in columns["work_items"]
    assert all("stage" not in table_columns for table_columns in columns.values())

    with sqlite3.connect(registry.paths.database) as connection:
        schema = "\n".join(
            str(row[0])
            for row in connection.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
            )
        ).lower()
    assert "instance" not in schema
    assert "configuration_lineage" not in schema


def test_branch_registry_schema_uses_work_item_vocabulary() -> None:
    from nro.orchestration.branch_registry import current_schema_sql

    schema = current_schema_sql()

    assert "work_items" in schema
    assert "module_lineages" in schema
    assert "instance" not in schema.lower()
    assert "configuration_lineage" not in schema.lower()

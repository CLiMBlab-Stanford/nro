"""A request's WORK retention level reaches the Runner of each claimed attempt."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from nro.definitions.store import ConfigStore
from nro.orchestration import registry as registry_module
from nro.orchestration.catalog import module_descriptor
from nro.orchestration.contracts import ExecutionEnvelope, WorkItemSpec
from nro.orchestration.migrations import migrate_database
from nro.orchestration.registry import Registry
from nro.orchestration.retention import (
    DEFAULT_LEVEL,
    HIGHEST_LEVEL,
    retention_level_from_environment,
)


@pytest.fixture(autouse=True)
def _empty_candidate_cache():
    registry_module._CLAIM_CANDIDATES.clear()
    yield
    registry_module._CLAIM_CANDIDATES.clear()


def _registry(tmp_path: Path):
    workflow = ConfigStore().resolve("main")
    registry = Registry.for_project("demo", bids_root=tmp_path / "bids")
    registered = registry.register_workflow(workflow)
    output = tmp_path / "anat.txt"
    spec = WorkItemSpec.create(
        key="anat:" + "0" * 64,
        module="anat",
        project="demo",
        participant="01",
        entities={},
        scope="subject",
        module_lineage_id=registered.lineages["anat"],
        config_fingerprint=workflow.configuration("anat").fingerprint,
        directory_label=registered.directory_for("anat"),
        runtime_config=registry.runtime_config_path(registered, "anat"),
        command=(sys.executable, "-c", "pass"),
        dependencies=(),
        input_paths=(),
        output_root=output.parent,
        output_prefix=None,
        resource_class="large",
        expected_outputs=(output,),
        processing=module_descriptor("anat").processing_contract(),
    )

    def request(level):
        return registry.create_request(
            registered=registered,
            target_module="anat",
            selectors={},
            work_items=(spec,),
            terminal_work_item_keys=(spec.key,),
            concurrency=1,
            partition=None,
            retention_level=level,
        )

    registry.register_worker("worker", resource_class="large")
    return registry, request


def _claimed_level(registry: Registry) -> int | None:
    with registry.scheduler_session():
        claimed = registry.claim_ready_work_item("worker", ("large",))
    assert claimed is not None
    return claimed.retention_level


@pytest.mark.parametrize(
    ("levels", "expected"),
    [((None,), None), ((0,), 0), ((0, 2), 2), ((1, None), None)],
)
def test_claim_uses_the_highest_level_of_the_demanding_requests(
    tmp_path: Path, levels, expected
) -> None:
    registry, request = _registry(tmp_path)
    for level in levels:
        request(level)
    assert _claimed_level(registry) == expected


def test_envelope_transport_keeps_the_level_and_accepts_older_assignments(
    tmp_path: Path,
) -> None:
    registry, request = _registry(tmp_path)
    request(1)
    with registry.scheduler_session():
        claimed = registry.claim_ready_work_item("worker", ("large",))
    assert ExecutionEnvelope.from_dict(claimed.as_dict()).retention_level == 1
    older = claimed.as_dict()
    del older["retention_level"]
    assert ExecutionEnvelope.from_dict(older).retention_level is None
    assert registry.current_worker_assignment("worker").retention_level == 1


def test_runner_reads_the_level_from_the_environment(monkeypatch) -> None:
    monkeypatch.delenv("NRO_RETENTION_LEVEL", raising=False)
    assert retention_level_from_environment() == HIGHEST_LEVEL
    monkeypatch.setenv("NRO_RETENTION_LEVEL", "0")
    assert retention_level_from_environment() == 0


def test_version_28_requests_migrate_without_a_level(tmp_path: Path) -> None:
    from nro.orchestration.registry_schema import SCHEMA

    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA.application_id}")
        database.executescript(SCHEMA.sql(version=28))
        database.execute("PRAGMA user_version=28")
        database.execute("INSERT INTO metadata VALUES ('schema_version','28')")
        database.execute(
            "INSERT INTO workflow_revisions VALUES (1,'main',1,'f','main.yml','{}','t')"
        )
        database.execute(
            "INSERT INTO requests VALUES ('r1','u','demo',1,'anat','{}',1,NULL,'active','t','t')"
        )

    migrate_database(path, SCHEMA)

    with sqlite3.connect(path) as database:
        assert database.execute("SELECT id, retention_level FROM requests").fetchall() == [
            ("r1", None)
        ]
        assert database.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_admission_accepts_only_non_negative_integer_levels() -> None:
    from nro.orchestration.branch_admission import _retention_level

    assert _retention_level({}) is None
    assert _retention_level({"retention_level": 2}) == 2
    for value in (-1, True, "1", 1.0):
        with pytest.raises(ValueError):
            _retention_level({"retention_level": value})


def test_run_parses_the_retention_level_flag() -> None:
    from nro.bin.run import _retention_level, build_parser

    parser = build_parser(prog="nro run")
    assert _retention_level(parser.parse_args([])) == DEFAULT_LEVEL == 1
    assert _retention_level(parser.parse_args(["--retention-level", "all"])) == HIGHEST_LEVEL
    with pytest.raises(SystemExit):
        _retention_level(parser.parse_args(["--retention-level", "-1"]))


def test_each_level_decides_only_what_the_level_below_drops(monkeypatch) -> None:
    from nro.orchestration import retention
    from nro.orchestration.retention import RetentionLevel, keeps_step

    monkeypatch.setattr(
        retention,
        "LEVELS",
        (
            RetentionLevel("keep", frozenset({("m", "a")}), "keep a"),
            RetentionLevel("drop", frozenset({("m", "a"), ("m", "b")}), "all but b"),
        ),
    )
    monkeypatch.setattr(retention, "HIGHEST_LEVEL", 3)
    kept = {level: {key for key in "abc" if keeps_step("m", key, level)} for level in range(4)}
    # Level 2 drops b; listing a has no effect because level 1 already keeps it.
    assert kept == {0: set(), 1: {"a"}, 2: {"a", "c"}, 3: {"a", "b", "c"}}
    assert keeps_step("m", None, 0)


def test_level_one_keeps_only_slow_steps() -> None:
    from nro.orchestration.retention import keeps_step

    assert keeps_step("func", "marss", 1)
    assert keeps_step("anat", "ants_mni_", 1)
    assert not keeps_step("func", "mc", 1)
    assert not keeps_step("anat", "mask-brain-fs", 1)


def test_level_two_drops_published_copies_and_cleaning_smoothing() -> None:
    from nro.orchestration.retention import keeps_step

    assert not keeps_step("func", "resample-t1w", 2)
    assert not keeps_step("clean", "smooth-hemi-L", 2)
    assert keeps_step("func", "mc", 2)
    assert keeps_step("func", "marss", 2)
    assert keeps_step("func", "ica-aroma-t1w-melodic", 2)


def _graph_step_keys() -> set[tuple[str, str]]:
    import json

    keys = set()
    for path in (Path(__file__).parent / "fixtures" / "graphs").glob("*.json"):
        module = path.name.split("_", 1)[0]
        for step in json.loads(path.read_text())["steps"]:
            for output in step["contract"].get("outputs", []):
                if not output.startswith("$NRO_WORK/"):
                    continue
                if module == "func":
                    keys.add((module, output.split("/run/", 1)[1].split("/", 1)[0]))
                else:
                    keys.add((module, output.rsplit("/", 2)[-2]))
    return keys


def test_listed_steps_exist_in_the_module_graphs() -> None:
    from nro.orchestration.retention import LEVELS

    listed = {step for level in LEVELS for step in level.steps}
    assert listed <= _graph_step_keys(), sorted(listed - _graph_step_keys())


def test_removable_work_paths_selects_step_directories_by_level(tmp_path: Path) -> None:
    from nro.orchestration.retention import removable_work_paths

    root = tmp_path / "run_bold"
    for name in ("resample-t1w", "marss-motion"):
        (root / name).mkdir(parents=True)
    (root / "loose.txt").write_text("x")

    assert removable_work_paths("func", [root], 0) == [root]
    assert removable_work_paths("func", [root], 1) == [root / "marss-motion", root / "resample-t1w"]
    assert removable_work_paths("func", [root], 2) == [root / "resample-t1w"]
    assert removable_work_paths("func", [root], HIGHEST_LEVEL) == []

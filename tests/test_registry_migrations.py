"""Registry schemas are derived from immutable baselines and checked migrations."""

from __future__ import annotations

import importlib
import sqlite3
import sys
from pathlib import Path

import pytest

from nro.orchestration.migrations import (
    AddColumn,
    Column,
    CreateTable,
    CreateTrigger,
    DropNotNull,
    ForeignKey,
    MapValues,
    Migration,
    MoveColumns,
    RegistrySchema,
    migrate_database,
)
from nro.orchestration.migrations.core import load_chain
from nro.orchestration.migrations.tools import render, validate_families


def _example_schema(*operations) -> RegistrySchema:
    return RegistrySchema(
        name="test",
        application_id=731,
        baseline_version=1,
        baseline_sql="CREATE TABLE items (id INTEGER PRIMARY KEY, state TEXT NOT NULL);",
        migrations=(Migration(2, tuple(operations), "Exercise a checked transition"),),
    )


def _database(path: Path, *, state: str = "old") -> None:
    with sqlite3.connect(path) as database:
        database.execute("PRAGMA application_id=731")
        database.execute("PRAGMA user_version=1")
        database.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
        database.execute("INSERT INTO items VALUES (1, ?)", (state,))


def test_repository_registry_chains_match_their_immutable_baselines() -> None:
    validate_families()
    assert "CREATE TABLE work_items" in render("scheduler")
    assert "CREATE TABLE work_items" in render("scientific")


def test_scheduler_request_migration_preserves_version_22_registry(tmp_path: Path) -> None:
    from nro.orchestration.registry_schema import SCHEMA

    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA.application_id}")
        database.executescript(SCHEMA.sql(version=22))
        database.execute("PRAGMA user_version=22")
        database.execute("INSERT INTO metadata VALUES ('schema_version','22')")

    backup = migrate_database(path, SCHEMA)

    assert backup is not None
    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == SCHEMA.version
        assert database.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[
            0
        ] == str(SCHEMA.version)
        assert database.execute(
            "SELECT name FROM sqlite_schema WHERE name='scheduler_requests'"
        ).fetchone() == ("scheduler_requests",)


def test_scheduler_current_state_indexes_migrate_version_23_registry(tmp_path: Path) -> None:
    from nro.orchestration.registry_schema import SCHEMA

    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA.application_id}")
        database.executescript(SCHEMA.sql(version=23))
        database.execute("PRAGMA user_version=23")
        database.execute("INSERT INTO metadata VALUES ('schema_version','23')")

    migrate_database(path, SCHEMA)

    with sqlite3.connect(path) as database:
        indexes = {
            row[0] for row in database.execute("SELECT name FROM sqlite_schema WHERE type='index'")
        }
        assert database.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    assert {
        "attempt_work_item_history",
        "request_work_item_demand",
        "resource_step_work_item_history",
        "dependency_upstream_consumers",
        "branch_work_item_identity",
        "artifact_work_item",
        "worker_state",
        "worker_updated_at",
        "scheduler_submission_state",
    } <= indexes


def test_scientific_planning_cache_migration_preserves_version_6_records(
    tmp_path: Path,
) -> None:
    from nro.orchestration.branch_registry import SCHEMA_DEFINITION

    path = tmp_path / "scientific.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA_DEFINITION.application_id}")
        database.executescript(SCHEMA_DEFINITION.sql(version=6))
        database.execute("PRAGMA user_version=6")
        database.execute("INSERT INTO work_items VALUES ('item',1,'{}','digest',NULL)")

    backup = migrate_database(path, SCHEMA_DEFINITION)

    assert backup is not None
    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 8
        assert database.execute("SELECT work_item_key FROM work_items").fetchone() == ("item",)
        tables = {
            row[0] for row in database.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        }
        assert {"planning_cache", "planning_files"} <= tables
        columns = {row[1] for row in database.execute("PRAGMA table_info(planning_files)")}
        assert "ctime_ns" in columns


def test_scientific_file_signature_migration_preserves_version_7_cache(
    tmp_path: Path,
) -> None:
    from nro.orchestration.branch_registry import SCHEMA_DEFINITION

    path = tmp_path / "scientific.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA_DEFINITION.application_id}")
        database.executescript(SCHEMA_DEFINITION.sql(version=7))
        database.execute("PRAGMA user_version=7")
        database.execute(
            "INSERT INTO planning_files(path,size,mtime_ns,kind,digest) VALUES (?,?,?,?,?)",
            ("/source.json", 12, 34, "content", "digest"),
        )

    migrate_database(path, SCHEMA_DEFINITION)

    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 8
        assert database.execute(
            "SELECT path,size,mtime_ns,ctime_ns,kind,digest FROM planning_files"
        ).fetchone() == ("/source.json", 12, 34, 0, "content", "digest")


def test_migration_preserves_rows_and_matches_a_fresh_generated_schema(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    _database(path)
    schema = _example_schema(
        AddColumn("items", Column("generation", "INTEGER", nullable=False, default=0)),
        MapValues("items", "state", {"old": "ready"}),
    )

    backup = migrate_database(path, schema)

    assert backup is not None and backup.is_file()
    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 2
        assert database.execute("SELECT state,generation FROM items").fetchone() == ("ready", 0)
        fresh = schema.build()
        try:
            assert schema.signature(database) == schema.signature(fresh)
        finally:
            fresh.close()
    with sqlite3.connect(backup) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 1


def test_migration_snapshot_includes_committed_wal_content(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    writer = sqlite3.connect(path)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA application_id=731")
        writer.execute("PRAGMA user_version=1")
        writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
        writer.execute("INSERT INTO items VALUES (1, 'old')")
        writer.commit()

        backup = migrate_database(
            path,
            _example_schema(MapValues("items", "state", {"old": "ready"})),
        )
    finally:
        writer.close()

    assert backup is not None
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT state FROM items").fetchone()[0] == "ready"
    with sqlite3.connect(backup) as database:
        assert database.execute("SELECT state FROM items").fetchone()[0] == "old"


def test_failed_migration_does_not_replace_the_registry(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    _database(path, state="unexpected")
    before = path.read_bytes()
    schema = _example_schema(MapValues("items", "state", {"old": "ready"}))

    with pytest.raises(ValueError, match="does not map every"):
        migrate_database(path, schema)

    assert path.read_bytes() == before
    assert not tuple(tmp_path.glob("registry-before-schema-*.sqlite3"))


def test_migration_chain_must_be_contiguous() -> None:
    with pytest.raises(ValueError, match="expected destination 2"):
        RegistrySchema(
            name="test",
            application_id=731,
            baseline_version=1,
            baseline_sql="CREATE TABLE items (id INTEGER);",
            migrations=(Migration(3, (), "Skipped a version"),),
        )


def test_required_added_column_needs_a_default() -> None:
    with pytest.raises(ValueError, match="needs a default"):
        Column("required", "TEXT", nullable=False).sql()


def test_created_table_may_have_required_columns_without_defaults() -> None:
    database = sqlite3.connect(":memory:")
    try:
        database.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        CreateTable(
            "child",
            columns=(
                Column("id", "INTEGER", nullable=False),
                Column("parent_id", "INTEGER", nullable=False),
            ),
            primary_key=("id",),
            foreign_keys=(ForeignKey("parent_id", "parent", on_delete="CASCADE"),),
        ).apply(database)
        database.execute("INSERT INTO parent VALUES (1)")
        database.execute("INSERT INTO child VALUES (1, 1)")
        assert database.execute("SELECT parent_id FROM child").fetchone() == (1,)
    finally:
        database.close()


def test_created_trigger_runs_its_statements_for_named_columns() -> None:
    database = sqlite3.connect(":memory:")
    try:
        database.execute("CREATE TABLE source (id INTEGER PRIMARY KEY, a TEXT, b TEXT)")
        database.execute("CREATE TABLE derived (id INTEGER PRIMARY KEY)")
        CreateTrigger(
            "forget",
            "source",
            "UPDATE",
            ("DELETE FROM derived WHERE id=OLD.id",),
            columns=("a",),
        ).apply(database)
        database.execute("INSERT INTO source VALUES (1, 'x', 'y')")
        database.execute("INSERT INTO derived VALUES (1)")
        database.execute("UPDATE source SET b='z' WHERE id=1")
        assert database.execute("SELECT count(*) FROM derived").fetchone() == (1,)
        database.execute("UPDATE source SET a='z' WHERE id=1")
        assert database.execute("SELECT count(*) FROM derived").fetchone() == (0,)
    finally:
        database.close()


@pytest.mark.parametrize(
    "trigger,message",
    [
        (CreateTrigger("t", "source", "SELECT", ("SELECT 1",)), "Unsupported trigger event"),
        (CreateTrigger("t", "source", "INSERT", ("SELECT 1",), columns=("a",)), "UPDATE"),
        (CreateTrigger("t", "source", "INSERT", ()), "at least one statement"),
        (CreateTrigger("t", "source", "INSERT", ("SELECT 1; SELECT 2",)), "separated"),
    ],
)
def test_created_trigger_rejects_malformed_declarations(trigger, message) -> None:
    database = sqlite3.connect(":memory:")
    try:
        database.execute("CREATE TABLE source (id INTEGER PRIMARY KEY, a TEXT)")
        with pytest.raises(ValueError, match=message):
            trigger.apply(database)
    finally:
        database.close()


def test_moved_columns_keep_every_row_and_leave_the_source() -> None:
    database = sqlite3.connect(":memory:")
    try:
        database.execute("CREATE TABLE source (id INTEGER PRIMARY KEY, kept TEXT, moved TEXT)")
        database.execute("CREATE TABLE target (source_id INTEGER PRIMARY KEY, moved TEXT)")
        database.executemany("INSERT INTO source VALUES (?,?,?)", [(1, "a", "x"), (2, "b", "y")])
        MoveColumns("source", "id", "target", "source_id", ("moved",)).apply(database)
        assert [row[1] for row in database.execute("PRAGMA table_info(source)")] == ["id", "kept"]
        assert database.execute("SELECT * FROM target ORDER BY source_id").fetchall() == [
            (1, "x"),
            (2, "y"),
        ]
        with pytest.raises(ValueError, match="not empty"):
            database.execute("ALTER TABLE source ADD COLUMN moved TEXT")
            MoveColumns("source", "id", "target", "source_id", ("moved",)).apply(database)
    finally:
        database.close()


def test_schema_literals_reject_nonfinite_numbers() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        Column("value", "REAL", default=float("nan")).sql()


def test_value_mapping_is_immutable_after_declaration() -> None:
    values = {"old": "ready"}
    operation = MapValues("items", "state", values)
    values["old"] = "changed"

    assert operation.mapping["old"] == "ready"
    with pytest.raises(TypeError):
        operation.mapping["old"] = "changed"  # type: ignore[index]


def test_migration_package_rejects_unversioned_python_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "example_migrations"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helper.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    sys.modules.pop("example_migrations", None)

    with pytest.raises(ValueError, match="must be named vNNNN.py"):
        load_chain("example_migrations", baseline_version=1)


def test_unowned_request_migration_preserves_version_25_requests(tmp_path: Path) -> None:
    from nro.orchestration.registry_schema import SCHEMA

    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(f"PRAGMA application_id={SCHEMA.application_id}")
        database.executescript(SCHEMA.sql(version=25))
        database.execute("PRAGMA user_version=25")
        database.execute("INSERT INTO metadata VALUES ('schema_version','25')")
        database.execute(
            "INSERT INTO workflow_revisions VALUES (1,'main',1,'f','main.yml','{}','t')"
        )
        database.execute(
            "INSERT INTO requests VALUES ('r1','u','demo',1,'anat','{}',1,NULL,'active','t','t')"
        )

    migrate_database(path, SCHEMA)

    with sqlite3.connect(path) as database:
        database.execute("PRAGMA foreign_keys=ON")
        assert database.execute("SELECT workflow_revision_id FROM requests").fetchall() == [(1,)]
        database.execute(
            "INSERT INTO requests VALUES ('r2','u','demo',NULL,'analyses','{}',1,NULL,"
            "'active','t','t',NULL)"
        )
        with pytest.raises(sqlite3.IntegrityError):
            database.execute(
                "INSERT INTO requests VALUES ('r3','u','demo',9,'anat','{}',1,NULL,"
                "'active','t','t',NULL)"
            )
        with pytest.raises(sqlite3.IntegrityError):
            database.execute(
                "INSERT INTO requests VALUES ('r4',NULL,'demo',1,'anat','{}',1,NULL,"
                "'active','t','t',NULL)"
            )
        assert database.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_drop_not_null_edits_only_the_named_column() -> None:
    database = sqlite3.connect(":memory:")
    database.execute(
        'CREATE TABLE items (id INTEGER PRIMARY KEY, "state" TEXT NOT NULL, '
        "note TEXT NOT NULL DEFAULT 'a,b', CHECK (length(state) > 0))"
    )
    DropNotNull("items", "state").apply(database)
    database.execute("INSERT INTO items(id, state) VALUES (1, NULL)")
    with pytest.raises(sqlite3.IntegrityError):
        database.execute("INSERT INTO items(id, state, note) VALUES (2, 'x', NULL)")
    for column, message in (
        ("state", "not declared NOT NULL"),
        ("id", "primary-key"),
        ("missing", "no single column"),
    ):
        with pytest.raises(ValueError, match=message):
            DropNotNull("items", column).apply(database)

"""A migration must not change what in-flight completions are checked against."""

from __future__ import annotations

import sqlite3

import pytest

from nro.orchestration.migration_inflight import (
    InflightAttemptsChanged,
    check_inflight_attempts,
)


def _registry() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(
        """
        CREATE TABLE work_items (id INTEGER PRIMARY KEY, revision_fingerprint TEXT,
            artifact_fingerprint TEXT, current_generation INTEGER, artifact_state TEXT);
        CREATE TABLE attempts (id INTEGER PRIMARY KEY, work_item_id INTEGER, state TEXT,
            revision_fingerprint TEXT);
        CREATE TABLE attempt_dependencies (attempt_id INTEGER, upstream_work_item_id INTEGER,
            generation INTEGER);
        CREATE TABLE artifact_mutations (work_item_id INTEGER);
        INSERT INTO work_items VALUES (1, 'r1', 'a1', 3, 'fresh'), (2, 'r2', 'a2', 1, 'fresh'),
            (3, 'r3', 'a3', 5, 'stale');
        INSERT INTO attempts VALUES (10, 2, 'running', 'r2'), (11, 3, 'success', 'r3');
        INSERT INTO attempt_dependencies VALUES (10, 1, 3);
        """
    )
    return db


@pytest.mark.parametrize(
    "migration",
    [
        "ALTER TABLE attempts ADD COLUMN probe INTEGER",
        "UPDATE work_items SET artifact_fingerprint='changed' WHERE id=3",
    ],
    ids=["additive", "finished-attempt"],
)
def test_a_migration_that_keeps_the_fence_passes(migration):
    before, after = _registry(), _registry()
    after.execute(migration)

    check_inflight_attempts(before, after)


@pytest.mark.parametrize(
    "migration",
    [
        "UPDATE work_items SET artifact_fingerprint='changed' WHERE id=2",
        "UPDATE work_items SET current_generation=2 WHERE id=2",
        "UPDATE attempts SET revision_fingerprint='other' WHERE id=10",
        "UPDATE work_items SET current_generation=4 WHERE id=1",
        "UPDATE work_items SET artifact_state='stale' WHERE id=1",
        "INSERT INTO artifact_mutations VALUES (1)",
        "DELETE FROM attempts WHERE id=10",
    ],
    ids=[
        "artifact",
        "generation",
        "revision",
        "upstream-generation",
        "upstream-state",
        "mutation",
        "removed",
    ],
)
def test_a_migration_that_changes_the_fence_is_rejected(migration):
    before, after = _registry(), _registry()
    after.execute(migration)

    with pytest.raises(InflightAttemptsChanged) as caught:
        check_inflight_attempts(before, after)
    assert caught.value.attempt_ids == [10]


def test_a_rejected_check_leaves_the_registry_unmigrated(tmp_path):
    from nro.orchestration.registry import Registry
    from nro.orchestration.registry_schema import SCHEMA_VERSION

    registry = Registry.for_project("", bids_root=tmp_path / "BIDS")
    registry.initialize()
    database = registry.paths.database
    with sqlite3.connect(database) as db:
        # Undo the newest migration so the registry has something to migrate.
        db.execute("DROP TABLE request_planning")
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION - 1}")
    calls = []

    def reject(before, after):
        calls.append(
            (
                before.execute("PRAGMA user_version").fetchone()[0],
                after.execute("PRAGMA user_version").fetchone()[0],
            )
        )
        raise InflightAttemptsChanged([7])

    with pytest.raises(InflightAttemptsChanged):
        registry.migrate_schema(validate=reject)

    assert calls == [(SCHEMA_VERSION - 1, SCHEMA_VERSION)]
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION - 1
    assert not list(database.parent.glob("*before-schema*"))
    assert not list(database.parent.glob(".*migrating*"))

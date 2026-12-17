from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from nro.definitions.store import fingerprint
from nro.orchestration.hotfixes import available
from nro.orchestration.hotfixes import v0724_isc_definitions as hotfix

DEFINITION = {
    "tasks": ["story"],
    "stimulus_columns": ["stim_file"],
    "timing_resolution_seconds": 0.1,
}


class _Registry:
    def __init__(self, bids_root: Path, database: sqlite3.Connection) -> None:
        self.paths = SimpleNamespace(bids_root=bids_root)
        self.database = database

    @contextmanager
    def connection(self, *, write: bool = False):
        yield self.database
        if write:
            self.database.commit()


def _database() -> sqlite3.Connection:
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript(
        """
        CREATE TABLE work_items (id INTEGER PRIMARY KEY, module TEXT, project TEXT,
            artifact_state TEXT, artifact_reason TEXT, current_generation INTEGER,
            artifact_fingerprint TEXT, updated_at TEXT);
        CREATE TABLE work_item_payloads (work_item_id INTEGER PRIMARY KEY,
            artifact_contract_json TEXT);
        CREATE TABLE work_item_execution_payloads (work_item_id INTEGER PRIMARY KEY,
            scientific_contract_json TEXT);
        CREATE TABLE completions (work_item_id INTEGER PRIMARY KEY, generation INTEGER,
            artifact_fingerprint TEXT, artifact_contract_json TEXT);
        CREATE TABLE attempts (id INTEGER PRIMARY KEY, work_item_id INTEGER, state TEXT);
        CREATE TABLE work_item_dependencies (work_item_id INTEGER, upstream_work_item_id INTEGER);
        """
    )
    return database


def _item(database, work_item_id, *, state, reason, completed=True, definition=True):
    contract = {"module": "isc", "processing": {"output_metadata": {"layout": "subject-isc-v1"}}}
    scientific = {
        "module": "isc",
        "processing": {"isc_definition": DEFINITION} if definition else {},
    }
    database.execute(
        "INSERT INTO work_items VALUES (?,?,?,?,?,?,?,?)",
        (work_item_id, "isc", "demo", state, reason, 1, fingerprint(contract), "then"),
    )
    database.execute(
        "INSERT INTO work_item_payloads VALUES (?,?)", (work_item_id, json.dumps(contract))
    )
    database.execute(
        "INSERT INTO work_item_execution_payloads VALUES (?,?)",
        (work_item_id, json.dumps(scientific)),
    )
    if completed:
        database.execute(
            "INSERT INTO completions VALUES (?,?,?,?)",
            (work_item_id, 1, fingerprint(contract), json.dumps(contract)),
        )


def test_isc_definition_hotfix_restores_contracts_and_stale_items(tmp_path, monkeypatch) -> None:
    (tmp_path / "bids/demo").mkdir(parents=True)
    database = _database()
    _item(database, 1, state="stale", reason=hotfix._MISSING_DEFINITION)
    _item(database, 2, state="fresh", reason=None)
    _item(database, 3, state="stale", reason="Work-item contract changed")
    _item(database, 4, state="stale", reason=hotfix._MISSING_DEFINITION, definition=False)
    monkeypatch.setattr(hotfix, "_files_unchanged", lambda database, work_item_id: True)
    monkeypatch.setattr(hotfix.dependency_state, "synchronize", lambda database, now: None)
    registry = _Registry(tmp_path / "bids", database)
    assert hotfix.HOTFIX_ID in available()

    preview = hotfix.run(registry, projects=("demo",), execute=False)
    assert not preview.applied and preview.records == 3 + 3 + 1
    assert database.execute("SELECT artifact_state FROM work_items WHERE id=1").fetchone()[0] == (
        "stale"
    )

    hotfix.run(registry, projects=("demo",), execute=True)

    for work_item_id in (1, 2, 3):
        contract = json.loads(
            database.execute(
                "SELECT artifact_contract_json FROM work_item_payloads WHERE work_item_id=?",
                (work_item_id,),
            ).fetchone()[0]
        )
        assert contract["processing"]["isc_definition"] == DEFINITION
        row = database.execute(
            "SELECT w.artifact_fingerprint, c.artifact_fingerprint, c.artifact_contract_json "
            "FROM work_items w JOIN completions c ON c.work_item_id=w.id WHERE w.id=?",
            (work_item_id,),
        ).fetchone()
        assert row[0] == row[1] == fingerprint(contract) == fingerprint(json.loads(row[2]))
    states = dict(database.execute("SELECT id, artifact_state FROM work_items"))
    # Only the item stale for the missing definition is restored.
    assert states == {1: "fresh", 2: "fresh", 3: "stale", 4: "stale"}
    again = hotfix.run(registry, projects=("demo",), execute=False)
    assert again.records == 0

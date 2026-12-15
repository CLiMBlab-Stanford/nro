"""Cached scientific-contract fingerprints for artifact-reuse lookup."""

from __future__ import annotations

import json
import sqlite3

import pytest

from nro.definitions.store import fingerprint
from nro.orchestration import branch_reconciliation
from nro.orchestration.artifact_resolution import closure_fingerprint
from nro.orchestration.branch_reconciliation import candidates_locked, remember_fingerprints
from nro.orchestration.registry_schema import current_schema_sql

NOW = "2026-12-01T00:00:00+00:00"


def _contract(kind: str) -> dict:
    # A module outside the catalog is fingerprinted without canonicalization.
    return {"module": "fixture", "kind": kind}


@pytest.fixture
def db():
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.execute("PRAGMA foreign_keys=ON")
    database.executescript(current_schema_sql())
    database.execute(
        """INSERT INTO module_lineages(id,configuration_class,config_id,config_fingerprint,
               lineage_fingerprint,resolved_yaml,directory_label,created_at)
           VALUES (1,'fixture','main','c','l','{}','main-1',?)""",
        (NOW,),
    )
    for work_item_id, kind, state in ((1, "a", "fresh"), (2, "b", "fresh"), (3, "a", "stale")):
        _insert(database, work_item_id, kind, state)
    return database


def _insert(database, work_item_id: int, kind: str, state: str, project: str = "p") -> None:
    database.execute(
        """INSERT INTO work_items(id,work_item_key,module,module_lineage_id,project,participant,
               entities_json,scope,artifact_state,resource_class,revision_fingerprint,
               artifact_fingerprint,runtime_config_path,output_root,created_at,updated_at,
               current_generation)
           VALUES (?,?,'fixture',1,?,'01','{}','participant',?,'small','r','f','/config',?,?,?,0)""",
        (work_item_id, f"key-{work_item_id}", project, state, f"/out/{work_item_id}", NOW, NOW),
    )
    database.execute(
        "INSERT INTO work_item_payloads VALUES (?,'{}','[]','[]')",
        (work_item_id,),
    )
    database.execute(
        """INSERT INTO work_item_execution(work_item_id,branch,registry_id,logical_key)
           VALUES (?,'main','registry',?)""",
        (work_item_id, f"key-{work_item_id}"),
    )
    database.execute(
        "INSERT INTO work_item_execution_payloads VALUES (?,'{}','{}','{}',?)",
        (work_item_id, json.dumps(_contract(kind))),
    )


def _closure(kind: str) -> str:
    # Candidates match by ancestry; these contracts have no parents.
    return closure_fingerprint(fingerprint(_contract(kind)), {})


def _cached(database) -> dict[int, str]:
    return {
        int(row[0]): str(row[1])
        for row in database.execute("SELECT work_item_id,fingerprint FROM scientific_fingerprints")
    }


def test_cached_lookup_matches_computation_and_skips_recomputation(db) -> None:
    computed: dict = {}
    first = candidates_locked(db, "p", fresh_only=False, computed=computed)
    assert sorted(computed) == [1, 2, 3]
    remember_fingerprints(db, computed)
    assert _cached(db) == {
        1: fingerprint(_contract("a")),
        2: fingerprint(_contract("b")),
        3: fingerprint(_contract("a")),
    }

    computed = {}
    second = candidates_locked(db, "p", fresh_only=False, computed=computed)
    assert computed == {}
    assert second == first

    wanted = {_closure("a")}
    filtered = candidates_locked(db, "p", fresh_only=False, contract_fingerprints=wanted)
    assert [c.evidence["work_item_id"] for c in filtered] == [1, 3]
    fresh = candidates_locked(db, "p", contract_fingerprints=wanted)
    assert [c.evidence["work_item_id"] for c in fresh] == [1]
    assert fresh[0].contract == _contract("a")


def test_contract_writes_and_deletes_invalidate_cached_fingerprints(db) -> None:
    computed: dict = {}
    candidates_locked(db, "p", fresh_only=False, computed=computed)
    remember_fingerprints(db, computed)

    db.execute(
        "UPDATE work_item_execution_payloads SET scientific_contract_json=? WHERE work_item_id=1",
        (json.dumps(_contract("c")),),
    )
    assert 1 not in _cached(db)
    wanted = {_closure("c")}
    [match] = candidates_locked(db, "p", fresh_only=False, contract_fingerprints=wanted)
    assert match.evidence["work_item_id"] == 1

    db.execute("DELETE FROM work_item_execution_payloads WHERE work_item_id=2")
    assert 2 not in _cached(db)
    # Work items are deleted after their execution rows; a cached fingerprint
    # never blocks the deletion.
    remember_fingerprints(db, {3: (fingerprint(_contract("a")), json.dumps(_contract("a")))})
    db.execute("DELETE FROM work_item_execution WHERE work_item_id=3")
    db.execute("DELETE FROM work_items WHERE id=3")
    assert 3 not in _cached(db)


def test_fingerprints_from_other_code_are_recomputed(db, monkeypatch) -> None:
    computed: dict = {}
    candidates_locked(db, "p", fresh_only=False, computed=computed)
    remember_fingerprints(db, computed)

    monkeypatch.setattr(branch_reconciliation, "fingerprint_canonicalization", lambda: "next")
    computed = {}
    candidates_locked(db, "p", fresh_only=False, computed=computed)
    assert sorted(computed) == [1, 2, 3]


def test_contract_changed_after_hashing_is_not_cached(db) -> None:
    computed: dict = {}
    candidates_locked(db, "p", fresh_only=False, computed=computed)
    db.execute(
        "UPDATE work_item_execution_payloads SET scientific_contract_json=? WHERE work_item_id=1",
        (json.dumps(_contract("c")),),
    )
    remember_fingerprints(db, computed)
    assert sorted(_cached(db)) == [2, 3]


def test_lookup_is_limited_to_the_project(db) -> None:
    _insert(db, 4, "a", "fresh", project="other")
    wanted = {_closure("a")}
    computed: dict = {}
    found = candidates_locked(
        db, "p", fresh_only=False, contract_fingerprints=wanted, computed=computed
    )
    assert [c.evidence["work_item_id"] for c in found] == [1, 3]
    assert 4 not in computed


class _Registry:
    """Expose one in-memory database through the registry connection interface."""

    def __init__(self, database) -> None:
        self.database = database

    def connection(self, *, write: bool = False):
        from contextlib import contextmanager

        @contextmanager
        def session():
            yield self.database

        return session()


def test_warm_up_fills_every_entry_in_batches(db) -> None:
    from nro.orchestration.branch_reconciliation import warm_fingerprints

    seen: list[int] = []
    assert warm_fingerprints(_Registry(db), batch_size=2, progress=seen.append) == 3
    assert seen == [2, 3]
    assert sorted(_cached(db)) == [1, 2, 3]
    assert warm_fingerprints(_Registry(db)) == 0


def test_installer_warm_up_skips_foreign_source_and_survives_errors(
    db, monkeypatch, tmp_path, capsys
) -> None:
    from nro.orchestration import artifact_resolution, source_snapshots
    from nro.site import shared_installation

    monkeypatch.setattr(artifact_resolution, "fingerprint_canonicalization", lambda: "running")
    monkeypatch.setattr(source_snapshots, "source_fingerprint", lambda _checkout: "release")
    shared_installation._warm_fingerprints(_Registry(db), tmp_path)
    assert "not running the release source" in capsys.readouterr().out
    assert _cached(db) == {}

    monkeypatch.setattr(source_snapshots, "source_fingerprint", lambda _checkout: "running")

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(branch_reconciliation, "warm_fingerprints", broken)
    shared_installation._warm_fingerprints(_Registry(db), tmp_path)
    assert "boom" in capsys.readouterr().err


def test_publish_warms_fingerprints_with_the_installation_environment(
    monkeypatch, tmp_path, capsys
) -> None:
    import subprocess

    from nro.orchestration.registry import Registry, RegistryPaths
    from nro.site import fingerprint_warmup, shared_installation

    python = tmp_path / "environment" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    registry = Registry(RegistryPaths.for_project("", bids_root=tmp_path / "bids"))
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append((command, kwargs)) or subprocess.CompletedProcess(command, 0)
        ),
    )
    shared_installation._warm_fingerprints_in_environment(
        registry, tmp_path, {"environment": str(python.parents[1])}
    )
    ((command, kwargs),) = calls
    assert command[:4] == [str(python), "-B", "-m", "nro.site.fingerprint_warmup"]
    assert kwargs["env"]["PYTHONPATH"] == str(tmp_path)

    warmed = []
    monkeypatch.setattr(
        shared_installation,
        "_warm_fingerprints",
        lambda reg, checkout: warmed.append((reg.paths, checkout)),
    )
    fingerprint_warmup.main(command[4:])
    assert warmed == [(registry.paths, tmp_path)]

    monkeypatch.setattr(
        subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 3)
    )
    shared_installation._warm_fingerprints_in_environment(
        registry, tmp_path, {"environment": str(python.parents[1])}
    )
    assert "exit status 3" in capsys.readouterr().err


def test_replay_narrows_precompiled_contracts_with_the_specifications():
    from nro.orchestration.branch_reconciliation import narrow_payload

    payload = {
        "terminals": ["a", "b"],
        "specifications": [
            {"key": "root", "dependencies": []},
            {"key": "a", "dependencies": ["root"]},
            {"key": "b", "dependencies": ["root"]},
        ],
        "contracts": {"root": {"r": 1}, "a": {"a": 1}, "b": {"b": 1}},
    }

    # Target "b" finished, so only "a" remains active. Resolution rejects
    # contracts that cover more than the narrowed graph.
    narrowed = narrow_payload(payload, {"a"})

    assert narrowed["terminals"] == ["a"]
    assert [spec["key"] for spec in narrowed["specifications"]] == ["a", "root"]
    assert narrowed["contracts"] == {"a": {"a": 1}, "root": {"r": 1}}
    assert payload["contracts"] == {"root": {"r": 1}, "a": {"a": 1}, "b": {"b": 1}}
    assert narrow_payload({**payload, "contracts": None}, {"a"})["contracts"] is None

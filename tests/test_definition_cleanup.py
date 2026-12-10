"""Removal of editing clutter from definitions stores."""

import fcntl
import importlib
import json
import os

import pytest

from nro.definitions.cleanup import find_clutter, remove_clutter
from nro.definitions.migrations import validate_store_integrity
from nro.definitions.repository import create_store

definition_cli = importlib.import_module("nro.bin.def")


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = create_store(tmp_path / "definitions")
    monkeypatch.setattr(definition_cli.site, "definition_write", _no_lock)
    return root


class _no_lock:
    def __init__(self, path):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _clutter(root):
    workflows = root / "workflows"
    (workflows / ".main_workflow.yml.edit.lock").write_text("")
    (workflows / "main_workflow.yml~").write_text("old")
    (workflows / ".ipynb_checkpoints").mkdir()
    (workflows / ".ipynb_checkpoints/main-checkpoint.yml").write_text("x")
    mine = root / "contrasts/.definition-drafts" / f"user-{os.geteuid()}/lang"
    mine.mkdir(parents=True)
    (mine / "main.yml").write_text("draft")
    other = root / "contrasts/.definition-drafts/user-999999/lang"
    other.mkdir(parents=True)
    (other / "main.yml").write_text("draft")
    legacy = root / "models/lang"
    legacy.mkdir(parents=True)
    (legacy / ".main.yml.edit.lock").write_text("")
    secret = root / "workflows/.definition-secrets"
    secret.mkdir()
    (secret / "token").write_text("secret")


def test_clean_removes_only_recognized_clutter(store):
    _clutter(store)
    found = find_clutter(store)
    kinds = {str(item.path): item.kind for item in found}
    assert kinds == {
        "workflows/.main_workflow.yml.edit.lock": "edit lock",
        "workflows/main_workflow.yml~": "editor backup",
        "workflows/.ipynb_checkpoints": "notebook checkpoint",
        f"contrasts/.definition-drafts/user-{os.geteuid()}": "draft",
        "models/lang/.main.yml.edit.lock": "edit lock",
    }

    removed, kept = remove_clutter(store, found)

    assert len(removed) == 5 and not kept
    assert not (store / "models").exists()
    assert (store / "contrasts/.definition-drafts/user-999999/lang/main.yml").is_file()
    assert (store / "workflows/.definition-secrets/token").is_file()
    validate_store_integrity(store)


def test_other_users_drafts_need_all_users(store):
    _clutter(store)
    paths = {str(item.path) for item in find_clutter(store, all_users=True)}
    assert "contrasts/.definition-drafts/user-999999" in paths


def test_held_edit_locks_are_kept(store):
    lock = store / "workflows/.main_workflow.yml.edit.lock"
    lock.write_text("")
    with lock.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert not find_clutter(store)
    assert [str(item.path) for item in find_clutter(store)] == [str(lock.relative_to(store))]


def test_clean_confirms_before_removing(store, monkeypatch, capsys):
    _clutter(store)
    monkeypatch.setattr(definition_cli, "confirm", lambda question: False)
    definition_cli.main(["clean", str(store)])
    assert "Clean cancelled." in capsys.readouterr().out
    assert (store / "workflows/main_workflow.yml~").exists()

    monkeypatch.setattr(definition_cli, "confirm", lambda question: True)
    definition_cli.main(["clean", str(store)])
    assert "Removed 5 item(s)." in capsys.readouterr().out
    assert not (store / "workflows/main_workflow.yml~").exists()


def test_clean_dry_run_and_json(store, capsys):
    _clutter(store)
    definition_cli.main(["clean", str(store), "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["planned"]) == 5 and payload["removed"] == []
    assert (store / "workflows/main_workflow.yml~").exists()

    with pytest.raises(SystemExit):
        definition_cli.main(["clean", str(store), "--json"])

    definition_cli.main(["clean", str(store), "--force", "--json"])
    assert len(json.loads(capsys.readouterr().out)["removed"]) == 5

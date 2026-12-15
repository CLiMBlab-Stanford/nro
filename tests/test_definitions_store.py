"""External store creation, validation, isolation, and content-based identity."""

import ctypes
import errno
import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from nro.definitions.migrations import refresh_manifest, update_store
from nro.definitions.repository import _publish, create_store, ensure_store, validate_store
from nro.definitions.store import CONFIGURATION_CLASSES, ConfigStore
from nro.modules.contrasts.task_models import load_task_model, scientific_model, select_models
from nro.site import configuration as site
from nro.site.configuration import read_site_definition

main = importlib.import_module("nro.bin.def").main


def test_create_has_only_generic_starters(tmp_path):
    root = create_store(tmp_path / "store")
    counts = validate_store(root)
    assert counts == dict(
        site=1,
        configs=4,
        workflows=5,
        contrasts=0,
        isc=0,
        froi=0,
        event_ids=0,
        event_tsvs=0,
        markup=1,
        hardware_profiles=0,
        bidsify=1,
        scanplan_parsers=1,
        stimuli=0,
        stimulus_annotations=0,
    )
    for kind in CONFIGURATION_CLASSES:
        assert not (root / "configs" / kind / f"main_{kind}.yml").exists()
    for kind in set(CONFIGURATION_CLASSES) - {"networks"}:
        assert (root / "configs" / kind / ".gitkeep").is_file()
    assert not (root / ".git").exists()
    assert (root / ".gitignore").is_file()
    assert read_site_definition(root)[1]["servers"] == {}
    assert (root / "scanplans/parser.py").is_file()
    assert not (root / "scanplans/__pycache__").exists()
    assert select_models(root=root / "contrasts") == {}


@pytest.mark.parametrize("existing", ["empty", "file", "symlink", "store"])
def test_create_never_overwrites(tmp_path, existing):
    path = tmp_path / "store"
    if existing == "empty":
        path.mkdir()
    elif existing == "file":
        path.write_text("keep")
    elif existing == "symlink":
        path.symlink_to(tmp_path / "absent")
    else:
        create_store(path)
    with pytest.raises(FileExistsError):
        create_store(path)


def test_ensure_reuses_without_changing_bytes(tmp_path):
    root = ensure_store(tmp_path / "store")
    config = root / "configs/clean/alternative_clean.yml"
    update_store(root, {config.relative_to(root): b"standardize: false\n"})
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    assert ensure_store(root) == root
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}


@pytest.mark.parametrize(
    "relative,text,match",
    [
        ("configs/clean/bad_clean.yml", "typo: 1\n", "typo"),
        ("configs/clean/bad.yaml", "{}\n", "filename"),
        ("workflows/bad_workflow.yml", "clean: absent\n", "absent"),
        ("contrasts/task/bad.yml", "confounds: [motion]\n", "Unsupported"),
        ("events/task/unindexed.tsv", "onset\tduration\n0\t1\n", "Unindexed"),
        ("bidsify/bad.yml", "{}\n", "requires:"),
    ],
)
def test_validation_checks_all_variants(tmp_path, relative, text, match):
    root = create_store(tmp_path / "store")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    refresh_manifest(root)
    with pytest.raises(ValueError, match=match):
        validate_store(root)


def test_validation_checks_events_and_references(tmp_path):
    root = create_store(tmp_path / "store")
    task = root / "events/task"
    task.mkdir()
    index = {"tasks": ["task"], "files": {"main": {"path": "task/main.tsv", "source_names": []}}}
    (task / "index.yml").write_text(yaml.safe_dump(index))
    refresh_manifest(root)
    with pytest.raises(ValueError, match="missing"):
        validate_store(root)
    (task / "main.tsv").write_text("onset\tduration\n0\t-1\n")
    refresh_manifest(root)
    with pytest.raises(ValueError, match="nonnegative"):
        validate_store(root)
    (task / "main.tsv").write_text("onset\tduration\n0\t1\n")
    refresh_manifest(root)
    assert validate_store(root)["event_tsvs"] == 1


def test_missing_store_fails_but_main_configs_use_packaged_defaults(tmp_path, monkeypatch):
    monkeypatch.setitem(site.DEFAULTS, "definitions", str(tmp_path / "absent"))
    with pytest.raises(ValueError, match="does not exist"):
        ConfigStore()
    root = create_store(tmp_path / "store")
    assert ConfigStore(root).resolve().configurations["clean"].path.name == "main_clean.yml"
    assert ConfigStore(root).load_configuration("clean", "main").values["min_trs"] == 50
    assert ensure_store(root) == root


def test_relocation_preserves_compiled_identities(definitions_fixture, tmp_path):
    copied = tmp_path / "relocated"
    shutil.copytree(definitions_fixture, copied)
    first, second = ConfigStore(definitions_fixture), ConfigStore(copied)
    assert first.resolve().fingerprint == second.resolve().fingerprint
    for kind in CONFIGURATION_CLASSES:
        a, b = first.load_configuration(kind, "main"), second.load_configuration(kind, "main")
        assert a.path == b.path
        assert a.fingerprint == b.fingerprint
        assert a.scientific_fingerprint == b.scientific_fingerprint
    assert scientific_model(
        load_task_model("langlocSN/main", copied / "contrasts")
    ) == scientific_model(load_task_model("langlocSN/main", definitions_fixture / "contrasts"))
    (copied / ".git").mkdir()
    (copied / ".git/HEAD").write_text("ref: refs/heads/development\n")
    assert validate_store(copied)["contrasts"] == 1
    assert first.resolve().fingerprint == second.resolve().fingerprint


def test_cli_does_not_select_created_store(tmp_path, capsys):
    selected = site.definitions_root()
    main(["init", str(tmp_path / "store"), "--json"])
    assert json.loads(capsys.readouterr().out)["contrasts"] == 0
    assert site.definitions_root() == selected
    main(["validate", str(tmp_path / "store")])
    assert "Validated" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["validate", str(tmp_path / "missing")])
    assert error.value.code == 1


def test_bare_apply_adopts_all_valid_direct_changes(tmp_path, monkeypatch, capsys):
    root = create_store(tmp_path / "store")
    site_file = root / "site/site.yml"
    site_file.write_text(site_file.read_text() + "\n")
    monkeypatch.setattr(site, "definitions_root", lambda: root)
    monkeypatch.setattr(site, "installation_record", lambda: {"mode": "personal", "ready": False})
    monkeypatch.setattr(site, "settings", lambda: ({"definitions": str(root)}, root / "site.toml"))

    main(["apply"])

    assert "Updated" in capsys.readouterr().out
    assert validate_store(root)["site"] == 1


def test_shared_filesystem_publication(tmp_path, monkeypatch):
    def unsupported(*args):
        ctypes.set_errno(errno.EINVAL)
        return -1

    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: SimpleNamespace(renameat2=unsupported))
    root = create_store(tmp_path / "store")
    assert validate_store(root)["configs"] == 4
    assert not (root / ".nro-incomplete").exists()
    with pytest.raises(FileExistsError):
        _publish(tmp_path / "anything", root)


def test_publication_without_renameat2_symbol(tmp_path, monkeypatch):
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace())

    root = create_store(tmp_path / "store")

    assert validate_store(root)["configs"] == 4
    assert not (root / ".nro-incomplete").exists()
    with pytest.raises(FileExistsError):
        _publish(tmp_path / "anything", root)


def test_incomplete_publication_is_rejected(tmp_path, monkeypatch):
    root = create_store(tmp_path / "store")
    (root / ".nro-incomplete").touch()
    monkeypatch.setitem(site.DEFAULTS, "definitions", str(root))
    with pytest.raises(ValueError, match="incomplete"):
        ConfigStore()
    with pytest.raises(ValueError, match="incomplete"):
        validate_store(root)


def test_external_symlink_is_rejected(tmp_path):
    root = create_store(tmp_path / "store")
    external = tmp_path / "external.yml"
    external.write_text("{}\n")
    (root / "configs/clean/external_clean.yml").symlink_to(external)
    with pytest.raises(ValueError, match="symlinks"):
        validate_store(root)


def test_generic_path_without_lab(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "LAB", tmp_path / "missing")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert site.settings()[0]["definitions"] == str(tmp_path / "home/nro/definitions")


def test_setup_creates_selected_store_and_preserves_edits(tmp_path, monkeypatch):
    from nro.bin import setup
    from nro.site.setup import save_settings

    root = tmp_path / "definitions"
    license_file = tmp_path / "missing-license"
    save_settings(site.site_file(), {"definitions": str(root), "license": str(license_file)})
    monkeypatch.setattr("nro.site.bootstrap.check_workers", lambda path: None)
    for name in ("install_runtime", "install_images", "install_workbench", "install_templates"):
        monkeypatch.setattr(setup, name, lambda **kwargs: None)
    monkeypatch.setattr(setup, "check_installation", lambda **kwargs: [])
    args = [
        "--resources-only",
        "--maintain",
        "--non-interactive",
        "--offline",
        "--without-oslom",
        "--local",
    ]
    setup.main(args)
    assert not license_file.exists()
    assert validate_store(root)["contrasts"] == 0
    path = root / "configs/clean/development_clean.yml"
    update_store(root, {path.relative_to(root): b"standardize: false\n"})
    setup.main(args)
    assert path.read_text().endswith("standardize: false\n")

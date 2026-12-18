"""Definitions-store migration, integrity, and ownership tests."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from nro.definitions.migrations import (
    LEGACY_MANAGED_NOTICES,
    MANAGED_NOTICE,
    MANIFEST,
    _begin_recovery,
    _manifest_text,
    migrate_store,
    store_lock,
    update_store,
    validate_store_integrity,
)
from nro.definitions.repository import create_store, validate_store


def _files(root: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name != ".nro-definitions.lock"
    }


def test_new_store_is_versioned_and_warns_against_direct_edits(tmp_path):
    root = create_store(tmp_path / "definitions")
    assert (root / MANIFEST).read_text().startswith(MANAGED_NOTICE)
    for path in root.rglob("*"):
        if path.suffix in {".yml", ".yaml", ".py"}:
            text = path.read_text()
            if path.suffix == ".py" and text.startswith("#!"):
                text = text.splitlines(keepends=True)[0] + text.splitlines(keepends=True)[1]
            assert MANAGED_NOTICE in text[: len(MANAGED_NOTICE) + 128]
    validate_store_integrity(root)


def test_new_store_is_group_maintainable_without_adding_read_access(tmp_path):
    root = create_store(tmp_path / "definitions")
    for path in root.rglob("*"):
        if path.is_symlink():
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode & 0o020
        if path.is_dir():
            assert mode & 0o010


def test_schema_two_moves_flywheel_keys_out_of_tracked_site_metadata(tmp_path, monkeypatch):
    from nro.bidsify.credentials import read_key, store_key

    root = create_store(tmp_path / "definitions")
    store_key(root, "cni", "private-key", host="cni.example.org")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 1
    value["bidsify"]["servers"] = {
        "cni": {
            "host": "cni.example.org",
            "credential_env": "CNI_API_KEY",
            "projects": ["lab/study"],
        }
    }
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 1))
    locator = tmp_path / "site.toml"
    locator.write_text(f'definitions = "{root}"\n')
    monkeypatch.setenv("NRO_SITE_CONFIG", str(locator))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    migrated = yaml.safe_load(site.read_text())
    assert migrated["version"] == 6
    assert migrated["bidsify"]["servers"]["cni"] == {
        "host": "cni.example.org",
        "projects": ["lab/study"],
    }
    assert read_key(root, "cni", host="cni.example.org") == "private-key"
    assert ".definition-secrets" not in (root / MANIFEST).read_text()


def test_application_layer_import_precedes_schema_one_site_migration(tmp_path):
    """Match the shared installer's import and migration order for an old store."""
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 1
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 1))
    locator = tmp_path / "site.toml"
    locator.write_text(f'definitions = "{root}"\n')
    checkout = Path(__file__).resolve().parents[1]
    code = """
import importlib.abc
import sys
from pathlib import Path

class RejectApplicationDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.', 1)[0] in {'numpy', 'pandas'}:
            raise ImportError(f'application dependency imported during bootstrap: {fullname}')
        return None

sys.meta_path.insert(0, RejectApplicationDependencies())
from nro.site import installation_layers
from nro.site.setup import migrate_site_configuration

site, checkout, applications = map(Path, sys.argv[1:])
migrate_site_configuration(site)
from nro.orchestration.source_snapshots import SourceStore
SourceStore(applications).capture(checkout)
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(locator),
            str(checkout),
            str(tmp_path / "applications"),
        ],
        cwd=checkout,
        env={
            **os.environ,
            "NRO_EXECUTION_SOURCE_ROOT": str(checkout),
            "NRO_SITE_CONFIG": str(locator),
            "PYTHONPATH": str(checkout),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=True,
    )

    assert yaml.safe_load(site.read_text())["version"] == 6
    validate_store(root, require_site=True)


def test_schema_three_updates_managed_definition_cli_guidance(tmp_path):
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    site_value = yaml.safe_load(site.read_text())
    site_value["version"] = 2
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(site_value, sort_keys=False))
    workflow = root / "workflows/main_workflow.yml"
    workflow.write_text(workflow.read_text().replace(MANAGED_NOTICE, LEGACY_MANAGED_NOTICES[0], 1))
    (root / MANIFEST).write_text(_manifest_text(root, 2))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    assert workflow.read_text().startswith(MANAGED_NOTICE)
    assert LEGACY_MANAGED_NOTICES[0] not in workflow.read_text()


def test_schema_four_removes_site_pycicada_path(tmp_path):
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 2
    value["resources"]["pycicada"] = "/shared/pycicada/bin/cicada-python"
    config = root / "configs/func/legacy_func.yml"
    starter = Path(__file__).parents[1] / "nro/definitions/starters/configs/func/main_func.yml"
    config_value = yaml.safe_load(starter.read_text())
    config_value["cicada_cmd"] = "site:pycicada"
    config.write_text(MANAGED_NOTICE + yaml.safe_dump(config_value, sort_keys=False))
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 3))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    migrated = yaml.safe_load(site.read_text())
    assert migrated["version"] == 6
    assert "pycicada" not in migrated["resources"]
    assert "cicada_cmd" not in yaml.safe_load(config.read_text())


def test_schema_five_defaults_existing_anatomy_to_t2w_synthesis(tmp_path):
    root = create_store(tmp_path / "definitions")
    config = root / "configs/anat/main_anat.yml"
    starter = Path(__file__).parents[1] / "nro/definitions/starters/configs/anat/main_anat.yml"
    value = yaml.safe_load(starter.read_text())
    value.pop("t1w_fallback")
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 4))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    assert yaml.safe_load(config.read_text())["t1w_fallback"] == "synthesize_from_t2w"


def test_schema_six_moves_slurm_and_pool_defaults_into_site_policy(tmp_path):
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 3
    slurm = value.pop("slurm")
    value["execution"].update(
        partition=slurm["partition"],
        viewing_partition=slurm["viewing_partition"],
        account=slurm["account"],
    )
    for key in (
        "concurrency",
        "gpu_concurrency",
        "worker_idle_timeout",
        "worker_drain_minutes",
    ):
        value["execution"].pop(key)
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 5))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    migrated = yaml.safe_load(site.read_text())
    assert migrated["version"] == 6
    assert migrated["execution"]["concurrency"] == 50
    assert migrated["execution"]["gpu_concurrency"] == 1
    # Schema 12 moves the scheduler off the lab's default partition and
    # shortens the former 24-hour default.
    assert migrated["slurm"]["scheduler"] == {
        "partition": "john",
        "time_hours": 8,
        "memory_gb": 8,
        "cpus": 4,
    }
    assert "planner" not in migrated["slurm"]
    assert migrated["slurm"]["worker"] == {
        "time_hours": 24,
        "memory_gb": 32,
        "max_memory_gb": 256,
        "cpus": 2,
    }


def test_schema_seven_removes_retired_neurolit_execution_settings(tmp_path):
    root = create_store(tmp_path / "definitions")
    config = root / "configs/anat/main_anat.yml"
    inherited = root / "configs/anat/fast_anat.yml"
    starter = Path(__file__).parents[1] / "nro/definitions/starters/configs/anat/main_anat.yml"
    value = yaml.safe_load(starter.read_text())
    value["lesion"].update(
        fastsurfer_image="/shared/fastsurfer-lit.sif",
        use_gpu=True,
    )
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    inherited.write_text("surface_reconstruction_engine: fastsurfer\n")
    (root / MANIFEST).write_text(_manifest_text(root, 6))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    lesion = yaml.safe_load(config.read_text())["lesion"]
    assert lesion == {"masker_command": None}
    assert yaml.safe_load(inherited.read_text()) == {"surface_reconstruction_engine": "fastsurfer"}


def test_schema_eight_preserves_named_network_sources(tmp_path):
    root = create_store(tmp_path / "definitions")
    directory = root / "configs/networks"
    main = directory / "main_networks.yml"
    clustering = directory / "clustering_networks.yml"
    dynconn = directory / "dynconn_networks.yml"
    main.write_text(MANAGED_NOTICE + "labeling:\n  enabled: false\n")
    clustering.write_text(MANAGED_NOTICE + "parcellation_strategy: clustering\n")
    dynconn.write_text(MANAGED_NOTICE + "connectivity_source: dynconn\n")
    (root / MANIFEST).write_text(_manifest_text(root, 7))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    assert "connectivity_source" not in yaml.safe_load(main.read_text())
    assert yaml.safe_load(clustering.read_text())["connectivity_source"] == "microparcellation"
    assert yaml.safe_load(dynconn.read_text())["connectivity_source"] == "dynconn"


def test_new_store_clustering_networks_use_dynconn(tmp_path):
    root = create_store(tmp_path / "definitions")
    clustering = root / "configs/networks/clustering_networks.yml"

    assert yaml.safe_load(clustering.read_text())["connectivity_source"] == "dynconn"


def test_schema_nine_moves_planning_into_scheduler_resources(tmp_path):
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 4
    value["slurm"]["scheduler"]["memory_gb"] = 4
    cpus = value["slurm"]["scheduler"]["cpus"]
    value["slurm"]["planner"] = {"time_hours": 24, "memory_gb": 8, "cpus": 2}
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 8))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    migrated = yaml.safe_load(site.read_text())
    assert migrated["version"] == 6
    assert migrated["slurm"]["scheduler"]["memory_gb"] == 8
    assert migrated["slurm"]["scheduler"]["cpus"] == cpus
    assert "planner" not in migrated["slurm"]


@pytest.mark.parametrize(
    ("partition", "time_hours", "expected_partition", "expected_time"),
    [("sphinx", 24, "john", 8), ("other", 24, "", 8), ("sphinx", 12, "john", 12)],
)
def test_schema_twelve_gives_the_scheduler_its_own_partition(
    tmp_path, partition, time_hours, expected_partition, expected_time
):
    root = create_store(tmp_path / "definitions")
    site = root / "site/site.yml"
    value = yaml.safe_load(site.read_text())
    value["version"] = 5
    value["slurm"]["partition"] = partition
    value["slurm"]["scheduler"] = {"time_hours": time_hours, "memory_gb": 8, "cpus": 8}
    site.write_text(MANAGED_NOTICE + yaml.safe_dump(value, sort_keys=False))
    (root / MANIFEST).write_text(_manifest_text(root, 11))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    migrated = yaml.safe_load(site.read_text())
    assert migrated["version"] == 6
    assert migrated["slurm"]["scheduler"] == {
        "partition": expected_partition,
        "time_hours": expected_time,
        "memory_gb": 8,
        "cpus": 8,
    }


def test_direct_changes_are_rejected_but_explicit_apply_can_adopt_them(tmp_path):
    root = create_store(tmp_path / "definitions")
    relative = Path("configs/clean/alternative_clean.yml")
    target = root / relative
    target.write_text("standardize: false\n")
    with pytest.raises(ValueError, match="outside nro"):
        validate_store_integrity(root)
    update_store(
        root,
        {relative: target.read_bytes()},
        validate=lambda candidate: validate_store(candidate, require_site=True),
        adopt_drift=True,
    )
    validate_store_integrity(root)
    assert target.read_text().startswith(MANAGED_NOTICE)


def test_legacy_migration_rewrites_files_in_place_and_is_idempotent(tmp_path):
    root = create_store(tmp_path / "definitions")
    (root / MANIFEST).unlink()
    workflow = root / "workflows/main_workflow.yml"
    workflow.write_text(workflow.read_text().removeprefix(MANAGED_NOTICE))
    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )
    assert workflow.read_text().startswith(MANAGED_NOTICE)
    before = _files(root)
    assert not migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )
    assert _files(root) == before


def test_legacy_migration_ignores_unmanaged_editor_directories(tmp_path):
    root = create_store(tmp_path / "definitions")
    (root / MANIFEST).unlink()
    checkpoint = root / "configs/clean/.ipynb_checkpoints"
    checkpoint.mkdir()
    scratch = checkpoint / "draft.yml"
    scratch.write_text("not: a definition\n")
    checkpoint.chmod(0)
    try:
        assert migrate_store(
            root, validate=lambda candidate: validate_store(candidate, require_site=True)
        )
    finally:
        checkpoint.chmod(0o755)
    assert scratch.read_text() == "not: a definition\n"
    validate_store_integrity(root)


def test_failed_transaction_preserves_store_bytes(tmp_path):
    root = create_store(tmp_path / "definitions")
    before = _files(root)
    with pytest.raises(ValueError, match="typo"):
        update_store(
            root,
            {Path("configs/clean/bad_clean.yml"): b"typo: true\n"},
            validate=lambda candidate: validate_store(candidate, require_site=True),
        )
    assert _files(root) == before


def test_next_writer_recovers_an_interrupted_publication(tmp_path):
    root = create_store(tmp_path / "definitions")
    relative = Path("workflows/main_workflow.yml")
    before = _files(root)
    _begin_recovery(root, {relative, Path(MANIFEST)})
    (root / relative).write_text("corrupt: partial publication\n")
    with store_lock(root):
        pass
    assert _files(root) == before
    validate_store_integrity(root)


def test_branch_install_migrates_only_its_private_layer(tmp_path, monkeypatch):
    from nro.definitions import branch_definitions
    from nro.site import bootstrap

    shared = create_store(tmp_path / "shared")
    parent = create_store(tmp_path / "parent", include_site=False, inherited_site=shared)
    private = create_store(tmp_path / "private", include_site=False, inherited_site=shared)
    (private / MANIFEST).unlink()
    before_shared, before_parent = _files(shared), _files(parent)
    monkeypatch.setattr(
        bootstrap,
        "settings",
        lambda path=None: ({"registry": str(tmp_path / "control"), "definitions": str(shared)}, {}),
    )
    monkeypatch.setattr(branch_definitions, "read_selection", lambda *args: private)
    monkeypatch.setattr(
        branch_definitions,
        "inherited_definitions",
        lambda *args: (private, parent, shared),
    )
    bootstrap.prepare_branch_definitions(
        tmp_path / "site.toml", {"branch": "dev", "registry_id": "branch-id"}
    )
    validate_store_integrity(private)
    assert _files(shared) == before_shared
    assert _files(parent) == before_parent


def test_branch_definition_setup_passes_complete_branch_identity(tmp_path, monkeypatch):
    from nro.definitions import branch_setup as branch_definition_setup

    captured = {}
    monkeypatch.setattr(
        branch_definition_setup,
        "prepare_branch_definitions",
        lambda site, record: captured.update(site=site, record=record),
    )
    checkout = tmp_path / "checkout"

    branch_definition_setup.main(
        [
            "--site",
            str(tmp_path / "site.toml"),
            "--checkout",
            str(checkout),
            "--branch",
            "dev",
            "--registry-id",
            "branch-id",
        ]
    )

    assert captured == {
        "site": tmp_path / "site.toml",
        "record": {
            "checkout": str(checkout.resolve()),
            "branch": "dev",
            "registry_id": "branch-id",
        },
    }


def test_group_maintenance_leaves_compliant_and_secret_paths_unchanged(tmp_path, monkeypatch):
    from nro.definitions.migrations import ensure_group_maintainable

    root = tmp_path / "store"
    (root / "configs").mkdir(parents=True)
    (root / "configs/compliant.toml").write_text("")
    (root / "configs/narrow.toml").write_text("")
    (root / ".definition-secrets/user-1").mkdir(parents=True)
    (root / ".definition-secrets/user-1/key").write_text("")
    (root / ".definition-secrets").chmod(0o770)
    (root / "configs/compliant.toml").chmod(0o664)
    (root / "configs/narrow.toml").chmod(0o644)
    (root / ".definition-secrets/user-1/key").chmod(0o600)
    changed = []
    original = Path.chmod

    def chmod(self, mode, **kwargs):
        # Another member's path rejects chmod even when its mode is already correct.
        if self.name == "compliant.toml" or ".definition-secrets" in self.parts:
            raise PermissionError(1, "Operation not permitted", str(self))
        changed.append(self.name)
        return original(self, mode, **kwargs)

    monkeypatch.setattr(Path, "chmod", chmod)
    ensure_group_maintainable(root)
    assert "narrow.toml" in changed
    assert stat.S_IMODE((root / ".definition-secrets/user-1/key").stat().st_mode) == 0o600


def test_schema_ten_moves_models_into_contrasts(tmp_path):
    root = create_store(tmp_path / "definitions")
    model = root / "models/langloc/main.yml"
    model.parent.mkdir(parents=True)
    text = MANAGED_NOTICE + "contrasts:\n  S-N: S - N\n"
    model.write_text(text)
    (root / MANIFEST).write_text(_manifest_text(root, 9))

    assert migrate_store(root)

    assert (root / "contrasts/langloc/main.yml").read_text() == text
    assert not (root / "models").exists()
    assert (root / "froi").is_dir()


def test_schema_ten_adds_analysis_directories_without_models(tmp_path):
    root = create_store(tmp_path / "definitions")
    shutil.rmtree(root / "contrasts")
    shutil.rmtree(root / "froi")
    (root / MANIFEST).write_text(_manifest_text(root, 9))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    assert (root / "contrasts").is_dir()
    assert (root / "froi").is_dir()


def test_schema_eleven_retires_anatomical_selection_strategy(tmp_path):
    root = create_store(tmp_path / "definitions")
    config = root / "configs/anat/main_anat.yml"
    starter = Path(__file__).parents[1] / "nro/definitions/starters/configs/anat/main_anat.yml"
    text = MANAGED_NOTICE + starter.read_text()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text + "# Selection now lives in markup.\nselection_strategy: first\n")
    (root / MANIFEST).write_text(_manifest_text(root, 10))

    assert migrate_store(
        root, validate=lambda candidate: validate_store(candidate, require_site=True)
    )

    assert config.read_text() == text + "# Selection now lives in markup.\n"

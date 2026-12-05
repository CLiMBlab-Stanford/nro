from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from nro.bin.purge import _purge_work_items
from nro.definitions.migrations import refresh_manifest
from nro.definitions.store import ConfigStore
from nro.orchestration.discovery import register_existing_artifacts
from nro.orchestration.ownership import (
    complete_ownership_records,
    lineage_record_path,
    read_ownership_records,
    work_item_ownership_current,
    work_item_record_path,
    write_work_item_ownership,
)
from nro.orchestration.planner import build_subject_work_items
from nro.orchestration.planning_context import work_item_key
from nro.orchestration.registry import Registry


def _write(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_completion_uses_receipts_from_selected_lineage_root(tmp_path: Path) -> None:
    lineage = {
        "lineage_fingerprint": "same-lineage",
        "directory_label": "current",
        "upstream": [],
    }
    previous = ({"lineage_fingerprint": "same-lineage", "directory_label": "previous"}, tmp_path)
    current = ({"lineage_fingerprint": "same-lineage", "directory_label": "current"}, tmp_path)

    lineages, work_items, errors = complete_ownership_records([lineage], [previous, current])

    assert lineages == [lineage]
    assert work_items == [current]
    assert errors == []


def test_discovery_rejects_duplicate_roots_for_one_lineage(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    subject = bids / "demo/sub-01"
    _write(subject / "anat/sub-01_T1w.nii.gz")
    registry = Registry.for_project("demo", bids_root=bids)
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    work_items = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=bids,
    )
    ids = registry.register_work_items(work_items)
    write_work_item_ownership(registry, ids[work_items[0].key])
    original = lineage_record_path(bids / "demo", "anat", registered.directories["anat"])
    duplicate = lineage_record_path(bids / "demo", "anat", "main-2")
    marker = json.loads(original.read_text())
    marker["directory_label"] = "main-2"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(json.dumps(marker))

    lineages, _work_items, errors = read_ownership_records(bids, ["demo"])

    assert len(lineages) == 1
    assert lineages[0]["directory_label"] == registered.directories["anat"]
    assert any("nondeterministic" in error for error in errors)


def test_receipt_currency_ignores_timestamps_and_detects_changes(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    _write(bids / "demo/sub-01/anat/sub-01_T1w.nii.gz")
    registry = Registry.for_project("demo", bids_root=bids)
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    work_items = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=bids,
    )
    work_item_id = registry.register_work_items(work_items)[work_items[0].key]
    assert not work_item_ownership_current(registry, work_item_id)

    path = write_work_item_ownership(registry, work_item_id)
    receipt = json.loads(path.read_text())
    receipt["recorded_at"] = "2000-01-01T00:00:00+00:00"
    receipt["record_fingerprint"] = "stale"
    path.write_text(json.dumps(receipt))
    assert work_item_ownership_current(registry, work_item_id)

    receipt["scientific_contract"]["contract_schema"] = 0
    path.write_text(json.dumps(receipt))
    assert not work_item_ownership_current(registry, work_item_id)


def _historical_store(tmp_path: Path) -> ConfigStore:
    root = tmp_path / "configs"
    shutil.copytree(ConfigStore().root, root)
    (root / "configs" / "clean" / "retired_clean.yml").write_text(
        yaml.safe_dump({"standardize": False})
    )
    (root / "workflows" / "retired_workflow.yml").write_text(yaml.safe_dump({"clean": "retired"}))
    refresh_manifest(root)
    return ConfigStore(root)


def test_work_item_ownership_survives_removed_workflow(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    subject = bids / "demo" / "sub-01"
    _write(subject / "anat" / "sub-01_T1w.nii.gz")
    _write(subject / "func" / "sub-01_task-rest_run-1_bold.nii.gz")
    _write(subject / "func" / "sub-01_task-rest_run-1_bold.json", "{}")
    store = _historical_store(tmp_path)
    workflow = store.resolve("retired")
    registry = Registry.for_project("demo", bids_root=bids)
    registered = registry.register_workflow(workflow)
    work_items = build_subject_work_items(
        project="demo",
        participant="01",
        module="clean",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=bids,
    )
    work_item_ids = registry.register_work_items(work_items)
    for work_item in work_items:
        write_work_item_ownership(registry, work_item_ids[work_item.key])

    clean = next(work_item for work_item in work_items if work_item.module == "clean")
    marker = lineage_record_path(bids / "demo", "clean", registered.directories["clean"])
    receipt = work_item_record_path(
        bids / "demo",
        "clean",
        registered.directories["clean"],
        "clean",
        clean.key,
    )
    assert marker.is_file()
    assert receipt.is_file()
    marker_document = json.loads(marker.read_text())
    assert marker_document["configuration"]["id"] == "retired"
    assert marker_document["upstream"][0]["configuration_class"] == "func"

    (store.root / "workflows" / "retired_workflow.yml").unlink()
    (store.root / "configs" / "clean" / "retired_clean.yml").unlink()
    registry.reinitialize()
    registry.replace_bids_inventory({"demo": ("01",)})
    result = register_existing_artifacts(
        registry,
        bids_root=bids,
        inventory={"demo": ("01",)},
        store=store,
    )

    rows = {row["work_item_key"]: row for row in registry.work_item_rows()}
    assert clean.key in rows
    assert rows[clean.key]["directory_label"] == registered.directories["clean"]
    assert rows[clean.key]["workflow_ids"] is None
    status = {row["work_item_key"]: row for row in registry.work_item_status_snapshot()}
    assert status[clean.key]["status"] == "Unavailable"
    assert not status[clean.key]["recomputable"]
    assert result.artifacts == len(work_items)
    assert result.unavailable == ()

    _purge_work_items(
        [(registry, [rows[clean.key]])],
        work_root=tmp_path / "work",
        dry_run=False,
    )
    assert not receipt.exists()
    assert not marker.exists()


def test_current_ownership_records_are_portable_and_survive_project_move(
    tmp_path: Path,
) -> None:
    bids = tmp_path / "first" / "bids"
    subject = bids / "demo" / "sub-01"
    _write(subject / "anat" / "sub-01_T1w.nii.gz")
    registry = Registry.for_project("demo", bids_root=bids)
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    work_item = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=registered,
        registry=registry,
        bids_root=bids,
    )[0]
    work_item_id = registry.register_work_items((work_item,))[work_item.key]
    receipt_path = write_work_item_ownership(registry, work_item_id)

    receipt = json.loads(receipt_path.read_text())
    assert receipt["record_version"] == 5
    assert receipt["artifact_contract"]["inputs"] == ["bids:raw:sub-01/anat/sub-01_T1w.nii.gz"]
    assert receipt["artifact_contract"]["output"]["root"].startswith("bids::")
    assert "command" not in receipt["execution"]
    assert receipt["execution"]["module_argv"][0] == "nro.modules.anat"
    assert receipt["execution"]["runtime_configuration"]["container"]["engine"] == {
        "$nro_site_setting": "runtime"
    }
    assert receipt["execution"]["runtime_configuration"]["container"]["image"] == {
        "$nro_container": {"name": "qunex", "version": "1.5.1"}
    }
    assert str(tmp_path) not in receipt_path.read_text()

    moved = tmp_path / "second" / "bids"
    shutil.copytree(bids, moved)
    lineages, records, errors = read_ownership_records(moved, ("demo",))

    assert errors == []
    assert len(lineages) == 1
    assert len(records) == 1
    restored = records[0][0]
    assert restored["artifact_contract"]["inputs"] == [
        str(moved / "demo/sub-01/anat/sub-01_T1w.nii.gz")
    ]
    assert restored["artifact_contract"]["output"]["root"].startswith(
        str(moved / "demo/derivatives/nro")
    )
    from nro.site.configuration import settings

    assert (
        restored["execution"]["runtime_configuration"]["container"]["engine"]
        == settings()[0]["runtime"]
    )
    assert (
        restored["execution"]["runtime_configuration"]["container"]["image"]
        == settings()[0]["qunex"]
    )


def test_planned_work_item_key_uses_stable_lineage_fingerprint(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    subject = bids / "demo" / "sub-01"
    _write(subject / "anat" / "sub-01_T1w.nii.gz")
    workflow = ConfigStore().resolve("main")
    first = Registry.for_project("demo", bids_root=bids, registry_path=tmp_path / "first" / ".nro")
    first_registered = first.register_workflow(workflow)
    first_work_item = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=first_registered,
        registry=first,
        bids_root=bids,
    )[0]

    second = Registry.for_project(
        "demo", bids_root=bids, registry_path=tmp_path / "second" / ".nro"
    )
    with second.connection(write=True) as db:
        db.execute(
            """INSERT INTO module_lineages(
                   configuration_class, config_id, config_fingerprint,
                   lineage_fingerprint, resolved_yaml, directory_label, created_at
               ) VALUES ('clean', 'other', 'other', 'other', '{}', 'other', 'now')"""
        )
    second_registered = second.register_workflow(workflow)
    second_work_item = build_subject_work_items(
        project="demo",
        participant="01",
        module="anat",
        workflow=workflow,
        registered=second_registered,
        registry=second,
        bids_root=bids,
    )[0]

    assert first_registered.lineages["anat"] != second_registered.lineages["anat"]
    assert first_work_item.key == second_work_item.key


def test_work_item_key_retains_pre_terminology_identity() -> None:
    assert work_item_key("demo", "clean", "lineage", "01", {"space": "T1w"}) == (
        "clean:c18c0eeff956df04e4199b78d10fd2c356d919f7fcc58a6db5b994fdbf8e216a"
    )


def test_ownership_scan_reads_site_settings_once(tmp_path: Path, monkeypatch) -> None:
    import nro.site.configuration as configuration

    bids = tmp_path / "bids"
    registry = Registry.for_project("demo", bids_root=bids)
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    for participant in ("01", "02"):
        _write(bids / "demo" / f"sub-{participant}" / "anat" / f"sub-{participant}_T1w.nii.gz")
        work_item = build_subject_work_items(
            project="demo",
            participant=participant,
            module="anat",
            workflow=workflow,
            registered=registered,
            registry=registry,
            bids_root=bids,
        )[0]
        write_work_item_ownership(
            registry, registry.register_work_items((work_item,))[work_item.key]
        )

    reads = []
    original = configuration.read_overrides

    def counting(*args, **kwargs):
        reads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(configuration, "read_overrides", counting)
    _lineages, records, errors = read_ownership_records(bids, ("demo",))

    assert errors == []
    assert len(records) == 2
    assert len(reads) <= 1
    reads.clear()
    configuration.settings()
    assert len(reads) == 1, "the read cache must not outlive the scan"


def _owned_participants(tmp_path: Path, participants: tuple[str, ...]) -> Path:
    bids = tmp_path / "bids"
    registry = Registry.for_project("demo", bids_root=bids)
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    for participant in participants:
        _write(bids / "demo" / f"sub-{participant}" / "anat" / f"sub-{participant}_T1w.nii.gz")
        work_item = build_subject_work_items(
            project="demo",
            participant=participant,
            module="anat",
            workflow=workflow,
            registered=registered,
            registry=registry,
            bids_root=bids,
        )[0]
        write_work_item_ownership(
            registry, registry.register_work_items((work_item,))[work_item.key]
        )
    return bids


def test_ownership_scan_reports_progress_in_sorted_order(tmp_path: Path, monkeypatch) -> None:
    import nro.orchestration.ownership as ownership

    monkeypatch.setattr(ownership, "OWNERSHIP_READ_CHUNK", 2)
    bids = _owned_participants(tmp_path, ("01", "02", "03", "04", "05"))
    calls: list[tuple[int, int]] = []

    _lineages, records, errors = read_ownership_records(
        bids, ("demo",), progress=lambda handled, total: calls.append((handled, total))
    )

    assert errors == []
    assert calls == [(index, 5) for index in range(1, 6)]
    paths = [path for _record, path in records]
    assert paths == sorted(paths)


def test_unreadable_record_is_reported_without_stopping_the_scan(
    tmp_path: Path, monkeypatch
) -> None:
    import nro.orchestration.ownership as ownership

    bids = _owned_participants(tmp_path, ("01", "02", "03"))
    original = ownership._read_record_text
    failed: list[Path] = []

    def flaky(path: Path):
        if not failed:
            failed.append(path)
            return PermissionError("denied")
        return original(path)

    monkeypatch.setattr(ownership, "_read_record_text", flaky)
    calls: list[int] = []

    _lineages, records, errors = read_ownership_records(
        bids, ("demo",), progress=lambda handled, _total: calls.append(handled)
    )

    assert len(records) == 2
    assert len(errors) == 1 and "denied" in errors[0]
    assert calls == [1, 2, 3]

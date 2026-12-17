"""Run the scheduled stages of one reviewed ingestion request."""

import json
import logging
import shutil
from pathlib import Path

from nro.engine.io import atomic_write_text
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step

from .errors import BidsificationError
from .flywheel import FlywheelSource
from .images import command, prepare_images
from .paths import secure_directory
from .publication import inventory, publish
from .review import issues


def _remove_dcm2bids_temporary_output(bids: Path) -> None:
    temporary = bids / "tmp_dcm2bids"
    if not temporary.exists() and not temporary.is_symlink():
        return
    if temporary.is_symlink() or not temporary.is_dir():
        raise BidsificationError("dcm2bids temporary output is not a directory")
    shutil.rmtree(temporary)


def prefix(record: dict, item: dict) -> str:
    """Build a BIDS prefix from the approved acquisition entities."""
    entities = {
        "sub": record["participant"],
        "ses": record["session"],
        **item["entities"],
    }
    return "_".join(
        f"{key}-{entities[key]}"
        for key in ("sub", "ses", "task", "acq", "dir", "run", "echo", "part")
        if key in entities
    )


def convert(record: dict) -> dict:
    """Organize sanitized helper images with dcm2bids and write approved associations."""
    unresolved = issues(record, prepared=True)
    if unresolved:
        return {"state": "needs_input", "issues": unresolved}
    root = Path(record["config"]["staging"]) / record["id"]
    bids = root / "bids"
    if bids.exists():
        if bids.is_symlink():
            raise BidsificationError("BIDS staging cannot be a symlink")
        shutil.rmtree(bids)
    secure_directory(bids)
    acquisitions = {a["id"]: a for a in record["acquisitions"]}
    sbref_owners = {}
    for item in acquisitions.values():
        if item.get("scanplan_include") is False:
            continue
        if item.get("sbref"):
            if item["sbref"] in sbref_owners:
                raise BidsificationError(
                    "A shared SBRef needs an explicit sharing representation; assign distinct references or none"
                )
            sbref_owners[item["sbref"]] = item
    destinations = {}
    for item in acquisitions.values():
        if (
            item.get("scanplan_include") is False
            or item["datatype"] == "ignore"
            or (item["suffix"] == "sbref" and item["id"] not in sbref_owners)
        ):
            continue
        selected = sbref_owners.get(item["id"], item)
        entities = "_".join(
            f"{key}-{selected['entities'][key]}"
            for key in ("task", "acq", "dir", "run", "echo", "part")
            if key in selected["entities"]
        )
        description = {
            "datatype": item["datatype"],
            "suffix": item["suffix"],
            "criteria": {"SidecarFilename": "image.json"},
        }
        if entities:
            description["custom_entities"] = entities
        if selected["entities"].get("task"):
            description["sidecar_changes"] = {"TaskName": selected["entities"]["task"]}
        config = root / f"{item['id']}-dcm2bids.json"
        atomic_write_text(config, json.dumps({"descriptions": [description]}))
        helper = root / "helpers" / item.get("helper", item["id"])
        from dcm2bids.dcm2bids_gen import Dcm2BidsGen

        Dcm2BidsGen(
            dicom_dir=[str(helper)],
            participant=record["participant"],
            session=record["session"],
            config=str(config),
            output_dir=str(bids),
            skip_dcm2niix=True,
            force_dcm2bids=True,
        ).run()
        directory = (
            bids / f"sub-{record['participant']}" / f"ses-{record['session']}" / item["datatype"]
        )
        expected = directory / f"{prefix(record, selected)}_{item['suffix']}.nii.gz"
        if not expected.is_file():
            raise BidsificationError(
                "dcm2bids did not produce the approved filename; publication stopped"
            )
        sidecar = expected.with_name(expected.name[:-7] + ".json")
        metadata = json.loads(sidecar.read_text())
        if item["suffix"] == "bold":
            metadata["NROReferencePolicy"] = "explicit"
            metadata["NROSBRef"] = (
                f"{prefix(record, selected)}_sbref.nii.gz" if item.get("sbref") else None
            )
            metadata["B0FieldSource"] = (
                ["nro" + min(item["fieldmaps"]).replace("-", "")] if item.get("fieldmaps") else []
            )
            if item["events"]:
                shutil.copyfile(
                    item["events"], directory / f"{prefix(record, selected)}_events.tsv"
                )
                if item.get("events_source"):
                    metadata["NROEventsSource"] = item["events_source"]
        atomic_write_text(sidecar, json.dumps(metadata, indent=2))
        destinations[item["id"]] = (expected, sidecar)
    pairs = {}
    for item in acquisitions.values():
        if (
            item.get("scanplan_include") is not False
            and item["suffix"] == "bold"
            and item.get("fieldmaps")
        ):
            group = tuple(sorted(item["fieldmaps"]))
            pairs.setdefault(group, []).append(item["id"])
    used = set()
    for pair, runs in pairs.items():
        if used.intersection(pair):
            raise BidsificationError("A fieldmap belongs to conflicting pairs")
        used.update(pair)
        for key in pair:
            _path, sidecar = destinations[key]
            metadata = json.loads(sidecar.read_text())
            metadata["B0FieldIdentifier"] = "nro" + min(pair).replace("-", "")
            metadata["IntendedFor"] = [
                "bids::" + str(destinations[r][0].relative_to(bids)) for r in runs
            ]
            atomic_write_text(sidecar, json.dumps(metadata, indent=2))
    atomic_write_text(
        bids / "dataset_description.json",
        json.dumps({"Name": record["project"], "BIDSVersion": "1.11.0", "DatasetType": "raw"}),
    )
    _remove_dcm2bids_temporary_output(bids)
    command([*record["config"]["validator"], str(bids)])
    from importlib.metadata import version

    return {
        "state": "awaiting_approval",
        "issues": [],
        "validation": "passed",
        "software": {name: version(name) for name in ("dcm2bids", "pydicom", "nibabel")},
        "output_hashes": inventory(
            bids / f"sub-{record['participant']}" / f"ses-{record['session']}"
        ),
    }


def run_stage(record: dict, registry, *, source=None, branch_paths=None) -> dict:
    """Run one fixed stage; return its next state without asking questions."""
    root = secure_directory(Path(record["config"]["staging"]) / record["id"])
    if record["stage"] in {"inspect", "prepare"}:
        source = source or FlywheelSource(
            record["config"]["servers"][record["server"]],
            server_id=record["server"],
        )
    if record["stage"] == "inspect":
        acquisitions = source.inventory(record["remote_session"])
        return {
            "state": "queued",
            "stage": "prepare",
            "acquisitions": acquisitions,
            "issues": [],
        }
    if record["stage"] == "prepare":
        runner = Runner(
            module_name="Bidsification preparation",
            container=None,
            binds=(),
            logger=logging.getLogger("bidsify"),
        )
        groups = {}
        for item in record["acquisitions"]:
            source_id = item.get("source_id", item["id"])
            groups.setdefault(source_id, []).append(item)
        prepared = {}
        for source_id, items in groups.items():
            if all(
                item["datatype"] == "ignore"
                and item.get("confirmed")
                and not item.get("classification_override")
                for item in items
            ):
                prepared[source_id] = items
                continue

            def action(source_id=source_id, items=items):
                prepared[source_id] = prepare_images(record, items, root / "helpers", source)

            runner.add_step(
                Step.python(
                    name=f"Prepare acquisition {source_id}",
                    action=action,
                    outputs=(root / "helpers" / source_id / ".prepared.json",),
                    force=True,
                )
            )
        runner.execute_graph()
        acquisitions = [item for source_id in groups for item in prepared[source_id]]
        return {
            "state": "needs_input",
            "stage": "convert",
            "acquisitions": acquisitions,
            "issues": issues({**record, "acquisitions": acquisitions}, prepared=True),
        }
    if record["stage"] == "convert":
        return convert(record)
    if record["stage"] == "publish":
        return {"state": "published", **publish(record, registry, branch_paths=branch_paths)}
    raise BidsificationError("Unknown ingestion stage")

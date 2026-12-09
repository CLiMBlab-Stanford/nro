"""Runner graphs for participant fROI work items and dataset-level summaries."""

from __future__ import annotations

import logging
from pathlib import Path

from nro.definitions.store import fingerprint
from nro.engine.io import read_public_json, write_public_json
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step

from .compute import (
    AVERAGE_FOLD,
    VALUE_COLUMNS,
    Inputs,
    Omission,
    participant_values,
    read_table,
    write_table,
)
from .contract import (
    dataset_output_paths,
    froi_output_contract,
    subject_output_paths,
)
from .group import STATISTICS_COLUMNS, group_statistics
from .layout import write_maps

LOG = logging.getLogger("froi")


def _validate(manifest: Path, expected: dict):
    def check() -> tuple[bool, str]:
        try:
            document = read_public_json(manifest)
        except (OSError, TypeError, ValueError):
            return False, "fROI manifest is missing or unreadable."
        current = document.get("complete") is True and document.get("signature") == expected
        return current, "fROI outputs are current." if current else "fROI outputs are outdated."

    return check


def subject_step(
    *,
    identifier: str,
    definition: dict,
    participant: str,
    space: str,
    smoothing: int,
    inputs: Inputs,
    output_root: Path,
    prefix: str,
    block_size: int,
    overwrite: bool = False,
    execution_context: ExecutionContext | None = None,
) -> tuple[Step, Path]:
    """Return the step that measures a participant's fROIs.

    An Omission (for example a non-estimable contrast or a missing network
    label) completes the work item with no value rows and a recorded reason, so
    the dataset step can report it.
    """
    root = output_root if execution_context is None else execution_context.output_path(output_root)
    paths = subject_output_paths(root, prefix)
    masks = root / f"{prefix}_desc-selection_weights.dscalar.nii"
    signature = {
        "froi": identifier,
        "definition": fingerprint(definition),
        "space": space,
        "smoothing": smoothing,
    }
    upstream = tuple(
        path
        for path in (*inputs.contrasts.values(), inputs.networks, inputs.gray_matter)
        if isinstance(path, Path)
    )

    def action() -> None:
        omissions: list[dict] = []
        outputs = {"values": paths["values"]}
        try:
            rows, weights, layout = participant_values(
                definition, participant, inputs, block_size=block_size
            )
            write_maps(masks, list(weights), list(weights.values()), layout)
            outputs["selection_weights"] = masks
        except Omission as omission:
            rows = []
            omissions.append({"participant": participant, "reason": str(omission)})
            masks.unlink(missing_ok=True)
        write_table(paths["values"], rows, VALUE_COLUMNS)
        write_public_json(
            paths["manifest"],
            {
                "complete": True,
                "froi": identifier,
                "definition": definition,
                "space": space,
                "smoothing_fwhm_mm": smoothing,
                "participants": [participant] if rows else [],
                "omissions": omissions,
                "outputs": {name: str(path) for name, path in outputs.items()},
                "inputs": [str(path) for path in upstream],
                "signature": signature,
                "output_metadata_contract": froi_output_contract(),
            },
        )

    step = Step.python(
        name="Measure fROIs",
        inputs=upstream,
        outputs=(paths["manifest"], paths["values"]),
        action=action,
        validate=_validate(paths["manifest"], signature),
        completion_boundary=True,
        force=overwrite,
    )
    return step, paths["manifest"]


def dataset_step(
    *,
    identifier: str,
    definition: dict,
    participants: list[str],
    space: str,
    smoothing: int,
    subject_manifests: dict[str, Path],
    output_root: Path,
    prefix: str,
    overwrite: bool = False,
    execution_context: ExecutionContext | None = None,
) -> tuple[Step, Path]:
    """Return the step that combines participants and tests each parcel."""
    root = output_root if execution_context is None else execution_context.output_path(output_root)
    paths = dataset_output_paths(root, prefix)
    signature = {
        "froi": identifier,
        "definition": fingerprint(definition),
        "space": space,
        "smoothing": smoothing,
        "participants": sorted(participants),
    }
    upstream = tuple(subject_manifests[participant] for participant in sorted(participants))

    def action() -> None:
        rows: list[dict] = []
        omissions: list[dict] = []
        included: list[str] = []
        for participant in sorted(participants):
            manifest = read_public_json(subject_manifests[participant])
            omissions.extend(manifest.get("omissions", []))
            table = Path(manifest["outputs"]["values"])
            if execution_context is not None:
                table = execution_context.input_path(table)
            averaged = [row for row in read_table(table) if row["fold"] == AVERAGE_FOLD]
            if averaged:
                included.append(participant)
            rows.extend(averaged)
        statistics = group_statistics(
            [{**row, "value": float(row["value"])} for row in rows],
            definition["compare"],
            definition["correction"],
        )
        write_table(paths["values"], rows, VALUE_COLUMNS)
        write_table(paths["statistics"], statistics, STATISTICS_COLUMNS)
        write_public_json(
            paths["manifest"],
            {
                "complete": True,
                "froi": identifier,
                "definition": definition,
                "space": space,
                "smoothing_fwhm_mm": smoothing,
                "participants": included,
                "omissions": omissions,
                "outputs": {
                    "values": str(paths["values"]),
                    "statistics": str(paths["statistics"]),
                },
                "signature": signature,
                "output_metadata_contract": froi_output_contract(),
            },
        )

    step = Step.python(
        name="Summarize fROIs across participants",
        inputs=upstream,
        outputs=(paths["manifest"], paths["statistics"], paths["values"]),
        action=action,
        validate=_validate(paths["manifest"], signature),
        completion_boundary=True,
        force=overwrite,
    )
    return step, paths["manifest"]


def build_module(step: Step, *, execution_context: ExecutionContext | None = None) -> Runner:
    """Construct the runner graph for one fROI work item from its step."""
    runner = Runner(
        module_name="froi",
        container=None,
        binds=(),
        logger=LOG,
        execution_context=execution_context,
    )
    runner.add_step(step)
    return runner

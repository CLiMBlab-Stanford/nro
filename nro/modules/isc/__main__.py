"""Command-line entry point for intersubject-correlation work items.

``--participant`` runs one participant's subject work item. A project-scope
mode can be added beside it in `main`.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from nro.definitions.markup import load_source_markup
from nro.definitions.runtime import load_runtime_configuration
from nro.engine.bids import BidsRun, discover_raw_runs
from nro.engine.clean_targets import CleanTarget, expected_clean_target
from nro.engine.cli import stderr
from nro.engine.io import read_public_json, write_public_json
from nro.engine.paths import module_output_roots, work_item_work_dir
from nro.engine.targets import (
    DEFAULT_SMOOTHING_MM,
    DEFAULT_SPACE,
    supported_output_spaces,
)
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step
from nro.orchestration.runtime import (
    load_runtime_workflow_snapshot,
    select_runtime_config,
    selected_configuration_fingerprint,
)
from nro.site.paths import bids_path

from .config import InclusionConfig, InputsConfig, LowRankConfig, ModuleConfig, OutputConfig
from .contract import isc_output_paths, isc_target_location
from .definitions import load_definition, scientific_definition
from .module import build_module
from .planning import run_events

LOG = logging.getLogger("isc")


def make_target_config(
    project: str,
    participant: str,
    isc_id: str,
    config: dict,
    *,
    definition_name: str,
    definition: dict,
    runs: tuple[BidsRun, ...],
    events: tuple[Path | None, ...],
    clean_target: CleanTarget,
    overwrite: bool | None = None,
    execution_context: ExecutionContext | None = None,
) -> ModuleConfig:
    """Resolve one selected target into an executable module configuration."""

    sub_id = f"sub-{participant}"
    output_base, work_base = module_output_roots(
        "isc", isc_id, project=project, execution_context=execution_context
    )
    directory, prefix = isc_target_location(
        output_base, sub_id, definition_name, clean_target.space, clean_target.smoothing_mm
    )
    return ModuleConfig(
        inputs=InputsConfig(
            functional=clean_target.functional,
            temporal_masks=clean_target.temporal_masks,
            run_stems=tuple(run.stem for run in runs),
            run_entities=tuple(dict(run.entities) for run in runs),
            events=events,
            domain=clean_target.domain,
            space=clean_target.space,
            smoothing_mm=clean_target.smoothing_mm,
        ),
        output=OutputConfig(
            directory=directory,
            work_directory=work_item_work_dir(
                "isc",
                work_base / f"isc-{definition_name}",
                sub_id=sub_id,
                space=clean_target.space,
                smoothing_mm=clean_target.smoothing_mm,
            ),
            prefix=prefix,
            overwrite=config["overwrite"] if overwrite is None else overwrite,
        ),
        definition=definition_name,
        tasks=tuple(definition["tasks"]),
        inclusion=InclusionConfig(**config["inclusion"]),
        low_rank_options=LowRankConfig(**config["low_rank_options"]),
        weighting=config["weighting"],
        stimulus_columns=tuple(definition["stimulus_columns"]),
        timing_resolution_seconds=float(definition["timing_resolution_seconds"]),
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the standalone module parser used by orchestration workers."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--participant", help="BIDS participant ID")
    parser.add_argument("-P", "--project", required=True)
    parser.add_argument("-s", "--space", default=DEFAULT_SPACE)
    parser.add_argument("-S", "--smoothing", type=int, default=DEFAULT_SMOOTHING_MM, metavar="MM")
    parser.add_argument("-w", "--workflow", default="main")
    parser.add_argument("--isc", required=True, metavar="NAME", help="isc definition name")
    # Orchestration passes the planned definition so execution does not reread the store.
    parser.add_argument("--definition", help=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    return parser


def participant_runner(
    args: argparse.Namespace, *, execution_context: ExecutionContext | None = None
) -> tuple[Runner, dict[str, Path]]:
    """Build the runner graph of one participant work item without executing it."""

    participant = args.participant.removeprefix("sub-")
    runtime_config = select_runtime_config(
        project=args.project,
        workflow_id=args.workflow,
        configuration_class="isc",
        execution_context=execution_context,
    )
    isc_id, config = load_runtime_configuration(runtime_config, "isc")
    definition = (
        scientific_definition(json.loads(args.definition))
        if args.definition
        else scientific_definition(load_definition(args.isc))
    )
    tasks = set(definition["tasks"])
    snapshot = load_runtime_workflow_snapshot(runtime_config)
    source_subject = (
        Path(bids_path() if execution_context is None else execution_context.paths.bids)
        / args.project
        / f"sub-{participant}"
    )
    markup = load_source_markup(config["markup"], args.project, source_subject)
    runs = tuple(
        run for run in discover_raw_runs(source_subject) if run.entities.get("task") in tasks
    )
    if not runs:
        raise SystemExit(
            f"No source runs of tasks {', '.join(sorted(tasks))} under {source_subject}"
        )
    spaces = supported_output_spaces(
        str(snapshot["configurations"]["anat"]["resolved"]["fsaverage_template"])
    )
    if args.space not in spaces:
        raise SystemExit(
            f"space-{args.space} is not published by func; choose from {', '.join(spaces)}"
        )
    target = expected_clean_target(
        runs,
        space=args.space,
        smoothing_mm=args.smoothing,
        project=args.project,
        clean_id=str(snapshot["configurations"]["clean"]["directory"]),
        execution_context=execution_context,
    )
    cfg = make_target_config(
        args.project,
        participant,
        isc_id,
        config,
        definition_name=args.isc,
        definition=definition,
        runs=runs,
        events=tuple(run_events(run, markup) for run in runs),
        clean_target=target,
        overwrite=True if args.overwrite else None,
        execution_context=execution_context,
    )
    runner = Runner(
        module_name="isc",
        container=None,
        binds=(),
        logger=LOG,
        execution_context=execution_context,
    )
    result = build_module(cfg, runner, completion_boundary=False)
    index = isc_output_paths(cfg.output.directory, cfg.output.prefix, target.domain)["index"]
    listing = result["temporal_factors"]
    fixed_outputs = (result["spatial_factor"], result["manifest"])

    def payload() -> dict[str, object]:
        runs_written = read_public_json(listing)["runs"]
        tables = [path for entry in runs_written for path in (entry["table"], entry["sidecar"])]
        return {
            "manifest_version": 1,
            "module": "isc",
            "participant": f"sub-{participant}",
            "domain": target.domain,
            "space": target.space,
            "smoothing_fwhm_mm": target.smoothing_mm,
            "definition": args.isc,
            "tasks": sorted(tasks),
            "source_runs": [run.stem for run in runs],
            "target_manifest": str(result["manifest"]),
            "public_outputs": [*(str(path) for path in fixed_outputs), *tables],
            "configuration_fingerprint": selected_configuration_fingerprint(),
            "complete": True,
        }

    def validate_index() -> tuple[bool, str]:
        try:
            matches = read_public_json(index) == payload()
        except (OSError, KeyError, TypeError, ValueError):
            matches = False
        return matches, (
            "isc publication index is current."
            if matches
            else "isc publication index is missing or outdated."
        )

    runner.add_step(
        Step.python(
            name="Write isc Publication Index",
            inputs=(*fixed_outputs, listing),
            outputs=(index,),
            force=bool(args.overwrite),
            action=lambda: write_public_json(index, payload()),
            validate=validate_index,
            completion_boundary=True,
        )
    )
    return runner, {**result, "index": index}


def main(
    argv: list[str] | None = None,
    *,
    execution_context: ExecutionContext | None = None,
) -> None:
    """Run one intersubject-correlation work item."""

    args = build_parser().parse_args(argv)
    if execution_context is not None and execution_context.project != args.project:
        raise ValueError("Execution context project differs from the requested project")
    if args.smoothing < 0:
        raise SystemExit("--smoothing must be a nonnegative integer FWHM in mm")
    if not args.participant:
        raise SystemExit("Give --participant")
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    runner, result = participant_runner(args, execution_context=execution_context)
    started = time.perf_counter()
    stderr(f"Running space-{args.space} smoothing-{args.smoothing}mm isc factors\n")
    runner.execute_graph(started_at=started)
    for name, path in result.items():
        print(f"space-{args.space}/smoothing-{args.smoothing}mm/{name}: {path}")


if __name__ == "__main__":
    main()

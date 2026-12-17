"""Map temporal signal-to-noise ratio for one participant and spatial target."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nro.definitions.markup import load_source_markup
from nro.definitions.runtime import load_runtime_configuration
from nro.engine.bids import discover_raw_runs, matches_filter
from nro.engine.paths import module_work_root
from nro.engine.targets import DEFAULT_SMOOTHING_MM, DEFAULT_SPACE
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runtime import select_runtime_config
from nro.site.paths import bids_path, work_path

from .module import run_module


def build_parser() -> argparse.ArgumentParser:
    """Build the work-item parser used by orchestration workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--participant", required=True)
    parser.add_argument("-P", "--project", required=True)
    parser.add_argument("-s", "--space", default=DEFAULT_SPACE)
    parser.add_argument("-S", "--smoothing", type=int, default=DEFAULT_SMOOTHING_MM)
    parser.add_argument("-w", "--workflow", default="main")
    return parser


def main(
    argv: list[str] | None = None, *, execution_context: ExecutionContext | None = None
) -> None:
    """Resolve the workflow snapshot and execute one tSNR work item."""
    args = build_parser().parse_args(argv)
    if execution_context is not None and execution_context.project != args.project:
        raise ValueError("tSNR project differs from its execution context")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    participant = args.participant.removeprefix("sub-")
    runtime = select_runtime_config(
        project=args.project,
        workflow_id=args.workflow,
        configuration_class="tsnr",
        execution_context=execution_context,
    )
    config_id, config = load_runtime_configuration(runtime, "tsnr")
    project_root = (
        Path(bids_path() if execution_context is None else execution_context.paths.bids)
        / args.project
    )
    subject_dir = project_root / f"sub-{participant}"
    load_source_markup(config["markup"], args.project, subject_dir)
    runs = tuple(
        run
        for run in discover_raw_runs(subject_dir)
        if matches_filter(run.entities, config["input_filter"])
    )
    if not runs:
        raise SystemExit(f"No BOLD runs match the tsnr input_filter under {subject_dir}")
    subject = run_module(
        runs=runs,
        participant=participant,
        project_root=project_root,
        func_id=config["func_directory"],
        anat_id=config["anat_directory"],
        config_id=config_id,
        config=config,
        space=args.space,
        smoothing=args.smoothing,
        work_root=module_work_root(
            "tsnr",
            config_id,
            project=args.project,
            work_root=Path(
                work_path() if execution_context is None else execution_context.paths.work
            ),
        ),
        execution_context=execution_context,
    )
    for name, path in subject.items():
        print(f"space-{args.space}/smoothing-{args.smoothing}mm/{name}: {path}")


if __name__ == "__main__":
    main()

"""Command-line selection vocabulary and output primitives."""

import argparse
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import yaml

from nro.engine.bids import matches_selectors, parse_selectors
from nro.engine.patterns import (
    expand_patterns,
    is_pattern,
    matches_any,
    reject_patterns,
    unmatched_patterns,
    validate_patterns,
)
from nro.engine.targets import DEFAULT_SMOOTHING_MM, DEFAULT_SPACE


@lru_cache(maxsize=256)
def _model_source_tasks(identifier: str, path: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    """Read source tasks once for one observed model-definition revision."""
    del path, mtime_ns, size
    from nro.modules.contrasts.task_models import load_task_model, source_tasks

    return source_tasks(load_task_model(identifier), identifier)


@dataclass(frozen=True)
class CoreSelection:
    """Normalized data, workflow, spatial-target, and first-level selectors."""

    participants: tuple[str, ...]
    projects: tuple[str, ...]
    modules: tuple[str, ...]
    workflows: tuple[str, ...]
    runs: dict[str, tuple[str, ...] | None]
    spaces: tuple[str, ...]
    smoothing: tuple[int, ...]
    analyses: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    model_sets: tuple[str, ...] | None = None
    lineages: tuple[str, ...] = ()
    froi: tuple[str, ...] = ()
    froi_sets: tuple[str, ...] | None = None
    isc: tuple[str, ...] = ()
    isc_sets: tuple[str, ...] | None = None

    @property
    def work_item_entities(self) -> dict[str, tuple[str, ...] | None]:
        """Return run and target entity filters used to match work items."""
        entities = dict(self.runs)
        if "task" in entities:
            entities["source_task"] = entities.pop("task")
        if self.spaces:
            entities["space"] = self.spaces
        if self.smoothing:
            entities["smoothing"] = tuple(str(value) for value in self.smoothing)
        if self.models:
            entities["model"] = self.models
        if self.analyses:
            entities["analysis"] = self.analyses
        if self.model_sets:
            from nro.modules.contrasts.task_models import model_ids_in_sets

            entities["model_id"] = model_ids_in_sets(self.model_sets)
        if self.froi or self.froi_sets:
            from nro.modules.froi.planning import select_froi_definitions

            entities["froi"] = tuple(
                select_froi_definitions(froi=self.froi, froi_sets=self.froi_sets)
            )
        if self.isc or self.isc_sets:
            from nro.modules.isc.definitions import select_definitions as select_isc_definitions

            entities["isc"] = tuple(select_isc_definitions(isc=self.isc, isc_sets=self.isc_sets))
        return entities


def matches_work_item_selectors(entities: dict, selectors: dict) -> bool:
    """Match work-item entities, including qualified models resolved from sets."""
    selectors = dict(selectors)
    identifier = f"{entities.get('task', '')}/{entities.get('model', '')}"
    analyses = selectors.pop("analysis", ())
    if analyses and entities.get("analysis", entities.get("task")) not in analyses:
        return False
    source_tasks = selectors.pop("source_task", ())
    if source_tasks:
        available = (entities.get("task"),)
        if entities.get("model") and entities.get("task"):
            identifier = f"{entities['task']}/{entities['model']}"
            try:
                from nro.modules.contrasts.task_models import model_path

                path = model_path(identifier)
                stat = Path(path).stat()
                available = _model_source_tasks(
                    identifier, str(path), stat.st_mtime_ns, stat.st_size
                )
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
                # Removed definitions remain selectable by analysis or
                # qualified model.  The historical task entity is the best
                # available fallback for source-task selection.
                pass
        if not any(matches_any(task, source_tasks) for task in filter(None, available)):
            return False
    models = selectors.pop("model", ())
    if models and entities.get("model") not in models and identifier not in models:
        return False
    return matches_selectors({**entities, "model_id": identifier}, selectors)


def matches_module_lineage(module: str, lineage_id: str, selected: Sequence[str]) -> bool:
    """Match a module-lineage label in bare or module-qualified form."""
    return not selected or lineage_id in selected or f"{module}/{lineage_id}" in selected


def add_core_selection_arguments(
    parser: argparse.ArgumentParser,
    *,
    module_choices: Sequence[str],
    planner_defaults: bool = False,
    default_modules: Sequence[str] = (),
    default_workflow: str = "main",
    module_help: str | None = None,
) -> None:
    """Add the selection options shared by user-facing orchestration tools."""
    parser.add_argument(
        "-p",
        "--participant",
        nargs="+",
        action="extend",
        default=None,
        metavar="ID",
        help="Select BIDS participant IDs; accepts globs and re:REGEX",
    )
    parser.add_argument(
        "-P",
        "--project",
        nargs="+",
        action="extend",
        default=None,
        metavar="PROJECT",
        help="Select projects; accepts globs and re:REGEX",
    )
    parser.add_argument(
        "-m",
        "--module",
        nargs="+",
        action="extend",
        choices=module_choices,
        default=None,
        metavar="MODULE",
        help=module_help
        or (
            "Select one or more modules"
            + ("; defaults to all workflow endpoints" if planner_defaults else "")
        ),
    )
    parser.add_argument(
        "-w",
        "--workflow",
        nargs="+",
        action="extend",
        default=None,
        metavar="WORKFLOW",
        help="Select one or more workflow IDs",
    )
    parser.add_argument(
        "-i",
        "--lineage",
        nargs="+",
        action="extend",
        default=None,
        metavar="ID",
        help="Select module-lineage IDs, optionally as MODULE/ID",
    )
    parser.add_argument(
        "-r",
        "--run",
        nargs="+",
        action="extend",
        default=None,
        metavar="ENTITY=VALUE[,VALUE...]",
        help=(
            "Match BIDS runs; values are comma-delimited alternatives per entity "
            "and accept globs and re:REGEX"
        ),
    )
    parser.add_argument(
        "-s",
        "--space",
        nargs="+",
        action="extend",
        default=None,
        metavar="SPACE",
        help="Select one or more output spaces",
    )
    parser.add_argument(
        "-S",
        "--smoothing",
        nargs="+",
        action="extend",
        type=int,
        default=None,
        metavar="MM",
        help="Select one or more smoothing FWHM values in mm",
    )
    parser.add_argument(
        "--task",
        nargs="+",
        action="extend",
        help="Select source BIDS tasks; accepts globs and re:REGEX",
    )
    parser.add_argument(
        "--analysis",
        nargs="+",
        action="extend",
        help="Select contrasts analysis labels",
    )
    parser.add_argument(
        "--contrasts",
        dest="model",
        nargs="+",
        action="extend",
        metavar="VARIANT",
        help="Select contrasts definitions by variant or ANALYSIS/VARIANT ID",
    )
    parser.add_argument(
        "--contrasts-set",
        dest="model_set",
        nargs="+",
        action="extend",
        metavar="SET",
        help="Select contrasts definition sets; requests default to main unless "
        "--contrasts is given",
    )
    # Legacy spellings of --contrasts and --contrasts-set.
    parser.add_argument("--model", dest="model", nargs="+", action="extend", help=argparse.SUPPRESS)
    parser.add_argument(
        "--model-set", dest="model_set", nargs="+", action="extend", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--froi",
        nargs="+",
        action="extend",
        metavar="ANALYSIS/VARIANT",
        help="Select fROI definitions by ID",
    )
    parser.add_argument(
        "--froi-set",
        nargs="+",
        action="extend",
        help="Select fROI definition sets; requests default to main unless --froi is given",
    )
    parser.add_argument(
        "--isc",
        nargs="+",
        action="extend",
        metavar="NAME",
        help="Select isc definitions by name",
    )
    parser.add_argument(
        "--isc-set",
        nargs="+",
        action="extend",
        metavar="SET",
        help="Select isc definition sets; requests default to main unless --isc is given",
    )
    if planner_defaults:
        parser.set_defaults(
            _planner_defaults=True,
            _default_modules=tuple(default_modules),
            _default_workflow=default_workflow,
        )


def resolve_identifier_patterns(
    projects: tuple[str, ...],
    participants: tuple[str, ...],
    *,
    bids_root: Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Replace project and participant patterns with the BIDS IDs they match.

    Patterns follow ``nro.engine.patterns``. Exact values pass through
    unchanged, and the BIDS root is read only when a pattern is present.
    Participant patterns match participants in the selected projects, or in
    every project when none is selected. Raises ValueError for an invalid
    pattern or one that matches nothing.
    """
    validate_patterns((*projects, *participants))
    project_patterns = any(is_pattern(value) for value in projects)
    participant_patterns = any(is_pattern(value) for value in participants)
    if not (project_patterns or participant_patterns):
        return projects, participants
    if bids_root is None:
        from nro.site.configuration import bids_root as site_bids_root

        bids_root = site_bids_root()
    from nro.orchestration.selection import discover_bids_participants

    available_projects = (
        sorted(path.name for path in bids_root.iterdir() if path.is_dir())
        if bids_root.is_dir()
        else []
    )
    unmatched = list(unmatched_patterns(projects, available_projects))
    if project_patterns:
        projects = expand_patterns(projects, available_projects)
    if participant_patterns:
        searched = projects or available_projects
        available_participants = {
            participant
            for project in searched
            for participant in discover_bids_participants(bids_root / project)
        }
        unmatched.extend(unmatched_patterns(participants, available_participants))
        participants = expand_patterns(participants, available_participants)
    if unmatched:
        raise ValueError(
            f"No BIDS projects or participants under {bids_root} match: " + ", ".join(unmatched)
        )
    return projects, participants


def core_selection(
    args: argparse.Namespace, *, apply_planner_defaults: bool | None = None
) -> CoreSelection:
    """Normalize shared CLI values and parse run selectors.

    ``apply_planner_defaults`` can suppress endpoint, workflow, space, and
    smoothing defaults for modes that select existing registry records.
    """
    planner_defaults = bool(getattr(args, "_planner_defaults", False))
    if apply_planner_defaults is not None:
        planner_defaults = apply_planner_defaults
    smoothing = tuple(
        dict.fromkeys(args.smoothing or ((DEFAULT_SMOOTHING_MM,) if planner_defaults else ()))
    )
    if any(value < 0 for value in smoothing):
        raise ValueError("--smoothing values must be nonnegative integers")
    runs = parse_selectors(args.run)
    tasks = tuple(dict.fromkeys(getattr(args, "task", None) or ()))
    validate_patterns(tasks)
    if tasks:
        if "task" in runs and any(is_pattern(value) for value in (*tasks, *(runs["task"] or ()))):
            raise ValueError("Use either --task or --run task= when selecting tasks by pattern")
        if "task" in runs:
            tasks = tuple(value for value in tasks if value in (runs["task"] or ()))
            if not tasks:
                raise ValueError("--task and --run task= select disjoint tasks")
        runs["task"] = tasks
    reject_patterns(args.space or (), "--space")
    reject_patterns(getattr(args, "analysis", None) or (), "--analysis")
    reject_patterns(getattr(args, "model", None) or (), "--contrasts")
    reject_patterns(getattr(args, "model_set", None) or (), "--contrasts-set")
    reject_patterns(getattr(args, "froi", None) or (), "--froi")
    reject_patterns(getattr(args, "froi_set", None) or (), "--froi-set")
    reject_patterns(getattr(args, "isc", None) or (), "--isc")
    reject_patterns(getattr(args, "isc_set", None) or (), "--isc-set")
    reject_patterns(args.workflow or (), "--workflow")
    reject_patterns(args.lineage or (), "--lineage")
    projects, participants = resolve_identifier_patterns(
        tuple(dict.fromkeys(args.project or ())),
        tuple(dict.fromkeys(value.removeprefix("sub-") for value in (args.participant or ()))),
    )
    return CoreSelection(
        participants=participants,
        projects=projects,
        modules=tuple(
            dict.fromkeys(args.module or (args._default_modules if planner_defaults else ()))
        ),
        workflows=tuple(
            dict.fromkeys(
                args.workflow or ((getattr(args, "_default_workflow"),) if planner_defaults else ())
            )
        ),
        runs=runs,
        spaces=tuple(dict.fromkeys(args.space or ((DEFAULT_SPACE,) if planner_defaults else ()))),
        smoothing=smoothing,
        analyses=tuple(dict.fromkeys(getattr(args, "analysis", None) or ())),
        models=tuple(dict.fromkeys(getattr(args, "model", None) or ())),
        model_sets=tuple(dict.fromkeys(args.model_set))
        if getattr(args, "model_set", None)
        else None,
        lineages=tuple(dict.fromkeys(args.lineage or ())),
        froi=tuple(dict.fromkeys(getattr(args, "froi", None) or ())),
        froi_sets=tuple(dict.fromkeys(args.froi_set)) if getattr(args, "froi_set", None) else None,
        isc=tuple(dict.fromkeys(getattr(args, "isc", None) or ())),
        isc_sets=tuple(dict.fromkeys(args.isc_set)) if getattr(args, "isc_set", None) else None,
    )


def _less_supports_header(less: str) -> bool:
    """Return whether this less executable advertises sticky headers."""
    try:
        result = subprocess.run(
            [less, "--help"],
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return "--header" in ((result.stdout or "") + (result.stderr or ""))


def page_text(
    text: str,
    *,
    use_pager: bool = True,
    header_lines: int = 0,
) -> None:
    """Page text interactively while preserving pipe and automation output."""
    if not use_pager or not sys.stdout.isatty():
        sys.stdout.write(text)
        return
    less = shutil.which("less")
    if less is None:
        sys.stdout.write(text)
        return
    command = [less, "-R", "-S"]
    if header_lines > 0 and _less_supports_header(less):
        command.extend(("--header", str(header_lines)))
    try:
        subprocess.run(command, input=text, text=True, check=False)
    except KeyboardInterrupt:
        pass


def module_target_parser(description: str) -> argparse.ArgumentParser:
    """Build the entry-point parser shared by modules that process one space and smoothing.

    The parser accepts the participant, project, space, smoothing, workflow,
    `--overwrite`, and `--log-level`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-p", "--participant", required=True, help="BIDS participant ID")
    parser.add_argument("-P", "--project", required=True)
    parser.add_argument("-s", "--space", default=DEFAULT_SPACE)
    parser.add_argument("-S", "--smoothing", type=int, default=DEFAULT_SMOOTHING_MM, metavar="MM")
    parser.add_argument("-w", "--workflow", default="main")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    return parser


def start_module_target(args: argparse.Namespace, execution_context=None) -> str:
    """Check a parsed module target request, configure logging, and return the participant label.

    Raises ValueError when `execution_context` belongs to another project and
    SystemExit when the smoothing is negative. The returned label has no
    `sub-` prefix.
    """
    if execution_context is not None and execution_context.project != args.project:
        raise ValueError("Execution context project differs from the requested project")
    if args.smoothing < 0:
        raise SystemExit("--smoothing must be a nonnegative integer FWHM in mm")
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    return args.participant.removeprefix("sub-")


def confirm(question: str) -> bool:
    """Ask a yes/no question on the terminal; only "y" or "yes" confirms.

    End of input or Ctrl-C counts as no. `question` is shown followed by `[y/N]`.
    """
    try:
        response = input(f"{question} [y/N] ")
    except (EOFError, KeyboardInterrupt):
        return False
    return response.strip().lower() in {"y", "yes"}


def stderr(message: str) -> None:
    """Write a message to standard error immediately."""
    sys.stderr.write(message)
    sys.stderr.flush()

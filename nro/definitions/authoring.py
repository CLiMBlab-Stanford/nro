"""Shared authoring interface for analysis definitions, configs, workflows, and markup."""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from nro.definitions.editor import (
    delete_definition,
    read_definition,
    review_definition,
    save_definition,
)
from nro.definitions.markup import compile_markup
from nro.definitions.parsing import parse_mapping
from nro.definitions.store import CONFIGURATION_CLASSES, ConfigStore, validate_config_id
from nro.engine.cli import confirm


@dataclass(frozen=True)
class DefinitionTarget:
    """A validated store identifier and its publication path."""

    kind: str
    identifier: str
    path: Path
    configuration_class: str | None = None


ANALYSIS_MODULES = ("contrasts", "froi")
"""Modules whose analyses are definitions addressed as ANALYSIS/VARIANT."""

FROI_DRAFT = """\
# Select locations from a network map (or contrast:ANALYSIS/VARIANT:CONTRAST),
# then measure each evaluation map in the selected locations.
select:
  source: network:lang
  # Network sources default to r > 0.5, relaxed to keep at least 1% of each region:
  # criterion: {threshold: {value: 0.5, minimum_percent: 1}}
evaluate:
  - contrast:ANALYSIS/VARIANT:CONTRAST
# parcels: language        # optional: language | md | tom
froi_set: [main]
"""


def definition_target(store: ConfigStore, kind: str, identifier: str) -> DefinitionTarget:
    """Resolve an authoring ID without requiring an existing file."""
    if kind == "contrasts":
        from nro.modules.contrasts.task_models import model_path

        identifier = identifier if "/" in identifier else f"{identifier}/main"
        return DefinitionTarget(kind, identifier, model_path(identifier, store.root / "contrasts"))
    if kind == "froi":
        from nro.modules.froi.definitions import definition_path

        identifier = identifier if "/" in identifier else f"{identifier}/main"
        return DefinitionTarget(kind, identifier, definition_path(identifier, store.root / "froi"))
    if kind == "workflow":
        identifier = validate_config_id(identifier, kind="workflow")
        return DefinitionTarget(
            kind, identifier, store.root / "workflows" / f"{identifier}_workflow.yml"
        )
    if kind == "markup":
        identifier = validate_config_id(identifier, kind="markup")
        return DefinitionTarget(
            kind, identifier, store.root / "markup" / f"{identifier}_markup.yml"
        )
    if kind != "config" or len(identifier.split("/")) != 2:
        raise ValueError("Config definitions require a class and an ID")
    configuration_class, config_id = identifier.split("/")
    if configuration_class not in CONFIGURATION_CLASSES:
        raise ValueError(f"Choose a configuration class from {', '.join(CONFIGURATION_CLASSES)}")
    config_id = validate_config_id(config_id, kind="configuration")
    return DefinitionTarget(
        kind,
        f"{configuration_class}/{config_id}",
        store.configs / configuration_class / f"{config_id}_{configuration_class}.yml",
        configuration_class,
    )


def validate_definition(store: ConfigStore, target: DefinitionTarget, text: str) -> None:
    """Validate staged YAML without changing the store or registry.

    Use the same compiler as ordinary loading for configs and workflows.
    Data-dependent estimability and scientific suitability require
    separate review and are not established by this validation.
    """
    try:
        value = parse_mapping(text, source=str(target.path))
        if target.kind == "contrasts":
            from nro.modules.contrasts.task_models import validate_task_model

            validate_task_model(value)
        elif target.kind == "froi":
            from nro.modules.froi.definitions import validate_definition as validate_froi

            validate_froi(value)
        elif target.kind == "workflow":
            store.resolve(target.identifier, document=value)
        elif target.kind == "markup":
            compile_markup(value, source=target.path)
        else:
            config_id = target.identifier.split("/")[1]
            store.load_configuration(target.configuration_class, config_id, document=value)
    except (yaml.YAMLError, OSError, TypeError, KeyError) as error:
        raise ValueError(str(error)) from error


def _choose_column(columns: tuple[str, ...]) -> str:
    print("Possible condition columns: " + ", ".join(columns))
    return input("Condition column: ").strip()


def _draft(store: ConfigStore, target: DefinitionTarget, args: argparse.Namespace) -> str:
    if args.source:
        source = definition_target(store, target.kind, args.source)
        if source.configuration_class != target.configuration_class:
            raise ValueError("--from must use the same configuration class")
        text = source.path.read_text(encoding="utf-8")
        validate_definition(store, source, text)
        if target.kind == "contrasts":
            value = parse_mapping(text, source=str(source.path))
            value.pop("model_set", None)
            value["contrasts_set"] = []
            return yaml.safe_dump(value, sort_keys=False)
        if target.kind == "froi":
            value = parse_mapping(text, source=str(source.path))
            value["froi_set"] = []
            return yaml.safe_dump(value, sort_keys=False)
        if target.kind == "workflow":
            return yaml.safe_dump(store.resolve(source.identifier).selections, sort_keys=False)
        if target.kind != "config" or source.identifier.split("/")[1] != "main":
            return text
    if target.kind == "config":
        defaults = store.configuration_path(target.configuration_class, "main").read_text()
        return (
            "# Add overrides below. Omitted settings follow this class's main config.\n"
            "\n# Current main defaults (reference only):\n"
            + "".join(f"# {line}\n" for line in defaults.splitlines())
        )
    if target.kind == "workflow":
        return yaml.safe_dump({name: "main" for name in CONFIGURATION_CLASSES}, sort_keys=False)
    if target.kind == "markup":
        return "{}\n"
    if target.kind == "froi":
        return FROI_DRAFT
    from nro.engine.cli import resolve_identifier_patterns
    from nro.modules.contrasts.authoring import discover_event_files, model_draft
    from nro.site.configuration import bids_root

    analysis = target.identifier.split("/")[0]
    tasks = tuple(dict.fromkeys(args.task or (analysis,)))
    projects, participants = (
        ((), ())
        if args.events
        else resolve_identifier_patterns(
            tuple(dict.fromkeys(args.project or ())),
            tuple(dict.fromkeys(value.removeprefix("sub-") for value in args.participant or ())),
            bids_root=bids_root(),
        )
    )
    paths = args.events or tuple(
        dict.fromkeys(
            path
            for task in tasks
            for path in discover_event_files(
                task,
                bids_root(),
                projects=projects,
                participants=participants,
            )
        )
    )
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    return model_draft(
        paths,
        conditions=args.conditions,
        annotation=getattr(args, "annotation", None),
        source_tasks=tasks if tasks != (analysis,) else (),
        choose=_choose_column if interactive else None,
    )


def _parsed_identifier(args: argparse.Namespace) -> str:
    """Return the canonical internal identifier for typed CLI arguments."""
    if args.kind == "module":
        return f"{args.module}/{args.config_id}"
    if args.kind in ANALYSIS_MODULES:
        return f"{args.analysis}/{args.variant}"
    return args.identifier


def _source_identifier(target: DefinitionTarget, parts: list[str]) -> str:
    """Resolve ``--from`` arguments relative to the selected definition kind."""
    if target.kind == "config":
        if len(parts) != 1:
            raise ValueError("Config --from requires one ID from the same configuration class")
        return f"{target.configuration_class}/{parts[0]}"
    if target.kind in ANALYSIS_MODULES:
        if len(parts) not in {1, 2}:
            raise ValueError("--from requires ANALYSIS and optional VARIANT")
        return f"{parts[0]}/{parts[1] if len(parts) == 2 else 'main'}"
    if len(parts) != 1:
        raise ValueError(f"{target.kind.capitalize()} --from requires one ID")
    return parts[0]


def build_parser(action: str, *, prog: str) -> argparse.ArgumentParser:
    """Build typed edit or removal parsers."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Edit or create an analysis, module configuration, workflow, or markup definition."
            if action == "edit"
            else "Remove an analysis, module configuration, workflow, or markup definition."
        ),
    )
    commands = parser.add_subparsers(dest="kind", required=True)
    for kind in (*ANALYSIS_MODULES, "module", "workflow", "markup"):
        command = commands.add_parser(kind)
        if kind == "module":
            command.add_argument("module", choices=CONFIGURATION_CLASSES, metavar="MODULE")
            command.add_argument("config_id", metavar="ID")
        elif kind in ANALYSIS_MODULES:
            command.add_argument("analysis", metavar="ANALYSIS")
            command.add_argument("variant", nargs="?", default="main", metavar="VARIANT")
        elif kind == "markup" and action == "edit":
            command.add_argument("identifier", nargs="?", default="main", metavar="ID")
        else:
            command.add_argument("identifier", metavar="ID")
        if action == "edit":
            command.add_argument(
                "--file", type=Path, help="Use a local YAML file instead of an editor"
            )
            command.add_argument(
                "--from",
                dest="source",
                nargs="+",
                metavar="ID",
                help="Start from another definition of the same kind",
            )
            command.add_argument(
                "--output", type=Path, help="Write a local draft without registration or an editor"
            )
            if kind == "contrasts":
                command.add_argument(
                    "--task",
                    nargs="+",
                    action="extend",
                    help="Discover events for these source BIDS tasks",
                )
                command.add_argument("-P", "--project", nargs="+", action="extend")
                command.add_argument("-p", "--participant", nargs="+", action="extend")
                command.add_argument(
                    "--events",
                    nargs="+",
                    type=Path,
                    help="Infer a contrasts definition from these event files",
                )
                command.add_argument(
                    "--conditions", help="Event column to use as categorical conditions"
                )
                command.add_argument(
                    "--annotation",
                    help="Draft from this stimulus annotation instead of the run events",
                )
        else:
            command.add_argument(
                "-y", "--yes", action="store_true", help="Remove without confirmation"
            )
    return parser


def _configuration_ids(store: ConfigStore, configuration_class: str) -> tuple[str, ...]:
    """Return active configuration IDs for one class, including packaged main."""
    suffix = f"_{configuration_class}.yml"
    identifiers = {"main"}
    for root in store.roots:
        directory = root / "configs" / configuration_class
        identifiers.update(
            path.name.removesuffix(suffix)
            for path in directory.glob(f"*{suffix}")
            if path.is_file()
        )
    return tuple(sorted(identifiers))


def _store_validator(
    store: ConfigStore, target: DefinitionTarget, *, deleting: bool = False
) -> Callable[[Path], None]:
    """Validate the edited definition and definitions that depend on it."""
    inherited = store.roots[1:]

    def validate(candidate: Path) -> None:
        active = ConfigStore(roots=(candidate, *inherited))
        staged = definition_target(active, target.kind, target.identifier)
        if target.kind == "contrasts":
            if not deleting or staged.path.is_file():
                from nro.modules.contrasts.task_models import load_task_model, scientific_model

                scientific_model(load_task_model(target.identifier, candidate / "contrasts"))
            return
        if target.kind == "froi":
            from nro.modules.froi.definitions import select_definitions

            # Selecting every definition validates each one and rejects colliding labels.
            if (candidate / "froi").is_dir():
                select_definitions(froi_sets=(), root=candidate / "froi")
            return
        if target.kind == "workflow":
            if not deleting or target.identifier in active.workflow_ids():
                active.resolve(target.identifier)
            if target.identifier == "main":
                active.resolve("main")
            return
        if target.kind == "markup":
            from nro.definitions.markup import MarkupStore

            markup = MarkupStore(roots=active.roots)
            if not deleting or any(
                (root / "markup" / f"{target.identifier}_markup.yml").is_file()
                for root in active.roots
            ):
                markup.load(target.identifier)
            # Every configuration resolves its markup reference while loading.
            for configuration_class in CONFIGURATION_CLASSES:
                for config_id in _configuration_ids(active, configuration_class):
                    active.load_configuration(configuration_class, config_id)
            return
        configuration_class = target.configuration_class
        config_id = target.identifier.split("/", 1)[1]
        active_ids = _configuration_ids(active, configuration_class)
        if not deleting or config_id in active_ids:
            active.load_configuration(configuration_class, config_id)
        if config_id == "main":
            for candidate_id in active_ids:
                active.load_configuration(configuration_class, candidate_id)
        # A configuration can affect workflow-wide constraints, including the
        # requirement that all selected modules use the same markup.
        active.resolve("main")
        for workflow_id in active.workflow_ids():
            active.resolve(workflow_id)

    return validate


def _delete(store: ConfigStore, target: DefinitionTarget, expected: bytes, *, yes: bool) -> None:
    print(f"Delete {target.kind} {target.identifier}: {target.path}")
    if target.kind == "config":
        config_id = target.identifier.split("/")[1]
        if config_id == "main":
            print("The class will inherit its packaged main configuration after deletion.")
        else:
            references = []
            for path in sorted((store.root / "workflows").glob("*_workflow.yml")):
                try:
                    value = parse_mapping(path.read_text(encoding="utf-8"), source=str(path))
                except (ValueError, yaml.YAMLError) as error:
                    raise ValueError(
                        f"Cannot check workflow references in {path}: {error}"
                    ) from error
                if value.get(target.configuration_class, "main") == config_id:
                    references.append(path.name.removesuffix("_workflow.yml"))
            if references:
                print(
                    "Warning: these workflows will not resolve until the config is restored "
                    "or their selections change: " + ", ".join(references)
                )
    if target.kind == "workflow" and target.identifier == "main":
        print("Warning: default requests will need this workflow to be recreated.")
    print(
        "Only this definition will be removed. Derivatives, logs, registry records, and workers are unchanged."
    )
    print("Deleting a shared definition may affect later requests and artifact assessments.")
    if not yes:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError("Deletion requires interactive confirmation or --yes")
        if not confirm("Delete this definition?"):
            print("Cancelled; the stored definition is unchanged.")
            return
    backup = delete_definition(
        target.path,
        expected=expected,
        store_root=store.root,
        validate_store=_store_validator(store, target, deleting=True),
    )
    print(
        f"Removed {target.path}\nRecovery copy: {backup} (temporary; copy elsewhere to retain it)"
    )


def main(action: str, argv: list[str] | None = None, *, prog: str) -> None:
    """Manage a definition without changing scientific work or registry state."""
    parser = build_parser(action, prog=prog)
    args = parser.parse_args(argv)
    try:
        if getattr(args, "file", None):
            args.file = args.file.expanduser()
        # Publication validates the complete store under its write lock. Avoid
        # hashing every definition merely to prepare a private editor draft.
        store = ConfigStore(verify_integrity=False)
        definition_kind = "config" if args.kind == "module" else args.kind
        target = definition_target(store, definition_kind, _parsed_identifier(args))
        if not target.path.resolve().is_relative_to(store.root):
            raise ValueError("Definition path escapes the selected store through a symbolic link")
        expected = read_definition(target.path)
        if action == "rm":
            if expected is None:
                raise ValueError(f"Definition does not exist: {target.path}")
            _delete(store, target, expected, yes=args.yes)
            return
        discovery = any(
            getattr(args, name, None)
            for name in ("task", "events", "conditions", "project", "participant")
        )
        if args.source and args.file:
            raise ValueError("Use either --from or --file")
        if (args.source or args.file) and discovery:
            raise ValueError("Event discovery options cannot be combined with --from or --file")
        if getattr(args, "events", None) and any(
            getattr(args, name, None) for name in ("project", "participant")
        ):
            raise ValueError("Use --events or BIDS discovery selectors, not both")
        if args.output and args.file:
            raise ValueError("--output cannot be combined with --file")
        if expected is not None and (args.source or args.output or discovery):
            raise ValueError("Initialization options apply only when creating a missing definition")
        if args.source:
            args.source = _source_identifier(target, args.source)
        if getattr(args, "events", None):
            args.events = [path.expanduser() for path in args.events]
        if expected is not None:
            initial = expected.decode("utf-8")
        elif args.file:
            initial = ""
        else:
            initial = _draft(store, target, args)

        def validate(text: str) -> None:
            validate_definition(store, target, text)

        if args.output:
            validate(initial)
            output = args.output.expanduser().absolute()
            if output.resolve().is_relative_to(store.root):
                raise ValueError(
                    "--output must be outside the selected store; omit it to register a definition"
                )
            save_definition(output, initial, expected=None)
            print(f"Draft written to {output}; not registered.")
            return
        review_definition(
            target.path,
            initial,
            expected=expected,
            validate=validate,
            source=args.file,
            store_root=store.root,
            validate_store=_store_validator(store, target),
        )
    except (KeyboardInterrupt, EOFError):
        print("Cancelled; no definition was changed.", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, ValueError, yaml.YAMLError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{prog}: {error}\n")

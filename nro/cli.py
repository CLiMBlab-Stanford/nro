"""Installed command dispatcher for nro's user-facing executables."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from collections.abc import Callable

import nro.bin
from nro.versioning import application_version

COMMAND_HELP = {
    "release": "Inspect installed releases or perform manual release maintenance.",
    "branch": "Register branches and locate their shared scientific registries.",
    "bidsify": "Download, review, convert, and approve BIDS sessions.",
    "def": "Edit, list, remove, and validate definitions.",
    "find": "List source BIDS images that match entity selectors.",
    "freshen": "Re-attest unchanged derivatives after an erroneous rebuild.",
    "fw": "Manage private Flywheel credentials for configured servers.",
    "get": "Read site settings (compatibility alias for `nro site get`).",
    "hotfix": "Apply a release-scoped repair for an identified historical defect.",
    "gc": "Remove unclaimed files from nro derivative namespaces.",
    "methods": "Write a referenced methods section for a workflow's module lineages.",
    "contrasts": "Inspect, validate, register, and compile contrasts definitions.",
    "models": "Deprecated alias for `nro contrasts`.",
    "migrate": "Preview or apply explicit metadata representation migrations.",
    "setup": "Set up dependencies or connect to a shared installation.",
    "install": "Rerun this installation's ./install, with --upgrade to move to the newest release.",
    "paths": "Manage site settings (compatibility alias for `nro site`).",
    "doctor": "Check dependencies and site access.",
    "help": "Show task guides or the current reference for an installed command.",
    "dev": "Run validation selected from the current development sphere.",
    "log": "Browse work-item or worker logs.",
    "publish": "Publish a completed request as a standalone derivative dataset.",
    "promote": "Accept equivalent development artifacts after an approved merge.",
    "project": "Rename BIDS projects across nro-managed storage and state.",
    "purge": "Remove nro-controlled derivatives and logs.",
    "qc": "Run an ad hoc quality control.",
    "run": "Plan work and supply the shared worker pool.",
    "start": "Start the shared scheduler without requesting scientific work.",
    "set": "Update site settings (compatibility alias for `nro site set`).",
    "site": "Inspect and update durable site-wide configuration.",
    "status": "Report derivative status.",
    "tasks": "Count source BIDS BOLD runs by task ID.",
    "stimuli": "Publish stimulus annotations to the catalog and copy them into projects.",
    "study": "Create, check, and run study analyses.",
    "stop": "Cancel derivative demand or stop workers.",
    "scene": "Create combined Workbench scenes from completed derivatives.",
    "render": "Render selected Workbench maps as image files.",
    "wb_view": "Run the site's Workbench viewer with unmodified arguments.",
    "viz": "Serve completed surface derivatives to a web browser.",
}

CENTRAL_ONLY_COMMANDS = frozenset({"hotfix", "migrate", "project", "release"})


def available_commands() -> tuple[str, ...]:
    """Return exactly the executable module names present in ``nro.bin``."""
    return tuple(
        sorted(
            module.name
            for module in pkgutil.iter_modules(nro.bin.__path__)
            if not module.name.startswith("_")
        )
    )


def build_parser(*, prog: str = "nro") -> argparse.ArgumentParser:
    """Construct the command dispatcher from public nro.bin executables."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run and inspect nro derivative workflows.",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {application_version()}",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for command in available_commands():
        commands.add_parser(
            command,
            add_help=False,
            help=COMMAND_HELP.get(command, f"Run the {command} command."),
        )
    return parser


def _command_main(command: str) -> Callable[..., None]:
    module = importlib.import_module(f"nro.bin.{command}")
    implementation = getattr(module, "main", None)
    if not callable(implementation):
        raise RuntimeError(f"nro.bin.{command} does not define a callable main()")
    return implementation


def _exit_on_termination_signals() -> None:
    """Turn SIGTERM and SIGHUP into SystemExit so cleanup code runs.

    Python's default action ends the process without unwinding, which leaves
    held locks for later recovery. Commands that install their own handlers
    replace these.
    """
    import signal

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) is signal.SIG_DFL:
            signal.signal(signum, terminate)


def main(argv: list[str] | None = None, *, prog: str = "nro") -> None:
    """Dispatch argv to a user command; unknown commands exit with a parser error."""
    values = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser(prog=prog)
    if not values or values[0] in {"-h", "--help", "-v", "--version"}:
        parser.parse_args(values)
        return

    from nro.site.runtime_requirements import require_current_runtime

    require_current_runtime()

    _exit_on_termination_signals()
    command = values.pop(0)
    if command not in available_commands():
        parser.error(f"unknown command {command!r}; choose from " + ", ".join(available_commands()))
    from nro.site.configuration import installation_record

    if installation_record().get("mode") == "branch" and command in CENTRAL_ONLY_COMMANDS:
        if "-h" not in values and "--help" not in values:
            parser.error(
                f"{command} requires the central/main installation; a development installation does not grant maintenance authority"
            )
    from nro.orchestration.errors import SchedulerError

    try:
        _command_main(command)(values, prog=f"{prog} {command}")
    except SchedulerError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()

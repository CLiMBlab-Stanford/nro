"""Build an nro application environment from the isolated installer environment."""

import argparse
import fcntl
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from nro.orchestration.control_paths import ControlPaths
from nro.site import user_launcher
from nro.site.bootstrap_dependencies import (
    PYTHON_VERSION,
    UV_VERSION,
    activate_target,
    bootstrap_target,
    prepare_target,
)
from nro.site.configuration import default_personal_site, settings

ROOT = Path(__file__).resolve().parents[2]
RECORD = ".nro-installation.json"


def write_record(path: Path, record: dict) -> None:
    """Atomically publish an installation record and sync its directory."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(record, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.chmod(0o644)
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def maintenance_lock(root: Path, mode: str):
    """Hold the checkout maintenance lock and apply its installation umask."""
    with (root / ".nro-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = os.umask(0o022) if mode == "shared" else None
        try:
            yield
        finally:
            if previous is not None:
                os.umask(previous)


def check_workers(site: Path) -> None:
    """Block maintenance unless recorded workers and allocations have ended."""
    values = settings(path=site)[0]
    paths = ControlPaths(Path(values["registry"]))
    paths.require_current_layout()
    database = paths.database
    if not database.exists():
        return
    from nro.orchestration.scheduler_bus import read_active, read_snapshot

    active = read_active(paths.root)
    snapshot = read_snapshot(paths.root)
    if snapshot is not None:
        if active is not None:
            raise RuntimeError("Stop or drain the shared worker pool before maintenance.")
        workers = [
            row
            for row in snapshot.get("workers", ())
            if row["state"] in {"idle", "running", "draining", "shutdown_requested"}
        ]
        submissions = list(snapshot.get("submissions", ()))
        # A controller can fail after reserving a submission but before sbatch
        # returns its job ID. Once its lease is gone, those unbound records do
        # not describe processes that maintenance must wait for.
        records = [row for row in (*workers, *submissions) if row.get("slurm_job_id")]
    elif active is not None:
        raise RuntimeError("Stop or drain the shared worker pool before maintenance.")
    else:
        # An installation predating scheduler snapshots may be inspected only
        # after confirming that no controller owns the database.
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
            try:
                worker_columns = {row[1] for row in db.execute("PRAGMA table_info(workers)")}
                if "lease_expires_at" in worker_columns:
                    worker_rows = db.execute(
                        "SELECT slurm_job_id FROM workers WHERE state IN "
                        "('idle','running','draining','shutdown_requested') AND "
                        "(COALESCE(slurm_job_id,'') != '' OR lease_expires_at > ?)",
                        (time.time(),),
                    )
                    workers = [{"slurm_job_id": row[0]} for row in worker_rows]
                else:
                    workers = [
                        {"slurm_job_id": row[0]}
                        for row in db.execute(
                            "SELECT slurm_job_id FROM workers WHERE state IN "
                            "('idle','running','draining','shutdown_requested')"
                        )
                    ]
                submission_columns = {
                    row[1] for row in db.execute("PRAGMA table_info(scheduler_submissions)")
                }
                submission_rows = db.execute(
                    "SELECT slurm_job_id FROM scheduler_submissions WHERE state IN "
                    "('prepared','submitted','running','cancel_requested')"
                )
                submissions = [
                    {"slurm_job_id": row[0]}
                    for row in submission_rows
                    if row[0] or "created_at" not in submission_columns
                ]
            except sqlite3.DatabaseError as error:
                raise RuntimeError(
                    f"Cannot establish whether workers are active: {error}"
                ) from error
        records = workers + submissions
    if not records:
        return
    if snapshot is None and any(not row.get("slurm_job_id") for row in records):
        raise RuntimeError(
            "Stop or drain the shared worker pool before maintaining this installation."
        )
    job_ids = sorted({str(row["slurm_job_id"]) for row in records})

    def allocation_active(ids: list[str]) -> bool | None:
        try:
            result = subprocess.run(
                ["squeue", "--noheader", "--jobs", ",".join(ids), "--format", "%T"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode == 0:
            return bool(result.stdout.strip())
        message = (result.stderr + result.stdout).lower()
        if len(ids) == 1 and "invalid job id" in message:
            return False
        return None

    active_allocation = allocation_active(job_ids)
    if active_allocation is None:
        individual_states = [allocation_active([job_id]) for job_id in job_ids]
        if any(state is True for state in individual_states):
            active_allocation = True
        elif all(state is False for state in individual_states):
            active_allocation = False
    if active_allocation is None:
        raise RuntimeError(
            "Cannot confirm that recorded Slurm allocations have ended; "
            "maintenance is blocked. Check scheduler access and retry."
        )
    if active_allocation:
        raise RuntimeError(
            "Stop or drain the shared worker pool before maintaining this installation."
        )


def check_live_maintenance(site: Path) -> None:
    """Confirm that the shared scheduler is still live for a live upgrade.

    A live upgrade leaves the registry with the running scheduler, which holds
    it exclusively, so this check reads only the controller lease.
    """
    from nro.orchestration.scheduler_bus import read_active

    values = settings(path=site)[0]
    paths = ControlPaths(Path(values["registry"]))
    paths.require_current_layout()
    if read_active(paths.root) is None:
        raise RuntimeError(
            "The shared scheduler stopped during a live upgrade; rerun ./install --maintain"
        )


def check_installation_barrier(site: Path, checkout: Path) -> None:
    """Confirm that the outer installer owns the coordinated maintenance barrier."""
    values = settings(path=site)[0]
    paths = ControlPaths(Path(values["registry"]))
    paths.require_current_layout()
    if not paths.database.is_file():
        raise RuntimeError("Shared installation maintenance was not prepared")
    try:
        with sqlite3.connect(f"file:{paths.database}?mode=ro", uri=True) as db:
            rows = dict(
                db.execute(
                    "SELECT key,value FROM metadata WHERE key IN "
                    "('maintenance_mode','installation_checkout')"
                )
            )
    except sqlite3.DatabaseError as error:
        raise RuntimeError(f"Cannot verify shared installation maintenance: {error}") from error
    if rows != {
        "maintenance_mode": "installation",
        "installation_checkout": str(Path(checkout).resolve()),
    }:
        raise RuntimeError(
            "Shared installation maintenance is not owned by this installer; "
            "rerun ./install --maintain"
        )


def check_branch_environment(site: Path, environment: Path) -> None:
    """Ask central Python about environment pins while holding the installation lock."""
    values = settings(path=site)[0]
    binding = ControlPaths(Path(values["registry"])).scheduler / "implementation.json"
    if not binding.exists():
        return
    from nro.orchestration.scheduler_client import maintenance

    maintenance(
        Path(values["registry"]),
        Path(values["bids"]),
        checkout=ROOT,
        operation="environment_idle",
        environment=str(environment),
    )


def prepare_branch_definitions(site: Path, record: dict) -> None:
    """Migrate only this branch's private layer and validate inherited stores."""
    from nro.definitions.branch_definitions import inherited_definitions, read_selection
    from nro.definitions.migrations import (
        migrate_store,
        validate_store_integrity,
    )
    from nro.definitions.repository import validate_store

    values = settings(path=site)[0]
    control = Path(values["registry"])
    shared = Path(values["definitions"]).resolve()
    validate_store_integrity(shared)
    selected = read_selection(control, record["branch"], record["registry_id"])
    roots = inherited_definitions(control, record, shared)
    if selected is not None:
        inherited = roots[1:]

        def validate(candidate: Path) -> None:
            validate_store(
                candidate,
                inherited_site=shared,
                inherited_roots=inherited,
            )

        migrate_store(selected, validate=validate)
    for inherited in roots[1:] if selected is not None else roots:
        validate_store_integrity(inherited)


def activate_managed_bootstrap() -> None:
    """Publish the prepared bootstrap after the installation is safe to change."""
    selected = os.environ.get("NRO_BOOTSTRAP_TARGET")
    if selected is None:
        return
    target = Path(selected)
    expected = bootstrap_target(ROOT)
    if target != expected:
        raise RuntimeError("The prepared nro bootstrap does not match the repository pins")
    if not (target / "bin/python").is_file():
        uv = bootstrap_uv()
        if not uv.is_file():
            raise RuntimeError("The standalone pinned uv executable is unavailable")
        target = prepare_target(
            ROOT,
            uv,
            offline=os.environ.get("NRO_BOOTSTRAP_OFFLINE") == "true",
        )
    activate_target(ROOT, target)


def bootstrap_uv() -> Path:
    """Return standalone uv, accepting the legacy bootstrap only during migration."""
    selected = os.environ.get("NRO_BOOTSTRAP_UV")
    if selected is not None:
        return Path(selected)
    standalone = ROOT / f".nro-tools/uv-{UV_VERSION}/uv"
    if standalone.is_file():
        return standalone
    return ROOT / ".nro-bootstrap/bin/uv"


def _fixed_launcher_record(text: str) -> dict | None:
    lines = text.splitlines()
    if len(lines) != 5 or lines[:3] != [
        "#!/bin/sh",
        "# nro installation launcher",
        "export PYTHONDONTWRITEBYTECODE=1",
    ]:
        return None
    try:
        exported, command = shlex.split(lines[3]), shlex.split(lines[4])
        if (
            len(exported) != 2
            or exported[0] != "export"
            or not exported[1].startswith("NRO_SITE_CONFIG=")
            or len(command) != 5
            or command[0] != "exec"
            or command[2:] != ["-m", "nro.cli", "$@"]
        ):
            return None
        python = Path(command[1])
        if not python.is_absolute() or python.name != "python" or python.parent.name != "bin":
            return None
        root = python.parents[2]
        record = json.loads((root / RECORD).read_text())
        if (
            record.get("checkout") != str(root)
            or not record.get("ready")
            or Path(record.get("environment", "")) / "bin/python" != python
            or record.get("site") != exported[1].split("=", 1)[1]
            or not python.is_file()
            or not Path(record["site"]).is_file()
            or record.get("mode") not in {"shared", "personal", "branch"}
        ):
            return None
        return record
    except (OSError, ValueError, IndexError, TypeError):
        return None


def connect_user(
    record: dict,
    *,
    bin_dir: Path | None = None,
    set_default: bool = False,
    replace_launcher: bool = False,
) -> Path:
    """Connect this checkout; change the user's default only when explicitly requested.

    Replacing a recognized fixed-path nro launcher requires explicit permission
    and retains a backup. Unrelated commands and symlinks are never replaced.
    """
    if not record.get("ready"):
        raise RuntimeError(
            "The installation is incomplete. Ask its maintainer to run ./install --maintain."
        )
    python = Path(record["environment"]) / "bin/python"
    application = Path(record["application"]) if record.get("application") else None
    if (
        not python.is_file()
        or not Path(record["site"]).is_file()
        or (
            application is not None
            and not (application / "nro/orchestration/source_launcher.py").is_file()
        )
    ):
        raise RuntimeError("The shared interpreter or site configuration is missing.")
    destination = (bin_dir or Path.home() / ".local/bin") / "nro"
    marker = "# nro directory-aware launcher\n"
    root = str(Path(record["checkout"]).resolve())
    if record["checkout"] != root or record.get("mode") not in {"personal", "shared", "branch"}:
        raise RuntimeError("Invalid installation checkout or role")
    launcher_python = Path(root) / ".nro-bootstrap/bin/python"
    if not launcher_python.is_file():
        raise RuntimeError("The stable nro bootstrap interpreter is missing")
    launcher = (
        "#!" + str(launcher_python) + "\n" + marker + Path(user_launcher.__file__).read_text()
    )
    if json.loads((Path(root) / RECORD).read_text()) != record:
        raise RuntimeError("Installation record changed; reconnect after setup completes")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / ".nro-launchers.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.is_symlink():
            raise RuntimeError(
                f"{destination} is a symlink; choose --bin-dir or move it explicitly"
            )
        previous = destination.read_text() if destination.exists() else None
        fixed = None
        if previous is not None and marker not in previous.splitlines(keepends=True)[:2]:
            fixed = _fixed_launcher_record(previous)
            if fixed is None:
                raise RuntimeError(
                    f"{destination} already selects another command; no launcher was replaced"
                )
            if not replace_launcher:
                raise RuntimeError(
                    f"{destination} is a fixed-path nro launcher; use --replace-launcher to back it up and replace it"
                )
        index_path = destination.with_name(user_launcher.INDEX_NAME)
        index = (
            user_launcher.read_index(index_path)
            if index_path.exists()
            else {"default": None, "checkouts": {}}
        )
        original_index = index_path.read_bytes() if index_path.exists() else None
        if fixed is not None:
            old_root = fixed["checkout"]
            index["checkouts"][old_root] = str(Path(old_root) / RECORD)
            if index["default"] is None:
                index["default"] = old_root
        index["checkouts"][root] = str(Path(root) / RECORD)
        if set_default or (index["default"] is None and record["mode"] != "branch"):
            index["default"] = root
        if set_default:
            user_launcher.select_installation(index, Path(root))
        backup = None
        if fixed is not None:
            backup = destination.with_name(f"nro.previous-{uuid.uuid4().hex}")
            with backup.open("x") as stream:
                stream.write(previous)
                stream.flush()
                os.fsync(stream.fileno())
            backup.chmod(destination.stat().st_mode & 0o777)
        with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(launcher)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            temporary.chmod(0o755)
            write_record(index_path, index)
            temporary.replace(destination)
            descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except BaseException:
            if original_index is None:
                index_path.unlink(missing_ok=True)
            else:
                write_record(index_path, json.loads(original_index))
            raise
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Installed {destination}")
    print(f"Default installation: {index['default'] or '(none)'}")
    if backup is not None:
        print(f"Previous launcher retained at {backup}")
    if str(destination.parent) not in os.environ.get("PATH", "").split(os.pathsep):
        print(f"Add this directory to PATH: {destination.parent}")
    return destination


def _installation_mode(value: str) -> str:
    """Normalize an installation role or its one-letter abbreviation."""
    selected = value.strip().lower()
    aliases = {"p": "personal", "s": "shared", "b": "branch"}
    selected = aliases.get(selected, selected)
    if selected not in {"personal", "shared", "branch"}:
        raise argparse.ArgumentTypeError("Choose personal (p), shared (s), or branch (b)")
    return selected


def _main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="./install", description=__doc__)
    parser.add_argument(
        "--mode",
        type=_installation_mode,
        metavar="{personal,shared,branch}",
    )
    parser.add_argument("--maintain", action="store_true")
    parser.add_argument(
        "--drain",
        nargs="?",
        const="wait",
        choices=("wait", "stop"),
        help=(
            "skip the live upgrade and quiet the shared pool first: wait (the default) "
            "lets running work finish, stop ends it without waiting"
        ),
    )
    # Live upgrades are the default for shared maintenance; --live is kept so
    # existing commands keep working.
    parser.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument(
        "--default-parent-dir",
        type=Path,
        help="parent for proposed site storage and resource paths during first setup",
    )
    parser.add_argument(
        "--default",
        dest="set_default",
        action="store_true",
        help="Make this checkout the invoking user's default outside installed checkouts",
    )
    parser.add_argument(
        "--replace-launcher",
        action="store_true",
        help="Back up and replace a recognized fixed-path nro launcher",
    )
    parser.add_argument(
        "--convert-to-branch",
        action="store_true",
        help="Convert a quiescent shared checkout to branch mode, retaining its environment",
    )
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--without-oslom", action="store_true", help="Skip OSLOM and its Python dependencies"
    )
    parser.add_argument(
        "--without-viewer",
        action="store_true",
        help="Skip Connectome Workbench scene viewing and rendering support",
    )
    parser.add_argument(
        "--with-bidsify",
        action="store_true",
        help="Install Flywheel, dcm2bids, and DICOM Python dependencies",
    )
    parser.add_argument(
        "--with-lesion",
        action="store_true",
        help="Install the SynthStroke dependencies used by lesion-aware anatomy",
    )
    parser.add_argument(
        "--with-cicada",
        action="store_true",
        help="Install the optional pycicada component-classification backend",
    )
    parser.add_argument(
        "--without-marss",
        action="store_true",
        help="Omit the MARSS simultaneous-slice correction dependency",
    )
    parser.add_argument("--dev", action="store_true", help="Include the locked test dependencies")
    parser.add_argument("--accept-qunex-license", action="store_true")
    parser.add_argument("--local", action="store_true", help="Do not require Slurm")
    parser.add_argument(
        "--adopt-definitions",
        action="store_true",
        help="Validate and adopt all direct definition-store changes before setup",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="first move the checkout to the newest release on main, then install it; "
        "handled by ./install before this parser runs",
    )
    parser.add_argument(
        "--rehearse-upgrade",
        nargs="?",
        const="",
        metavar="BASELINE",
        help="test an isolated upgrade from BASELINE or the newest release tag",
    )
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        parser.error("nro supports Linux only")
    if args.rehearse_upgrade is not None:
        incompatible = [
            args.mode,
            args.maintain,
            args.drain,
            args.site,
            args.bin_dir,
            args.default_parent_dir,
            args.set_default,
            args.replace_launcher,
            args.convert_to_branch,
            args.non_interactive,
            args.offline,
            args.without_oslom,
            args.without_viewer,
            args.with_bidsify,
            args.with_lesion,
            args.with_cicada,
            args.without_marss,
            args.dev,
            args.accept_qunex_license,
            args.local,
            args.adopt_definitions,
        ]
        if any(incompatible):
            parser.error("--rehearse-upgrade cannot be combined with installation options")
        from nro.site.upgrade_rehearsal import rehearse

        baseline = args.rehearse_upgrade or None
        result = rehearse(ROOT, baseline=baseline)
        print(f"Upgrade rehearsal passed: {result['baseline']}")
        print(f"  active source:    {result['baseline_source']}")
        print(f"  candidate source: {result['candidate_source']}")
        return
    record_path = ROOT / RECORD
    existing = json.loads(record_path.read_text()) if record_path.exists() else None
    default_record = None
    index_path = (args.bin_dir or Path.home() / ".local/bin") / user_launcher.INDEX_NAME
    if index_path.exists():
        index = user_launcher.read_index(index_path)
        if index["default"]:
            default_record = json.loads(Path(index["checkouts"][index["default"]]).read_text())
    if existing and existing.get("checkout") != str(ROOT):
        parser.error(
            "This installation record belongs to a different checkout; configure a fresh installation"
        )
    if existing and args.default_parent_dir is not None:
        parser.error("--default-parent-dir applies only to a first installation")
    if args.convert_to_branch:
        if not existing or args.mode or args.maintain or args.set_default:
            parser.error(
                "--convert-to-branch requires an existing installation and cannot be combined with --mode, --maintain, or --default"
            )
        from nro.site.installation_transition import convert_shared

        with maintenance_lock(ROOT, "branch"):
            record = convert_shared(ROOT, default_record, site=args.site)
            activate_managed_bootstrap()
        connect_user(record, bin_dir=args.bin_dir, replace_launcher=args.replace_launcher)
        return
    if existing and args.mode and args.mode != existing["mode"]:
        parser.error("An existing installation's role cannot be changed implicitly")
    if existing and args.site and args.site.expanduser().resolve() != Path(existing["site"]):
        parser.error("Use nro site to edit the existing site configuration")
    if existing and existing["mode"] == "shared" and not args.maintain:
        connect_user(
            existing,
            bin_dir=args.bin_dir,
            set_default=args.set_default,
            replace_launcher=args.replace_launcher,
        )
        return
    mode = existing["mode"] if existing else args.mode
    if not mode and default_record and default_record["checkout"] != str(ROOT):
        mode = "branch"
    if not mode:
        if args.non_interactive or not sys.stdin.isatty():
            parser.error("First installation requires --mode personal, shared, or branch")
        try:
            mode = _installation_mode(input("Installation role ([p]ersonal/[s]hared/[b]ranch): "))
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    site = (
        Path(existing["site"])
        if existing
        else (
            args.site.expanduser().resolve()
            if args.site
            else Path(default_record["site"])
            if mode == "branch" and default_record
            else ROOT / ".nro-site.toml"
            if mode == "shared"
            else default_personal_site()
        )
    )
    default_parent_dir = (
        args.default_parent_dir.expanduser().resolve()
        if args.default_parent_dir is not None
        else None
    )
    if default_parent_dir is not None and (mode == "branch" or site.exists()):
        parser.error(
            "--default-parent-dir requires a first personal or shared installation "
            "with a new site configuration"
        )
    branch_name = None
    if mode == "branch":
        if not site.is_file():
            parser.error(
                "Branch installation must select an existing site using --site or the default installation"
            )
        if args.maintain:
            parser.error("A branch installation cannot maintain shared resources")
        from nro.orchestration.branches import checkout_identity

        _, branch_name, _ = checkout_identity(ROOT)
        if branch_name == "main":
            parser.error(
                "Main must be installed through the approved production deployment, not branch setup"
            )
        paths = ControlPaths(Path(settings(path=site)[0]["registry"]))
        paths.require_current_layout()
        if existing and existing.get("branch") != branch_name:
            parser.error("Checkout branch changed; return to its installed branch")
    if args.live and (mode not in {"shared", "personal"} or not args.maintain):
        parser.error("--live applies only to shared installation maintenance")
    if args.live and args.drain:
        parser.error("--live and --drain are mutually exclusive")
    if args.drain and mode not in {"shared", "personal"}:
        parser.error("--drain applies only to shared installation maintenance")
    # Shared maintenance upgrades live unless --drain asks for a quiet pool.
    live = (
        mode in {"shared", "personal"}
        and args.maintain
        and not args.drain
        and not args.adopt_definitions
    )
    shared_registry = None
    live_reload = False
    prepare_shared_site = None
    prepare_shared = None
    if mode in {"shared", "personal"}:

        def prepare_shared_site(*, migrate: bool) -> None:
            from nro.site.setup import (
                default_parent_paths,
                edit_settings,
                migrate_site_configuration,
                save_settings,
            )

            if not site.exists():
                if args.non_interactive:
                    save_settings(
                        site,
                        {}
                        if default_parent_dir is None
                        else default_parent_paths(default_parent_dir),
                    )
                else:
                    edit_settings(
                        path=site,
                        maintain=True,
                        default_parent_dir=default_parent_dir,
                    )
                    if not site.exists():
                        raise RuntimeError("Path setup was cancelled")
            if live:
                _refuse_live_definitions_migration(site)
            if migrate:
                # Migrate protected definitions before importing application-layer
                # machinery. Source capture uses the registry lock implementation,
                # whose module resolves protected site settings during import.
                migrate_site_configuration(site)

        def prepare_shared() -> None:
            nonlocal shared_registry, live_reload
            from nro.orchestration.registry import Registry
            from nro.orchestration.releases import tagged_source
            from nro.site.shared_installation import live_upgrade_blocker, prepare_pool

            tagged_source(ROOT)
            values = settings(path=site)[0]
            shared_registry = Registry.for_project(
                "",
                bids_root=values["bids"],
                registry_path=values["registry"],
                installation_maintenance=True,
            )
            if live:
                blocker = live_upgrade_blocker(shared_registry, checkout=ROOT)
                if blocker is None:
                    live_reload = True
                    return
                if blocker != "no scheduler is active":
                    raise SystemExit(_live_refusal(blocker))
                print("No scheduler is active; installing without a live reload.", flush=True)

            def confirm_drain(activity: dict) -> str | None:
                if args.drain == "stop":
                    return "stop"
                if args.drain:
                    return "drain"
                if args.non_interactive or not sys.stdin.isatty():
                    return None
                print(
                    "Shared work is active: "
                    f"{activity['workers']} worker(s), "
                    f"{activity['submissions']} allocation(s), "
                    f"{activity['attempts']} derivative attempt(s), and "
                    f"{activity['ingestion']} ingestion stage(s)."
                )
                while True:
                    answer = (
                        input(
                            "Finish current work [d], stop it now [s], or cancel maintenance [N]? "
                        )
                        .strip()
                        .lower()
                    )
                    if answer in {"d", "drain"}:
                        return "drain"
                    if answer in {"s", "stop"}:
                        return "stop"
                    if answer in {"", "n", "no", "cancel"}:
                        return None
                    print("Enter d to drain, s to stop now, or n to cancel.")

            prepare_pool(
                shared_registry,
                checkout=ROOT,
                confirm=confirm_drain,
                update_schema=True,
            )

    with maintenance_lock(ROOT, mode):
        if args.adopt_definitions:
            if mode == "branch":
                parser.error("--adopt-definitions is unavailable in branch installations")
        if prepare_shared_site is not None:
            prepare_shared_site(migrate=not args.adopt_definitions)
        layered = mode in {"personal", "shared"}
        if layered:
            environment = None
        elif mode == "branch" and existing and existing.get("dependency_key"):
            # A converted shared checkout initially retains its immutable release
            # layers. Its first branch setup must not mutate the shared dependency
            # environment.
            environment = ROOT / ".nro-env"
        else:
            environment = (
                Path(existing["environment"])
                if existing and existing.get("environment")
                else ROOT / ".nro-env"
            )
        if mode == "branch" and existing and existing.get("ready") and environment.exists():
            check_branch_environment(site, environment)
        if mode == "branch":
            activate_managed_bootstrap()
        with_viewer = not args.without_viewer
        if mode == "branch" and default_record is not None:
            with_viewer = with_viewer and bool(default_record.get("with_viewer", True))
        record = {
            "mode": mode,
            "checkout": str(ROOT),
            "site": str(site),
            "ready": False,
            "with_oslom": not args.without_oslom,
            "with_viewer": with_viewer,
            "with_bidsify": args.with_bidsify or bool(existing and existing.get("with_bidsify")),
            "with_lesion": args.with_lesion or bool(existing and existing.get("with_lesion")),
            "with_cicada": args.with_cicada or bool(existing and existing.get("with_cicada")),
            "with_marss": not args.without_marss,
            "dev": args.dev or bool(existing and existing.get("dev")),
            "local": args.local or bool(existing and existing.get("local")),
        }
        if branch_name:
            record["branch"] = branch_name
        if environment is not None:
            record["environment"] = str(environment)
        if mode == "branch":
            write_record(record_path, record)
        uv = bootstrap_uv()
        if not uv.is_file():
            raise RuntimeError("The standalone pinned uv executable is unavailable")
        env = {
            **{
                key: value
                for key, value in os.environ.items()
                if key not in {"PYTHONPATH", "PYTHONHOME"}
            },
            "UV_PYTHON_INSTALL_DIR": str(ROOT / ".nro-python"),
            "UV_CACHE_DIR": str(ROOT / ".nro-cache"),
            "NRO_SITE_CONFIG": str(site),
            "NRO_CHECKOUT": str(ROOT),
            "NRO_SETUP_CHILD": "1",
        }
        application = None
        if layered:
            from nro.site import installation_layers

            environment, dependency_key = installation_layers.prepare_dependencies(
                ROOT,
                uv,
                record,
                uv_version=UV_VERSION,
                env=env,
                offline=args.offline,
                previous_environment=(
                    Path(existing["environment"])
                    if existing is not None
                    and existing.get("environment")
                    and (mode == "shared" or existing.get("dependency_key"))
                    else None
                ),
            )
            application = installation_layers.capture_application(ROOT)
            record.update(
                environment=str(environment),
                dependency_key=dependency_key,
                application=str(application.root),
                application_digest=application.digest,
            )
        else:
            sync = [
                str(uv),
                "sync",
                "--frozen",
                "--managed-python",
                "--python",
                PYTHON_VERSION,
            ]
            if record["with_oslom"]:
                sync += ["--extra", "oslom"]
            if record["with_bidsify"]:
                sync += ["--extra", "bidsify"]
            if record["with_lesion"]:
                sync += ["--extra", "lesion"]
            if record["with_cicada"]:
                sync += ["--extra", "cicada"]
            if record["with_marss"]:
                sync += ["--extra", "marss"]
            if not record["dev"]:
                sync += ["--no-dev"]
            if args.offline:
                sync += ["--offline"]
            sync_env = {**env, "UV_PROJECT_ENVIRONMENT": str(environment)}
            subprocess.run(sync, cwd=ROOT, env=sync_env, check=True)
            record["environment"] = str(environment)
        environment.mkdir(parents=True, exist_ok=True)
        if args.adopt_definitions:
            if application is None:
                raise RuntimeError("Definition adoption requires a staged application")
            python = str(environment / "bin/python")
            command = list(
                application.command(
                    [python, "-m", "nro.bin.def", "apply"],
                    site=site,
                )
            )
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            if mode in {"shared", "personal"}:
                from nro.site.setup import migrate_site_configuration

                migrate_site_configuration(site)
        if mode == "branch":
            (environment / ".nro-checkout").write_text(f"{ROOT}\n", encoding="utf-8")
        if prepare_shared is not None:
            prepare_shared()
            activate_managed_bootstrap()
        python = str(environment / "bin/python")
        module_command = [python, "-m", "nro.bin.setup", "--resources-only"]
        command = (
            list(application.command(module_command, site=site))
            if application is not None
            else [python, "-I", "-B", *module_command[1:]]
        )
        if mode != "branch":
            command += ["--maintain"]
        if live_reload:
            # A live upgrade sets no maintenance barrier: the scheduler keeps the
            # registry, so the child confirms the live scheduler instead.
            command += ["--live-maintenance"]
        elif mode in {"shared", "personal"}:
            command += ["--prepared-maintenance"]
        if args.non_interactive:
            command += ["--non-interactive"]
        if args.offline:
            command += ["--offline"]
        if not record["with_oslom"]:
            command += ["--without-oslom"]
        if not record["with_viewer"]:
            command += ["--without-viewer"]
        if record["with_lesion"]:
            command += ["--with-lesion"]
        if record["with_cicada"]:
            command += ["--with-cicada"]
        if args.accept_qunex_license:
            command += ["--accept-qunex-license"]
        if record["local"]:
            command += ["--local"]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if branch_name:
            catalog = json.loads(paths.catalog.read_text()) if paths.catalog.exists() else {}
            action = "attach" if branch_name in catalog else "register"
            command = [
                str(environment / "bin/python"),
                "-I",
                "-B",
                "-m",
                "nro.bin.branch",
                action,
                "--checkout",
                str(ROOT),
            ]
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            binding = json.loads(paths.catalog.read_text())[branch_name]
            record.update(registry_id=binding["registry_id"], branch_catalog=str(paths.catalog))
            subprocess.run(
                [
                    python,
                    "-I",
                    "-B",
                    "-m",
                    "nro.definitions.branch_setup",
                    "--site",
                    str(site),
                    "--checkout",
                    str(ROOT),
                    "--branch",
                    record["branch"],
                    "--registry-id",
                    record["registry_id"],
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
        record["ready"] = True
        if mode in {"shared", "personal"}:
            from nro.site.shared_installation import publish

            after_activate = None
            if live_reload:
                from nro.site.shared_installation import reload_live_scheduler

                def after_activate(implementation: dict) -> None:
                    reload_live_scheduler(
                        shared_registry,
                        checkout=ROOT,
                        source_digest=implementation["source_digest"],
                    )

            live_options = {} if after_activate is None else {"after_activate": after_activate}
            publish(ROOT, shared_registry, installation=record, **live_options)
            record = json.loads(record_path.read_text())
            refresh_viewer(python, application, site, env)
            installation_layers.prune_environments(
                ROOT,
                Path(record["environment"]),
                active_application=Path(record["application"]),
                retain=_live_layers(existing) if live_reload else (),
            )
        else:
            write_record(record_path, record)
        connect_user(
            record,
            bin_dir=args.bin_dir,
            set_default=args.set_default,
            replace_launcher=args.replace_launcher,
        )


def _live_layers(existing: dict | None) -> tuple[Path, ...]:
    """Return the previous release's layers, which old worker shells still run."""
    if not existing:
        return ()
    return tuple(Path(existing[key]) for key in ("environment", "application") if existing.get(key))


def _refuse_live_definitions_migration(site: Path) -> None:
    """Stop a live upgrade before it migrates the definitions store.

    Running workers read the store with the previous release's code, so a
    definitions schema change needs a drained install.
    """
    import tomllib

    from nro.definitions.migrations import SCHEMA_VERSION, store_schema

    with Path(site).open("rb") as stream:
        definitions = tomllib.load(stream).get("definitions")
    if definitions and store_schema(Path(definitions)) != SCHEMA_VERSION:
        raise SystemExit(_live_refusal("the definitions schema changes"))


def _live_refusal(blocker: str) -> str:
    """Explain why a live upgrade is refused and how to install with a drain."""
    return (
        f"Cannot upgrade live: {blocker}. Nothing was changed. To install this release, "
        "run `nro install --maintain --drain` to let running work finish first, or "
        "`nro install --maintain --drain stop` to stop it now."
    )


def refresh_viewer(python: str, application, site: Path, env: dict) -> None:
    """Move the installing user's running viewer server to the new release.

    This runs after the new installation is published and before old layers
    are pruned. ``nro viz --restart`` restarts a server in place, or replaces
    one from before 0.50.3 with a new job; it starts nothing when no server is
    running. Other users' servers are left alone. A failure is reported and
    does not fail the installation.
    """
    module_command = [python, "-m", "nro.bin.viz", "--restart", "--no-wait"]
    command = (
        list(application.command(module_command, site=site))
        if application is not None
        else [python, "-I", "-B", *module_command[1:]]
    )
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, check=False, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Could not restart your viewer server: {error}; run `nro viz`.", file=sys.stderr)
        return
    if completed.returncode != 0:
        print("Could not restart your viewer server; run `nro viz`.", file=sys.stderr)


def cancel_setup() -> None:
    """Report cancellation only from the outermost setup process."""
    if os.environ.get("NRO_SETUP_CHILD") != "1":
        print(
            "\nInstallation cancelled; the active installation is unchanged. "
            "Rerun ./install to retry; use --maintain for shared setup.",
            file=sys.stderr,
        )
    raise SystemExit(130) from None


def main(argv=None) -> None:
    """Run setup and translate interactive cancellation into exit status 130."""
    try:
        _main(argv)
    except (KeyboardInterrupt, EOFError):
        cancel_setup()
    except subprocess.CalledProcessError as error:
        if error.returncode in {-2, 130}:
            cancel_setup()
        print(
            f"Installation not changed: setup command exited with status {error.returncode}",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Installation not changed: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"Installation not changed: {error}")

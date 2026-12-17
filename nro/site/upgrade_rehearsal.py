"""Rehearse scheduler installation maintenance in an isolated control store."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from nro.definitions.migrations import (
    SCHEMA_VERSION as DEFINITIONS_SCHEMA_VERSION,
)
from nro.definitions.migrations import (
    store_schema,
)
from nro.site.setup import save_settings


def _git(checkout: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _rehearsal_environment(checkout: Path, site: Path) -> dict[str, str]:
    """Return a subprocess environment that runs one rehearsal checkout's code.

    The checkout is both the import root and `NRO_CHECKOUT`, so its own
    installation records are used even when the interpreter carries a checkout
    marker for another tree. Variables that bind a process to a captured source
    or a scheduler role are removed.
    """
    environment = {
        **os.environ,
        "NRO_SITE_CONFIG": str(site),
        "NRO_CHECKOUT": str(checkout),
        "PYTHONPATH": str(checkout),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in (
        "NRO_EXECUTION_SOURCE_DIGEST",
        "NRO_EXECUTION_SOURCE_ROOT",
        "NRO_PROCESS_ROLE",
        "NRO_SCHEDULER_MAINTENANCE",
    ):
        environment.pop(key, None)
    return environment


_COMPATIBILITY_PROBE = """
import json
from nro.orchestration.branch_registry import SCHEMA_VERSION as scientific
from nro.orchestration.registry import SCHEMA_VERSION as scheduler
from nro.definitions.migrations import SCHEMA_VERSION as definitions
try:
    from nro.orchestration.worker_protocol import WORKER_PROTOCOL as worker
except ImportError:
    worker = None
print(json.dumps({"scheduler": scheduler, "scientific": scientific,
                  "definitions": definitions, "worker_protocol": worker}))
"""


def _compatibility(checkout: Path, site: Path, python: Path) -> dict:
    """Read the schema and protocol versions one checkout's code declares."""
    result = subprocess.run(
        [str(python), "-c", _COMPATIBILITY_PROBE],
        cwd=checkout,
        env=_rehearsal_environment(checkout, site),
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def upgrade_class(baseline: dict, candidate: dict) -> tuple[str, str]:
    """Classify how a running pool can reach ``candidate`` from ``baseline``.

    Returns ``(class, reason)``: ``code`` reloads live, ``schema`` reloads live
    and migrates the scheduler registry, and ``drain`` needs a drained install.
    """
    if baseline["worker_protocol"] is None:
        return "drain", "the running release predates live upgrades"
    if candidate["worker_protocol"] - baseline["worker_protocol"] > 1:
        return "drain", "the worker protocol changes by more than one version"
    if candidate["scientific"] != baseline["scientific"]:
        return "drain", "the scientific registry schema changes"
    if candidate["definitions"] != baseline["definitions"]:
        return "drain", "the definitions schema changes"
    if candidate["scheduler"] < baseline["scheduler"]:
        return "drain", "the scheduler schema moves backwards"
    if candidate["scheduler"] != baseline["scheduler"]:
        return "schema", f"scheduler schema {baseline['scheduler']} to {candidate['scheduler']}"
    return "code", "no schema or protocol change"


def _default_baseline(checkout: Path) -> str:
    """Select the newest release reachable from the candidate checkout."""
    tags = _git(checkout, "tag", "--merged", "HEAD", "--sort=-version:refname", "--list", "v*")
    if not tags:
        raise RuntimeError("No release tag is reachable from this checkout; pass a baseline ref")
    return tags.splitlines()[0]


def _copy_candidate(candidate: Path, target: Path) -> None:
    """Replace executable snapshot inputs while retaining the synthetic installation state."""
    package = target / "nro"
    if package.exists():
        shutil.rmtree(package)
    shutil.copytree(
        candidate / "nro",
        package,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    for name in ("pyproject.toml", "uv.lock"):
        source = candidate / name
        destination = target / name
        if source.is_file():
            shutil.copyfile(source, destination)
        else:
            destination.unlink(missing_ok=True)


def _initialize_control(
    checkout: Path,
    site: Path,
    control: Path,
    bids: Path,
    python: Path,
) -> None:
    """Initialize isolated control state from the candidate checkout."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from nro.orchestration.branch_store import BranchStore\n"
        "from nro.orchestration.registry import Registry\n"
        "control, bids, checkout = map(Path, sys.argv[1:])\n"
        "registry = Registry.for_project('', bids_root=bids, registry_path=control)\n"
        "registry.initialize()\n"
        "branches = BranchStore(control)\n"
        "state = branches.initialize()\n"
        "branches.authorize_checkout('main', checkout, revision=state.revision)\n"
    )
    environment = _rehearsal_environment(checkout, site)
    subprocess.run(
        [str(python), "-B", "-c", code, str(control), str(bids), str(checkout)],
        cwd=checkout,
        env=environment,
        check=True,
    )


def _initialize_definitions(
    checkout: Path,
    site: Path,
    definitions: Path,
    python: Path,
) -> None:
    """Create a definitions store with the baseline release implementation."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "try:\n"
        "    from nro.configuration.definitions import create_store\n"
        "except ImportError:\n"
        "    from nro.definitions.repository import create_store\n"
        "create_store(Path(sys.argv[1]))\n"
    )
    environment = _rehearsal_environment(checkout, site)
    subprocess.run(
        [str(python), "-B", "-c", code, str(definitions)],
        cwd=checkout,
        env=environment,
        check=True,
    )


def _prepare_pool(
    checkout: Path,
    site: Path,
    control: Path,
    bids: Path,
    definitions: Path,
    python: Path,
) -> None:
    """Run candidate definitions and registry maintenance from the shared checkout."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from nro.site import installation_layers\n"
        "from nro.site.setup import migrate_site_configuration\n"
        "control, bids, checkout, definitions, site = map(Path, sys.argv[1:])\n"
        "migrate_site_configuration(site)\n"
        "installation_layers.capture_application(checkout)\n"
        "from nro.definitions.repository import ensure_store\n"
        "from nro.site.shared_installation import prepare_pool\n"
        "from nro.orchestration.registry import Registry\n"
        "ensure_store(definitions)\n"
        "migrate_site_configuration(site)\n"
        "registry = Registry.for_project('', bids_root=bids, registry_path=control, "
        "installation_maintenance=True)\n"
        "result = prepare_pool(registry, checkout=checkout, confirm=lambda _: 'stop', "
        "poll_interval=0.01, report_interval=60.0, update_schema=True)\n"
        "assert result['done']\n"
    )
    environment = _rehearsal_environment(checkout, site)
    subprocess.run(
        [
            str(python),
            "-B",
            "-c",
            code,
            str(control),
            str(bids),
            str(checkout),
            str(definitions),
            str(site),
        ],
        cwd=checkout,
        env=environment,
        check=True,
    )


def rehearse(checkout: Path, *, baseline: str | None = None) -> dict:
    """Exercise an old-to-new maintenance transition without using shared site state.

    The baseline supplies the active source snapshot. The candidate working tree then
    replaces it at the same checkout path, matching what happens after ``git pull``.
    The candidate must coordinate maintenance through its real source launcher and
    one-shot scheduler process. All registry, BIDS, and installation files live in a
    temporary directory.
    """
    checkout = Path(checkout).expanduser().resolve()
    if not (checkout / "nro/__init__.py").is_file() or not (checkout / ".git").exists():
        raise ValueError("Upgrade rehearsal requires an nro Git checkout")
    baseline = baseline or _default_baseline(checkout)
    _git(checkout, "rev-parse", "--verify", f"{baseline}^{{commit}}")
    # Installations keep their environment in .nro-env; a uv-synced checkout,
    # as in CI, keeps it in .venv.
    python = next(
        (
            candidate
            for candidate in (checkout / ".nro-env/bin/python", checkout / ".venv/bin/python")
            if candidate.is_file()
        ),
        Path(sys.executable),
    )
    # The rehearsal is local and process-scoped. Keep it on the node-local
    # filesystem so delayed directory metadata on shared storage cannot race
    # cleanup after the one-shot scheduler exits.
    with tempfile.TemporaryDirectory(prefix="nro-upgrade-rehearsal-", dir="/tmp") as temporary_name:
        temporary = Path(temporary_name)
        synthetic = temporary / "shared"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(checkout), str(synthetic)],
            check=True,
        )
        _git(synthetic, "checkout", "--quiet", "-B", "main", baseline)

        bids = temporary / "BIDS"
        work = temporary / "WORK"
        development = temporary / "NRO_DEV"
        definitions = temporary / "definitions"
        control = temporary / "control"
        for path in (bids, work, development, definitions):
            if path != definitions:
                path.mkdir()
        site = temporary / "site.toml"
        save_settings(
            site,
            {
                "bids": str(bids),
                "work": str(work),
                "development": str(development),
                "definitions": str(definitions),
                "registry": str(control),
                "binds": [],
            },
        )
        previous_site = os.environ.get("NRO_SITE_CONFIG")
        previous_checkout = os.environ.get("NRO_CHECKOUT")
        previous_source = os.environ.get("NRO_EXECUTION_SOURCE_ROOT")
        os.environ["NRO_SITE_CONFIG"] = str(site)
        os.environ["NRO_CHECKOUT"] = str(synthetic)
        os.environ["NRO_EXECUTION_SOURCE_ROOT"] = str(synthetic)
        try:
            # Import registry-backed helpers only after selecting the isolated
            # rehearsal site. The installed site may legitimately use the old
            # definitions schema that this candidate is meant to migrate.
            from nro.orchestration.branch_registry import (
                SCHEMA_VERSION as scientific_schema_version,
            )
            from nro.orchestration.control_paths import ControlPaths
            from nro.orchestration.registry import SCHEMA_VERSION as scheduler_schema_version
            from nro.orchestration.scheduler_implementation import implementation_path
            from nro.orchestration.source_snapshots import SourceStore
        finally:
            if previous_site is None:
                os.environ.pop("NRO_SITE_CONFIG", None)
            else:
                os.environ["NRO_SITE_CONFIG"] = previous_site
            if previous_checkout is None:
                os.environ.pop("NRO_CHECKOUT", None)
            else:
                os.environ["NRO_CHECKOUT"] = previous_checkout
            if previous_source is None:
                os.environ.pop("NRO_EXECUTION_SOURCE_ROOT", None)
            else:
                os.environ["NRO_EXECUTION_SOURCE_ROOT"] = previous_source
        _initialize_definitions(synthetic, site, definitions, python)
        environment = python.parent.parent
        release = {
            "version": "0.0.0",
            "commit": _git(synthetic, "rev-parse", "HEAD"),
            "tree": _git(synthetic, "rev-parse", "HEAD^{tree}"),
            "registry_id": "upgrade-rehearsal",
        }
        installation = {
            "mode": "shared",
            "checkout": str(synthetic),
            "environment": str(environment),
            "site": str(site),
            "ready": True,
            "release": release,
        }
        (synthetic / ".nro-installation.json").write_text(json.dumps(installation, indent=2) + "\n")
        source_store = SourceStore(ControlPaths(control).implementations)
        baseline_source = source_store.capture(synthetic)
        binding = {
            "protocol": 1,
            "checkout": str(synthetic),
            "python": str(python),
            "site": str(site),
            "release": release,
            "source_digest": baseline_source.digest,
        }
        binding_path = implementation_path(control)
        binding_path.parent.mkdir(parents=True, exist_ok=True)
        binding_path.write_text(json.dumps(binding, indent=2) + "\n")

        _initialize_control(synthetic, site, control, bids, python)
        database_path = ControlPaths(control).database
        scientific_path = ControlPaths(control).branch("main") / "registry.sqlite3"

        baseline_versions = _compatibility(synthetic, site, python)
        _copy_candidate(checkout, synthetic)
        compatibility, compatibility_reason = upgrade_class(
            baseline_versions, _compatibility(synthetic, site, python)
        )
        _prepare_pool(synthetic, site, control, bids, definitions, python)
        with sqlite3.connect(database_path) as database:
            rebuilt_schema = int(database.execute("PRAGMA user_version").fetchone()[0])
        if rebuilt_schema != scheduler_schema_version:
            raise RuntimeError("Rehearsal did not produce the candidate scheduler schema")
        with sqlite3.connect(scientific_path) as database:
            scientific_schema = int(database.execute("PRAGMA user_version").fetchone()[0])
        if scientific_schema != scientific_schema_version:
            raise RuntimeError("Rehearsal did not produce the candidate scientific schema")
        definitions_schema = store_schema(definitions)
        if definitions_schema != DEFINITIONS_SCHEMA_VERSION:
            raise RuntimeError("Rehearsal did not produce the candidate definitions schema")
        if json.loads(implementation_path(control).read_text()) != binding:
            raise RuntimeError("Maintenance changed the active implementation before publication")
        return {
            "baseline": baseline,
            "baseline_source": baseline_source.digest,
            "candidate_source": source_store.capture(synthetic).digest,
            "definitions_schema": definitions_schema,
            "upgrade_class": compatibility,
            "upgrade_reason": compatibility_reason,
        }


def main(argv: list[str] | None = None) -> None:
    """Run the isolated rehearsal and report the two source identities."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--baseline")
    args = parser.parse_args(argv)
    result = rehearse(args.checkout, baseline=args.baseline)
    print(f"Upgrade rehearsal passed: {result['baseline']}")
    print(f"  active source:    {result['baseline_source']}")
    print(f"  candidate source: {result['candidate_source']}")
    command = (
        "./install --maintain --drain"
        if result["upgrade_class"] == "drain"
        else "./install --maintain, live"
    )
    print(f"  upgrade class:    {result['upgrade_class']} ({command}): {result['upgrade_reason']}")


if __name__ == "__main__":
    main()

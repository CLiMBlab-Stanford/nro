"""Reload a real local scheduler while a real worker runs an attempt.

The scheduler and worker run from an approved release. While the worker's
first attempt is blocked, a second release is published and the scheduler is
reloaded live. The attempt must finish under the old worker shell, the shell
must then re-execute into the new release under the same worker ID, and it
must run the remaining work. No Slurm job may be submitted.
"""

import json
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from nro.definitions.store import ConfigStore
from nro.orchestration import scheduler_client
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.branches import BranchPaths
from nro.orchestration.compiled_request import encode_spec, export_workflow
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.execution_cache import cache_lock
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.execution_pins import capture_site
from nro.orchestration.registry import SCHEMA_VERSION, Registry
from nro.orchestration.releases import ReleaseStore
from nro.orchestration.scheduler_bus import read_active
from nro.orchestration.scheduler_implementation import activate, implementation_path
from nro.orchestration.source_snapshots import SourceStore
from nro.site.configuration import protected_site_fingerprint, settings

pytestmark = pytest.mark.integration

GATED_MODULE = (
    "import time\n"
    "from pathlib import Path\n"
    "def main(argv, *, execution_context):\n"
    "    out = execution_context.output_path(Path(argv[0]))\n"
    "    gate = Path(argv[1])\n"
    "    (gate.parent / ('started-' + out.name)).write_text('')\n"
    "    while not gate.exists():\n"
    "        time.sleep(0.05)\n"
    "    out.parent.mkdir(parents=True, exist_ok=True)\n"
    "    out.write_text('done')\n"
)


def git(checkout, *args):
    return subprocess.run(
        ["git", "-C", str(checkout), *args], check=True, capture_output=True, text=True
    )


def _wait(condition, *, timeout: float, message: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(message)


def _spec(science, registered, paths, *, key, participant, output, gate):
    directory_label = registered.directory_for("anat")
    return WorkItemSpec.create(
        key=key,
        module="gated_probe",
        project="demo",
        participant=participant,
        entities={},
        scope="subject",
        module_lineage_id=registered.lineages["anat"],
        config_fingerprint="science",
        directory_label=directory_label,
        runtime_config=science.runtime_config_path(registered, "anat"),
        command=(sys.executable, "-m", "nro.gated_probe", str(output), str(gate)),
        dependencies=(),
        input_paths=(),
        output_root=output.parent,
        output_prefix=f"sub-{participant}",
        expected_outputs=(output,),
        resource_class="small",
        output_format="probe-v1",
        processing={},
    )


BREAKING_MIGRATION = """
from nro.orchestration.migrations import AddColumn, Column, Migration


class BumpRunningGenerations:
    # Changes a value in-flight completions are checked against.
    def apply(self, database):
        database.execute(
            "UPDATE work_items SET current_generation=current_generation+1 WHERE id IN "
            "(SELECT work_item_id FROM attempts WHERE state='running')"
        )


MIGRATION = Migration(
    destination=DESTINATION,
    summary="Rehearse a live migration that breaks in-flight attempts",
    operations=(AddColumn("attempts", Column("live_probe", "INTEGER")), BumpRunningGenerations()),
)
"""

ADDITIVE_MIGRATION = """
from nro.orchestration.migrations import AddColumn, Column, Migration

MIGRATION = Migration(
    destination=DESTINATION,
    summary="Rehearse a live migration",
    operations=(AddColumn("attempts", Column("live_probe", "INTEGER")),),
)
"""


@pytest.mark.parametrize("variant", ["code", "schema", "breaking"])
def test_live_reload_keeps_the_running_attempt_and_upgrades_the_worker(
    tmp_path, monkeypatch, variant
):
    """``breaking`` must roll back to release 0.0.1 without touching the registry."""
    migrate = variant == "schema"
    upgraded = variant != "breaking"
    monkeypatch.setenv("NRO_SCHEDULER_LOCAL", "1")
    root = tmp_path / "main"
    shutil.copytree(
        Path(__file__).parents[1] / "nro",
        root / "nro",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (root / "pyproject.toml").write_text('[project]\nname="nro"\nversion="0.0.1"\n')
    (root / ".gitignore").write_text(".nro-installation.json\n__pycache__/\n")
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Test Maintainer")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "add", ".")
    git(root, "commit", "-m", "Release 0.0.1")
    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    branches = BranchStore(registry.paths.control)
    branches.authorize_checkout("main", root, revision=branches.initialize().revision)
    release = ReleaseStore(branches).approve(root, "0.0.1", pr="test#1", attest_merged=True)
    values = {
        **settings()[0],
        "registry": str(registry.paths.control),
        "bids": str(registry.paths.bids_root),
        "work": str(tmp_path / "WORK"),
        "development": str(tmp_path / "DEV"),
    }
    site = capture_site(tmp_path / "site", values)
    installation = dict(
        mode="shared",
        ready=True,
        checkout=str(root),
        environment=str(Path(sys.executable).parent.parent),
        site=str(site),
        release=release,
    )
    (root / ".nro-installation.json").write_text(json.dumps(installation))
    first = activate(registry, root)

    feature = tmp_path / "feature"
    git(root, "worktree", "add", "-b", "feature", str(feature))
    branches.register("feature", "dev", revision=branches.read().revision, checkout=feature)
    module = feature / "nro/gated_probe"
    module.mkdir()
    (module / "__init__.py").write_text("")
    (module / "__main__.py").write_text(GATED_MODULE)
    science = branches.registry("feature")
    registered = science.register_workflow(ConfigStore().resolve("main"))
    paths = BranchPaths(
        "feature", Path(values["bids"]), Path(values["work"]), Path(values["development"])
    )
    gate = tmp_path / "gate" / "open"
    gate.parent.mkdir()
    base = paths.source_project("demo") / "derivatives/nro/anat" / registered.directory_for("anat")
    outputs = {
        participant: base / f"sub-{participant}/sub-{participant}_result.txt"
        for participant in ("01", "02")
    }
    specs = tuple(
        _spec(
            science,
            registered,
            paths,
            key=f"item-{participant}",
            participant=participant,
            output=output,
            gate=gate,
        )
        for participant, output in outputs.items()
    )
    science.record_work_item_graph(specs, expected_revisions={spec.key: None for spec in specs})
    contracts = {item.key: item.contract for item in science.work_items()}
    source = SourceStore(tmp_path / "source").capture(feature)
    payload = dict(
        protocol=1,
        branch="feature",
        registry_id=science.record.registry_id,
        project="demo",
        context=ExecutionContext(paths, "demo", specs[0].key, ()).as_dict(),
        specifications=[encode_spec(spec) for spec in specs],
        revisions={spec.key: 1 for spec in specs},
        contracts=contracts,
        terminals=[spec.key for spec in specs],
        inherit=True,
        workflow=export_workflow(science, registered),
        source=dict(root=str(source.root), digest=source.digest),
        site=str(site),
        site_fingerprint=protected_site_fingerprint(Path(values["definitions"])),
        python=sys.executable,
        selectors={},
        concurrency=1,
        partition="test",
        release=None,
    )
    with cache_lock(registry.paths.control):
        admitted = scheduler_client.exchange(
            scheduler_client.command(registry.paths.control, paths.bids),
            dict(
                operation="admit_many",
                checkout=str(feature),
                entries=[dict(project="demo", payload=payload)],
            ),
        )
    supply_errors = []

    def supply():
        try:
            scheduler_client.supply(
                registry.paths.control,
                paths.bids,
                checkout=feature,
                request_ids=admitted["request_ids"],
                options={
                    "local": True,
                    "memory": 32,
                    "max_memory": 128,
                    "cpus": 2,
                    "drain_minutes": 0,
                    "worker_poll_interval": 0.05,
                },
            )
        except BaseException as error:  # noqa: BLE001 - reported by the assertion below.
            supply_errors.append(error)

    worker_thread = threading.Thread(target=supply, daemon=True)
    worker_thread.start()
    try:
        started = _wait(
            lambda: sorted(gate.parent.glob("started-*")),
            timeout=120,
            message="the first attempt never started",
        )
        assert len(started) == 1
        before = scheduler_client.service_info(registry.paths.control, paths.bids, checkout=root)
        assert before["source_digest"] == first["source_digest"]

        (root / "nro/_live_upgrade_marker.py").write_text('"""Release 0.0.2."""\n')
        if variant != "code":
            # Release 0.0.2 migrates the table that holds the running attempt,
            # so the reloaded scheduler migrates under that attempt.
            source_text = ADDITIVE_MIGRATION if migrate else BREAKING_MIGRATION
            migration = (
                root / f"nro/orchestration/migrations/scheduler/v{SCHEMA_VERSION + 1:04d}.py"
            )
            migration.write_text(source_text.replace("DESTINATION", str(SCHEMA_VERSION + 1)))
        (root / "pyproject.toml").write_text('[project]\nname="nro"\nversion="0.0.2"\n')
        git(root, "add", ".")
        git(root, "commit", "-m", "Release 0.0.2")
        installation["release"] = ReleaseStore(branches).approve(
            root, "0.0.2", pr="test#2", attest_merged=True
        )
        from nro.site.shared_installation import reload_live_scheduler

        second = activate(
            registry,
            root,
            installation=installation,
            installation_path=root / ".nro-installation.json",
            live=True,
        )
        assert second["source_digest"] != first["source_digest"]
        # Open the gate as soon as the reload is requested, so the old shell
        # reports its completion while the scheduler is re-executing.
        from nro.orchestration import scheduler_bus

        original_reload = scheduler_client.reload_service
        reloading_at_completion = []

        def reload_then_release(*args, **kwargs):
            result = original_reload(*args, **kwargs)
            _wait(
                lambda: scheduler_bus.reloading(registry.paths.control),
                timeout=30,
                message="the scheduler never marked its lease as reloading",
            )
            gate.write_text("")
            reloading_at_completion.append(bool(scheduler_bus.reloading(registry.paths.control)))
            return result

        monkeypatch.setattr(scheduler_client, "reload_service", reload_then_release)
        if upgraded:
            after = reload_live_scheduler(
                registry, checkout=root, source_digest=second["source_digest"], poll_interval=0.1
            )
        else:
            with pytest.raises(RuntimeError, match="invalidate 1 in-flight attempt"):
                reload_live_scheduler(
                    registry,
                    checkout=root,
                    source_digest=second["source_digest"],
                    poll_interval=0.1,
                )
            # The installer restores the previous binding when the reload fails.
            implementation_path(registry.paths.control).write_text(json.dumps(first))
            after = _wait(
                lambda: (
                    read_active(registry.paths.control)
                    and not scheduler_bus.reloading(registry.paths.control)
                    and scheduler_client.service_info(
                        registry.paths.control, paths.bids, checkout=root
                    )
                ),
                timeout=120,
                message="the previous release never resumed",
            )
            assert after["source_digest"] == first["source_digest"]
        assert reloading_at_completion == [True]
        assert after["schema_version"] == SCHEMA_VERSION + (1 if migrate else 0)

        # The scheduler process, and so its allocation, survived the reload.
        assert after["pid"] == before["pid"]
        assert after["generation"] > before["generation"]
        assert read_active(registry.paths.control)["token"]

        worker_thread.join(timeout=180)
        assert not worker_thread.is_alive(), "the worker never finished"
        assert supply_errors == []
    finally:
        gate.parent.mkdir(exist_ok=True)
        gate.write_text("")
        scheduler_client.shutdown_service(
            registry.paths.control, paths.bids, checkout=root, allow_changed_checkout=True
        )

    assert sorted(path.name for path in gate.parent.glob("started-*")) == [
        "started-sub-01_result.txt",
        "started-sub-02_result.txt",
    ]
    for output in outputs.values():
        published = paths.output_project("demo") / output.relative_to(paths.source_project("demo"))
        assert published.read_text() == "done"
    # This process runs release 0.0.1, which refuses a migrated registry, so
    # read the database directly.
    with sqlite3.connect(registry.paths.database) as db:
        db.row_factory = sqlite3.Row
        attempts = db.execute("SELECT * FROM attempts ORDER BY id").fetchall()
        submissions = db.execute("SELECT COUNT(*) FROM scheduler_submissions").fetchone()[0]
        schema = db.execute("PRAGMA user_version").fetchone()[0]
    assert schema == SCHEMA_VERSION + (1 if migrate else 0)
    assert ("live_probe" in attempts[0].keys()) is migrate
    assert not list(ControlPaths(registry.paths.control).service.glob("reload-*"))
    # One worker ran both attempts. After a reload the second attempt ran
    # after the worker re-executed into 0.0.2; after a rollback it stayed on
    # 0.0.1.
    assert [row["state"] for row in attempts] == ["success", "success"]
    assert len({row["worker_id"] for row in attempts}) == 1
    assert submissions == 0
    logs = "\n".join(
        path.read_text(errors="replace")
        for path in ControlPaths(registry.paths.control).root.rglob("*.log")
    )
    assert ("re-executing between claims" in logs) is upgraded
    assert (
        json.loads(implementation_path(registry.paths.control).read_text())["source_digest"]
        == (second if upgraded else first)["source_digest"]
    )

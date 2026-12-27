"""Branch-owned scientific records stored beside the shared scheduler registry."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Mapping, Sequence

import yaml

from nro.definitions.store import fingerprint
from nro.orchestration.branches import BranchRecord
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.migrations import RegistrySchema, migrate_database
from nro.orchestration.migrations.baseline import WORKFLOW_SQL
from nro.orchestration.migrations.scientific import MIGRATIONS
from nro.orchestration.registry import RegistryLock, ensure_shared_directory
from nro.orchestration.sql_values import JSON_VALUES, chunks, json_values
from nro.orchestration.workflow_registry import (
    WorkflowRegistry,
    lineage_directory_label,
)

APPLICATION_ID = 0x4E524F42  # NROB: branch state, distinct from the scheduler database.
BASELINE_VERSION = 6
BASELINE_SQL = (
    """
CREATE TABLE identity (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE work_items (
    work_item_key TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    contract_json TEXT NOT NULL,
    contract_fingerprint TEXT NOT NULL,
    observation_json TEXT
);
"""
    + WORKFLOW_SQL
)
SCHEMA_DEFINITION = RegistrySchema(
    name="scientific",
    application_id=APPLICATION_ID,
    baseline_version=BASELINE_VERSION,
    baseline_sql=BASELINE_SQL,
    migrations=MIGRATIONS,
)
SCHEMA_VERSION = SCHEMA_DEFINITION.version


@cache
def current_schema_sql() -> str:
    """Generate the current scientific schema only when a database must be created."""
    return SCHEMA_DEFINITION.sql()


@dataclass(frozen=True)
class BranchWorkItem:
    """A scientific contract revision and optional evidence about its artifact.

    Observations are supplied by the scientific validator. They are not worker
    state, scheduling authority, or proof that outputs still exist.
    """

    key: str
    revision: int
    contract: dict
    contract_fingerprint: str
    observation: dict | None


def _store_files(
    db: sqlite3.Connection, records: Mapping[str, tuple[int, int, int, str, str]]
) -> None:
    db.executemany(
        """INSERT INTO planning_files(path,size,mtime_ns,ctime_ns,kind,digest)
           VALUES (?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET
           size=excluded.size,mtime_ns=excluded.mtime_ns,
           ctime_ns=excluded.ctime_ns,kind=excluded.kind,digest=excluded.digest""",
        (
            (path, size, mtime_ns, ctime_ns, kind, digest)
            for path, (size, mtime_ns, ctime_ns, kind, digest) in records.items()
        ),
    )


def _store_plans(
    db: sqlite3.Connection, plans: Mapping[str, tuple[str, bytes]], updated_at: str
) -> None:
    """Store plans and discard superseded entries for the same request scopes."""
    for cache_key, (scope_key, payload) in plans.items():
        db.execute(
            "DELETE FROM planning_cache WHERE scope_key=? AND cache_key!=?",
            (scope_key, cache_key),
        )
        db.execute(
            """INSERT INTO planning_cache(cache_key,scope_key,payload,updated_at)
               VALUES (?,?,?,?) ON CONFLICT(cache_key) DO UPDATE SET
               scope_key=excluded.scope_key,payload=excluded.payload,
               updated_at=excluded.updated_at""",
            (cache_key, scope_key, payload, updated_at),
        )


@dataclass
class _PlanningSession:
    """Planning-cache rows read once per planning pass, with buffered updates."""

    files: dict[str, tuple[int, int, int, str, str]]
    plans: dict[str, tuple[str, bytes]]
    new_files: dict[str, tuple[int, int, int, str, str]]
    new_plans: dict[str, tuple[str, bytes]]
    dropped_plans: set[str]


class BranchRegistry(WorkflowRegistry):
    """Store scientific state for one globally registered branch.

    All checkouts use the same centrally derived database path. This database
    contains no worker pool, execution claims, or concurrency settings. Registry
    identity, schema versions, and checkout locations are not scientific inputs.
    Obtain handles through BranchStore when resolving a checkout's authority.
    """

    def __init__(self, control: Path, record: BranchRecord, *, lock_timeout: float = 120) -> None:
        """Bind the canonical location and expected registration without creating files."""
        self.control = Path(control).expanduser().resolve()
        self.record = record
        self.root = ControlPaths(self.control).branch(record.name)
        self.paths = SimpleNamespace(workflows=self.root / "workflows")
        self.database = self.root / "registry.sqlite3"
        self.lock_timeout = lock_timeout
        self._planning: _PlanningSession | None = None

    def _location(self) -> None:
        if self.root.resolve() != self.root or self.database.resolve() != self.database:
            raise ValueError("Branch registry location cannot be redirected through a symlink")

    def _identity(self) -> dict[str, str]:
        return {
            "branch": self.record.name,
            "registry_id": self.record.registry_id,
            "scheduler_control": str(self.control),
        }

    def _lock(self) -> RegistryLock:
        self._location()
        return RegistryLock(
            self.root / "registry.lock",
            self.root / "registry.recovery-lock",
            timeout=self.lock_timeout,
        )

    def _connect(self, *, write: bool = False, check_schema: bool = True) -> sqlite3.Connection:
        self._location()
        if not self.database.is_file():
            raise FileNotFoundError(f"Missing registered branch database: {self.database}")
        uri = self.database.as_uri() + ("?mode=rw" if write else "?mode=ro")
        db = sqlite3.connect(uri, uri=True, timeout=60)
        db.row_factory = sqlite3.Row
        try:
            if db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
                raise ValueError(f"Not an nro branch registry: {self.database}")
            identity = dict(db.execute("SELECT key,value FROM identity"))
            if identity != self._identity():
                raise ValueError(
                    f"Branch registry identity does not match its central registration: {self.database}"
                )
            if check_schema and db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported scientific registry schema for branch {self.record.name}"
                )
            if write:
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("PRAGMA synchronous=FULL")
            return db
        except BaseException:
            db.close()
            raise

    def validate_identity(self) -> None:
        """Verify the registration binding without interpreting branch-specific tables."""
        with self._lock():
            self._connect(check_schema=False).close()

    def stored_schema_version(self) -> int:
        """Read this branch's schema marker without requiring the current version."""
        with self._lock():
            db = self._connect(check_schema=False)
            try:
                return int(db.execute("PRAGMA user_version").fetchone()[0])
            finally:
                db.close()

    def migrate_schema(self) -> Path | None:
        """Atomically migrate this branch registry from a supported baseline version."""
        self._location()
        with self._lock():
            return migrate_database(self.database, SCHEMA_DEFINITION)

    def rebuild_schema(self) -> Path | None:
        """Replace an incompatible scientific registry without migrating its records.

        Workflow snapshots on disk repopulate workflow history. Work items are
        rediscovered or registered on demand from current artifacts and definitions.
        """
        with self._lock():
            db = self._connect(check_schema=False)
            try:
                stored = int(db.execute("PRAGMA user_version").fetchone()[0])
                if stored == SCHEMA_VERSION:
                    return None
            finally:
                db.close()
        self.rebuild([], [])
        return self.root / "registry-before-repair.sqlite3"

    def initialize(self) -> None:
        """Create an empty scientific registry atomically, or validate an existing binding.

        Never replace or merge an existing database. The central registration
        publisher calls this before making a new branch visible.
        """
        self._location()
        ensure_shared_directory(self.root)
        with self._lock():
            if self.database.exists():
                self._connect(check_schema=False).close()
                return
            temporary = self.root / f".initializing-{uuid.uuid4().hex}.sqlite3"
            try:
                db = sqlite3.connect(temporary)
                try:
                    db.execute("PRAGMA journal_mode=DELETE")
                    db.execute("PRAGMA synchronous=FULL")
                    db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                    db.executescript(current_schema_sql())
                    db.executemany("INSERT INTO identity VALUES (?,?)", self._identity().items())
                    db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    db.commit()
                finally:
                    db.close()
                temporary.chmod(0o664)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                temporary.rename(self.database)
                directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock():
            db = self._connect(write=write)
            try:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
                if write:
                    db.commit()
            except BaseException:
                db.rollback()
                raise
            finally:
                db.close()

    @staticmethod
    def _decode(row: sqlite3.Row) -> BranchWorkItem:
        return BranchWorkItem(
            row["work_item_key"],
            row["revision"],
            json.loads(row["contract_json"]),
            row["contract_fingerprint"],
            json.loads(row["observation_json"]) if row["observation_json"] else None,
        )

    def work_items(self) -> tuple[BranchWorkItem, ...]:
        """Read this branch's scientific records without consulting or changing the pool."""
        with self._connection() as db:
            return tuple(
                self._decode(row)
                for row in db.execute("SELECT * FROM work_items ORDER BY work_item_key")
            )

    def work_item_revisions(self, keys: Sequence[str] | None = None) -> dict[str, int | None]:
        """Read contract revisions without decoding their scientific payloads."""
        if keys is None:
            with self._connection() as db:
                return {
                    str(row["work_item_key"]): int(row["revision"])
                    for row in db.execute("SELECT work_item_key,revision FROM work_items")
                }
        selected = tuple(dict.fromkeys(str(key) for key in keys))
        revisions: dict[str, int | None] = dict.fromkeys(selected)
        with self._connection() as db:
            for batch in chunks(selected):
                if not batch:
                    continue
                rows = db.execute(
                    f"SELECT work_item_key,revision FROM work_items "
                    f"WHERE work_item_key IN ({JSON_VALUES})",
                    (json_values(batch),),
                )
                revisions.update((str(row[0]), int(row[1])) for row in rows)
        return revisions

    def cached_plan(self, cache_key: str) -> tuple[WorkItemSpec, ...] | None:
        """Load one compiled participant plan from reconstructible private state."""
        from nro.orchestration.compiled_request import decode_spec

        session = self._planning
        if session is not None:
            stored = session.plans.get(cache_key)
            compressed = None if stored is None else stored[1]
        else:
            with self._connection() as db:
                row = db.execute(
                    "SELECT payload FROM planning_cache WHERE cache_key=?", (cache_key,)
                ).fetchone()
            compressed = None if row is None else row[0]
        if compressed is None:
            return None
        try:
            payload = json.loads(zlib.decompress(compressed).decode("utf-8"))
            if not isinstance(payload, list):
                raise ValueError("Cached participant plan is not a specification list")
            return tuple(decode_spec(item) for item in payload)
        except (KeyError, TypeError, UnicodeError, ValueError, zlib.error):
            if session is not None:
                session.plans.pop(cache_key, None)
                session.new_plans.pop(cache_key, None)
                session.dropped_plans.add(cache_key)
                return None
            with self._connection(write=True) as db:
                db.execute("DELETE FROM planning_cache WHERE cache_key=?", (cache_key,))
            return None

    def cache_plan(
        self,
        scope_key: str,
        cache_key: str,
        work_items: tuple[WorkItemSpec, ...],
    ) -> None:
        """Store one plan and discard superseded entries for the same request scope."""
        from nro.orchestration.compiled_request import encode_spec
        from nro.orchestration.registry import utcnow

        payload = zlib.compress(
            json.dumps(
                [encode_spec(item) for item in work_items],
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        )
        session = self._planning
        if session is not None:
            for stale in [
                key
                for key, (scope, _) in session.plans.items()
                if scope == scope_key and key != cache_key
            ]:
                del session.plans[stale]
                session.new_plans.pop(stale, None)
            session.plans[cache_key] = (scope_key, payload)
            session.new_plans[cache_key] = (scope_key, payload)
            session.dropped_plans.discard(cache_key)
            return
        with self._connection(write=True) as db:
            _store_plans(db, {cache_key: (scope_key, payload)}, utcnow())

    def planning_file_records(
        self, paths: Sequence[str]
    ) -> dict[str, tuple[int, int, int, str, str]]:
        """Return cached signatures for the requested source files."""
        selected = tuple(dict.fromkeys(paths))
        if not selected:
            return {}
        records: dict[str, tuple[int, int, int, str, str]] = {}
        if self._planning is not None:
            files = self._planning.files
            return {path: files[path] for path in selected if path in files}
        with self._connection() as db:
            for batch in chunks(selected):
                for row in db.execute(
                    f"SELECT path,size,mtime_ns,ctime_ns,kind,digest FROM planning_files "
                    f"WHERE path IN ({JSON_VALUES})",
                    (json_values(batch),),
                ):
                    records[str(row["path"])] = (
                        int(row["size"]),
                        int(row["mtime_ns"]),
                        int(row["ctime_ns"]),
                        str(row["kind"]),
                        str(row["digest"]),
                    )
        return records

    def record_planning_files(self, records: Mapping[str, tuple[int, int, int, str, str]]) -> None:
        """Publish newly computed source signatures for later planning passes."""
        if not records:
            return
        if self._planning is not None:
            self._planning.files.update(records)
            self._planning.new_files.update(records)
            return
        with self._connection(write=True) as db:
            _store_files(db, records)

    @contextmanager
    def planning_session(self) -> Iterator[None]:
        """Serve one planning pass's cache reads and writes with two lock acquisitions.

        Planning otherwise takes the registry lock several times per participant.
        The cached rows are safe to read once: file signatures are checked against
        the current stat before use, and plan keys bind every scientific input.
        Buffered updates are written when the pass ends, even if it fails, so
        completed participants keep their cache entries.
        """
        if self._planning is not None:
            yield
            return
        with self._connection() as db:
            files = {
                str(row[0]): (int(row[1]), int(row[2]), int(row[3]), str(row[4]), str(row[5]))
                for row in db.execute(
                    "SELECT path,size,mtime_ns,ctime_ns,kind,digest FROM planning_files"
                )
            }
            plans = {
                str(row[0]): (str(row[1]), bytes(row[2]))
                for row in db.execute("SELECT cache_key,scope_key,payload FROM planning_cache")
            }
        session = _PlanningSession(files, plans, {}, {}, set())
        self._planning = session
        try:
            yield
        finally:
            self._planning = None
            if session.new_files or session.new_plans or session.dropped_plans:
                from nro.orchestration.registry import utcnow

                with self._connection(write=True) as db:
                    _store_files(db, session.new_files)
                    if session.dropped_plans:
                        db.executemany(
                            "DELETE FROM planning_cache WHERE cache_key=?",
                            ((key,) for key in sorted(session.dropped_plans)),
                        )
                    _store_plans(db, session.new_plans, utcnow())

    def record_work_item(
        self,
        key: str,
        contract: Mapping,
        *,
        expected_revision: int | None,
    ) -> BranchWorkItem:
        """Create or update a contract, rejecting edits based on an outdated revision.

        The caller supplies the compiled scientific contract, not raw user
        configuration or an execution recipe. None means the caller expects
        no existing record. Equivalent contracts
        retain their revision and observations. A substantive change increments
        the revision and clears observations; this method does not schedule work.
        """
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a nonempty work-item key")
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 1
        ):
            raise ValueError("Expected a positive work-item revision or None")
        value = dict(contract)
        serialized = json.dumps(value, sort_keys=True, allow_nan=False)
        digest = fingerprint(value)
        with self._connection(write=True) as db:
            row = db.execute("SELECT * FROM work_items WHERE work_item_key=?", (key,)).fetchone()
            current = row["revision"] if row else None
            if current != expected_revision:
                raise ValueError(
                    "Scientific work item changed; read the current revision before retrying"
                )
            if row and row["contract_fingerprint"] == digest:
                return self._decode(row)
            revision = (current or 0) + 1
            db.execute(
                "INSERT INTO work_items VALUES (?,?,?,?,NULL) ON CONFLICT(work_item_key) "
                "DO UPDATE SET revision=excluded.revision, contract_json=excluded.contract_json, "
                "contract_fingerprint=excluded.contract_fingerprint, observation_json=NULL",
                (key, revision, serialized, digest),
            )
            return self._decode(
                db.execute("SELECT * FROM work_items WHERE work_item_key=?", (key,)).fetchone()
            )

    def record_observation(self, key: str, observation: Mapping, *, expected_revision: int) -> None:
        """Attach validator evidence only if the observed contract is still current."""
        serialized = json.dumps(dict(observation), sort_keys=True, allow_nan=False)
        with self._connection(write=True) as db:
            result = db.execute(
                "UPDATE work_items SET observation_json=? WHERE work_item_key=? AND revision=?",
                (serialized, key, expected_revision),
            )
            if result.rowcount != 1:
                raise ValueError("Scientific work item changed before its observation was recorded")

    def record_observations(self, observations: Mapping[str, tuple[int, Mapping]]) -> int:
        """Attach assessment results to the contract revisions they observed.

        An observation of a superseded or removed revision describes a contract
        that no longer applies, so it is skipped rather than recorded. Returns
        the number skipped.
        """
        if not observations:
            return 0
        skipped = 0
        with self._connection(write=True) as db:
            for key, (revision, observation) in observations.items():
                result = db.execute(
                    "UPDATE work_items SET observation_json=? WHERE work_item_key=? AND revision=?",
                    (
                        json.dumps(dict(observation), sort_keys=True, allow_nan=False),
                        key,
                        revision,
                    ),
                )
                if result.rowcount != 1:
                    skipped += 1
        return skipped

    def record_work_item_graph(
        self,
        work_items: tuple[WorkItemSpec, ...],
        *,
        expected_revisions: Mapping[str, int | None],
    ) -> tuple[BranchWorkItem, ...]:
        """Atomically record a compiled graph without making storage location scientific.

        Supply the revision read for every submitted work item. A concurrent change
        rejects the entire batch. Equivalent contracts preserve their observations;
        execution recipes and resource requirements belong to the scheduler handoff.
        """
        from nro.orchestration.artifact_resolution import scientific_contracts

        contracts = scientific_contracts(work_items)
        if set(contracts) != set(expected_revisions):
            raise ValueError("Expected revisions must cover exactly the submitted graph")
        with self._connection(write=True) as db:
            current = {}
            for key in contracts:
                row = db.execute(
                    "SELECT * FROM work_items WHERE work_item_key=?", (key,)
                ).fetchone()
                if (row["revision"] if row else None) != expected_revisions[key]:
                    raise ValueError(
                        "Scientific graph changed; read current revisions before retrying"
                    )
                current[key] = row
            for key, value in contracts.items():
                digest = fingerprint(value)
                row = current[key]
                if row and row["contract_fingerprint"] == digest:
                    continue
                db.execute(
                    """INSERT INTO work_items VALUES (?,?,?,?,NULL)
                    ON CONFLICT(work_item_key) DO UPDATE SET revision=excluded.revision,
                    contract_json=excluded.contract_json, contract_fingerprint=excluded.contract_fingerprint,
                    observation_json=NULL""",
                    (
                        key,
                        (row["revision"] if row else 0) + 1,
                        json.dumps(value, sort_keys=True, allow_nan=False),
                        digest,
                    ),
                )
            return tuple(
                self._decode(
                    db.execute("SELECT * FROM work_items WHERE work_item_key=?", (key,)).fetchone()
                )
                for key in contracts
            )

    def connection(self, *, write: bool = False):
        """Open a serialized scientific transaction; this store has no scheduler tables."""
        return self._connection(write=write)

    def rebuild(
        self,
        workflows: list[dict],
        work_items: list[dict],
        *,
        owned_lineages: list[dict] | None = None,
    ) -> None:
        """Replace scientific state from admitted records, keeping a recovery copy.

        The caller must reserve branch maintenance and stop its attempts first.
        This does not remove artifacts, execution history, configuration snapshots,
        or another branch's records. Unadmitted observations are discarded.
        """
        self._location()
        ensure_shared_directory(self.root)
        with self._lock():
            temporary = self.root / f".rebuilding-{uuid.uuid4().hex}.sqlite3"
            try:
                db = sqlite3.connect(temporary)
                try:
                    db.executescript(current_schema_sql())
                    db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                    db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    db.executemany("INSERT INTO identity VALUES (?,?)", self._identity().items())
                    lineage_ids: dict[str, int] = {}
                    for record in owned_lineages or []:
                        configuration = record["configuration"]
                        expected_directory = lineage_directory_label(
                            str(configuration["id"]), str(record["lineage_fingerprint"])
                        )
                        if record["directory_label"] != expected_directory:
                            raise ValueError(
                                "Owned lineage has a nondeterministic directory; expected "
                                f"{expected_directory}"
                            )
                        cursor = db.execute(
                            """INSERT INTO module_lineages(
                                configuration_class,config_id,config_fingerprint,
                                lineage_fingerprint,resolved_yaml,directory_label,created_at
                            ) VALUES (?,?,?,?,?,?,?)""",
                            (
                                record["configuration_class"],
                                configuration["id"],
                                configuration["fingerprint"],
                                record["lineage_fingerprint"],
                                yaml.safe_dump(configuration["resolved"], sort_keys=False),
                                record["directory_label"],
                                record["updated_at"],
                            ),
                        )
                        lineage_ids[str(record["lineage_fingerprint"])] = int(cursor.lastrowid)
                    for record in owned_lineages or []:
                        lineage_id = lineage_ids[str(record["lineage_fingerprint"])]
                        for upstream in record["upstream"]:
                            upstream_id = lineage_ids.get(str(upstream["lineage_fingerprint"]))
                            if upstream_id is not None:
                                db.execute(
                                    "INSERT INTO module_lineage_dependencies VALUES (?,?,?)",
                                    (lineage_id, upstream_id, upstream["role"]),
                                )
                    for payload in workflows:
                        for table, rows in (
                            ("module_lineages", payload["lineages"]),
                            ("module_lineage_dependencies", payload["dependencies"]),
                            ("workflow_revisions", [payload["revision"]]),
                            ("workflow_bindings", payload["bindings"]),
                        ):
                            columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
                            for row in rows:
                                db.execute(
                                    f"INSERT OR IGNORE INTO {table} ({','.join(columns)}) "
                                    f"VALUES ({','.join('?' for _ in columns)})",
                                    [row[key] for key in columns],
                                )
                    for row in work_items:
                        db.execute(
                            "INSERT INTO work_items VALUES (?,?,?,?,NULL)",
                            (
                                row["key"],
                                row["revision"],
                                json.dumps(row["contract"], sort_keys=True),
                                fingerprint(row["contract"]),
                            ),
                        )
                    from nro.orchestration.registry import utcnow

                    for path in sorted(self.paths.workflows.glob("*/*_workflow.yml")):
                        snapshot = yaml.safe_load(path.read_text())
                        existing = db.execute(
                            "SELECT definition_fingerprint FROM workflow_revisions WHERE workflow_id=? AND revision=?",
                            (snapshot["workflow_id"], snapshot["revision"]),
                        ).fetchone()
                        if existing:
                            if existing[0] != snapshot["definition_fingerprint"]:
                                raise ValueError(
                                    "Stored workflow snapshot conflicts with admitted scientific records"
                                )
                            continue
                        resolved = dict(
                            selections=snapshot["selections"],
                            configurations={
                                key: value["resolved"]
                                for key, value in snapshot["configurations"].items()
                            },
                        )
                        db.execute(
                            """INSERT INTO workflow_revisions(workflow_id,revision,definition_fingerprint,
                            source_path,resolved_yaml,created_at) VALUES (?,?,?,?,?,?)""",
                            (
                                snapshot["workflow_id"],
                                snapshot["revision"],
                                snapshot["definition_fingerprint"],
                                str(path),
                                yaml.safe_dump(resolved),
                                utcnow(),
                            ),
                        )
                    db.commit()
                finally:
                    db.close()
                temporary.chmod(0o664)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                backup = self.root / "registry-before-repair.sqlite3"
                if backup.is_symlink():
                    raise ValueError("Repair backup cannot be a symlink")
                if self.database.exists():
                    shutil.copy2(self.database, backup)
                os.replace(temporary, self.database)
                descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                temporary.unlink(missing_ok=True)

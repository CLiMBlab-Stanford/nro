"""Persist retryable scheduler requests without using a filesystem mailbox."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Executor, Future
from typing import Callable

from nro.definitions.store import fingerprint
from nro.orchestration.registry import RegistryLockTimeout, utcnow
from nro.orchestration.scheduler_bus import validate_message

REQUEST_REGISTRATION_TIMEOUT_SECONDS = 0.25


class RetryableSchedulerRequest(RuntimeError):
    """Leave a durable request unresolved for the replacement scheduler."""


def cancel_orphaned_for_maintenance(
    registry,
    *,
    launch_token: str | None = None,
    preserve_ids: tuple[str, ...] = (),
) -> int:
    """Complete unfinished requests after their scheduler epoch has ended.

    Installation maintenance calls this only while taking exclusive registry
    ownership. A live scheduler or another viable launch claim leaves every
    request untouched. A one-shot coordinator may supply its launch token and
    preserve its own request while cancelling work from the dead epoch.
    Terminal responses let surviving clients fail promptly instead of retrying
    work across an installation cutover.
    """
    from nro.orchestration.scheduler_bus import (
        _launch_abandoned,
        clear_progress,
        read_active,
        read_launch,
    )

    response = json.dumps(
        {
            "error": "Scheduler request was cancelled for shared installation maintenance",
            "error_type": "SchedulerError",
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    identifiers: tuple[str, ...] = ()
    preserved = frozenset(preserve_ids)
    with registry.connection(write=True) as db:
        launch = read_launch(registry.paths.control)
        owns_launch = bool(
            launch_token is not None and launch is not None and launch.get("token") == launch_token
        )
        if not owns_launch and (
            read_active(registry.paths.control) is not None
            or (launch is not None and not _launch_abandoned(launch))
        ):
            return 0
        identifiers = tuple(
            str(row[0])
            for row in db.execute(
                "SELECT id FROM scheduler_requests WHERE state IN ('pending','running')"
            )
            if str(row[0]) not in preserved
        )
        if identifiers:
            db.executemany(
                "UPDATE scheduler_requests SET state='completed',response_json=?,updated_at=? "
                "WHERE id=? AND state IN ('pending','running')",
                ((response, utcnow(), identifier) for identifier in identifiers),
            )
    for identifier in identifiers:
        clear_progress(registry.paths.control, identifier)
    return len(identifiers)


def _encoded(record: dict) -> tuple[str, str]:
    payload = json.dumps(record, separators=(",", ":"), sort_keys=True)
    return payload, fingerprint(record)


def prepare(registry) -> tuple[dict, ...]:
    """Recover interrupted requests and return records awaiting execution."""
    with registry.connection(write=True) as db:
        db.execute(
            "UPDATE scheduler_requests SET state='pending',updated_at=? WHERE state='running'",
            (utcnow(),),
        )
        db.execute(
            "DELETE FROM scheduler_requests "
            "WHERE state='completed' AND datetime(updated_at) < datetime('now','-1 hour')"
        )
        rows = db.execute(
            "SELECT record_json FROM scheduler_requests WHERE state='pending' ORDER BY created_at,id"
        ).fetchall()
    return tuple(validate_message(json.loads(row[0])) for row in rows)


def lookup(registry, record: dict) -> dict | None:
    """Return a request's committed response, if any, without registering it."""
    _encoded_record, digest = _encoded(record)
    with registry.connection(session_timeout=REQUEST_REGISTRATION_TIMEOUT_SECONDS) as db:
        row = db.execute(
            "SELECT record_fingerprint,state,response_json FROM scheduler_requests WHERE id=?",
            (record["id"],),
        ).fetchone()
    if row is None:
        return None
    if row["record_fingerprint"] != digest:
        raise ValueError("Scheduler request identity was reused with different content")
    if row["state"] == "completed":
        return json.loads(row["response_json"])
    return None


SLOW_REGISTRATION_SECONDS = 1.0


def register(registry, record: dict) -> dict | None:
    """Register one request or return its previously committed response."""
    started = time.monotonic()
    try:
        return _register(registry, record, started)
    finally:
        elapsed = time.monotonic() - started
        if elapsed >= SLOW_REGISTRATION_SECONDS:
            payload = record.get("payload") or {}
            print(
                f"Slow request registration: {elapsed:.1f}s for "
                f"{record.get('kind')}/{payload.get('operation')}"
                f"{'/' + str(payload['action']) if payload.get('action') else ''} "
                f"from {record.get('user')}",
                flush=True,
            )


def _register(registry, record: dict, started: float) -> dict | None:
    encoded, digest = _encoded(record)
    encoding_seconds = time.monotonic() - started
    if encoding_seconds >= SLOW_REGISTRATION_SECONDS:
        print(
            f"Slow request encoding: {encoding_seconds:.1f}s for "
            f"{len(encoded)} bytes ({record.get('kind')})",
            flush=True,
        )
    now = utcnow()
    with registry.connection(session_timeout=REQUEST_REGISTRATION_TIMEOUT_SECONDS) as db:
        row = db.execute(
            "SELECT record_fingerprint,state,response_json FROM scheduler_requests WHERE id=?",
            (record["id"],),
        ).fetchone()
    if row is None:
        with registry.connection(
            write=True,
            session_timeout=REQUEST_REGISTRATION_TIMEOUT_SECONDS,
        ) as db:
            row = db.execute(
                "SELECT record_fingerprint,state,response_json FROM scheduler_requests WHERE id=?",
                (record["id"],),
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO scheduler_requests "
                    "(id,kind,record_fingerprint,record_json,state,response_json,created_at,updated_at) "
                    "VALUES (?,?,?,?, 'pending',NULL,?,?)",
                    (record["id"], record["kind"], digest, encoded, now, now),
                )
                return None
    if row["record_fingerprint"] != digest:
        raise ValueError("Scheduler request identity was reused with different content")
    if row["state"] == "completed":
        return json.loads(row["response_json"])
    return None


def _execute(registry, record: dict, operation: Callable[[dict], dict]) -> dict:
    """Claim, execute, and commit one durable request."""
    completed = register(registry, record)
    if completed is not None:
        return completed
    with registry.connection(write=True) as db:
        row = db.execute(
            "SELECT state,response_json FROM scheduler_requests WHERE id=?", (record["id"],)
        ).fetchone()
        if row["state"] == "completed":
            return json.loads(row["response_json"])
        db.execute(
            "UPDATE scheduler_requests SET state='running',updated_at=? WHERE id=?",
            (utcnow(), record["id"]),
        )
    try:
        response = operation(record)
    except (RegistryLockTimeout, RetryableSchedulerRequest):
        # The durable record remains running and may be reclaimed by the same
        # request identity after the competing transaction releases the lock.
        raise
    except BaseException as error:
        response = {"error": str(error), "error_type": type(error).__name__}
    encoded = json.dumps(response, separators=(",", ":"), sort_keys=True)
    with registry.connection(write=True) as db:
        db.execute(
            "UPDATE scheduler_requests SET state='completed',response_json=?,updated_at=? WHERE id=?",
            (encoded, utcnow(), record["id"]),
        )
        if record["kind"] == "command":
            db.execute(
                "DELETE FROM scheduler_requests "
                "WHERE state='completed' AND datetime(updated_at) < datetime('now','-1 hour')"
            )
    from nro.orchestration.scheduler_bus import clear_progress

    clear_progress(registry.paths.control, str(record["id"]))
    return response


class RequestCoordinator:
    """Deduplicate durable requests and route each identity to one executor."""

    def __init__(self, registry, operation: Callable[[dict], dict]) -> None:
        """Bind the registry and validated request operation."""
        self.registry = registry
        self.operation = operation
        self._lock = threading.Lock()
        self._inflight: dict[str, Future] = {}
        self._registering: set[str] = set()

    @staticmethod
    def completed(response: dict) -> Future:
        """Return a resolved future containing a committed response."""
        future: Future = Future()
        future.set_result(response)
        return future

    def submit(self, record: dict, executor: Executor) -> Future:
        """Return the existing request future or schedule its first execution."""
        identifier = str(record["id"])
        with self._lock:
            existing = self._inflight.get(identifier)
            if existing is not None:
                return existing
            if identifier in self._registering:
                # A resent copy arrived while the first is still being
                # encoded and registered. Encoding a large record again would
                # only repeat that work, so the client keeps polling.
                return self.completed({"pending": identifier})
            self._registering.add(identifier)
        try:
            return self._submit_registering(record, executor, identifier)
        finally:
            with self._lock:
                self._registering.discard(identifier)

    def _submit_registering(self, record: dict, executor: Executor, identifier: str) -> Future:
        # A batching executor registers the request inside the transaction
        # that also applies it and records its response, so the request costs
        # no separate commit. Until that commit, the client keeps the record
        # and resends it to a replacement scheduler.
        if getattr(executor, "registers_in_batch", False):
            response = lookup(self.registry, record)
        else:
            response = register(self.registry, record)
        if response is not None:
            return self.completed(response)
        with self._lock:
            existing = self._inflight.get(identifier)
            if existing is not None:
                return existing
            future = executor.submit(_execute, self.registry, record, self.operation)
            self._inflight[identifier] = future

            def release(_future: Future) -> None:
                with self._lock:
                    if self._inflight.get(identifier) is _future:
                        self._inflight.pop(identifier, None)

            future.add_done_callback(release)
            return future

    def has_inflight(self) -> bool:
        """Return whether any durable request is still executing."""
        with self._lock:
            return bool(self._inflight)

    def run(self, record: dict) -> dict:
        """Execute one request synchronously for a fenced one-shot coordinator."""
        return _execute(self.registry, record, self.operation)

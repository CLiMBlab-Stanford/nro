"""Check that a scheduler migration keeps in-flight attempts publishable.

A live reload migrates the registry while workers run attempts claimed under
the previous schema. ``dependency_state.check_completion`` accepts a result
only if the values recorded at claim time still match the registry. This
module compares those values in the pre-migration snapshot and the migrated
copy, before the copy replaces the registry, so a migration that would make
in-flight completions fail is rejected while the previous release can still
resume.
"""

from __future__ import annotations

import sqlite3

ACTIVE_STATES = ("queued", "running", "cancel_requested")


class InflightAttemptsChanged(RuntimeError):
    """The migration changes values that in-flight completions are checked against."""

    def __init__(self, attempt_ids: list[int]) -> None:
        """Record the affected attempts and summarize up to ten of them."""
        shown = ", ".join(str(value) for value in attempt_ids[:10])
        more = f" and {len(attempt_ids) - 10} more" if len(attempt_ids) > 10 else ""
        super().__init__(
            f"The migration would invalidate {len(attempt_ids)} in-flight attempt(s) "
            f"({shown}{more}); install this release with a drain instead"
        )
        self.attempt_ids = attempt_ids


def completion_fence(db: sqlite3.Connection) -> dict[int, tuple]:
    """Return, per active attempt, every value its completion is checked against."""
    placeholders = ",".join("?" for _ in ACTIVE_STATES)
    fence: dict[int, tuple] = {}
    for row in db.execute(
        f"""SELECT a.id, a.state, a.work_item_id, a.revision_fingerprint,
                   i.revision_fingerprint, i.artifact_fingerprint, i.current_generation
            FROM attempts a JOIN work_items i ON i.id=a.work_item_id
            WHERE a.state IN ({placeholders})""",
        ACTIVE_STATES,
    ):
        fence[int(row[0])] = tuple(row[1:])
    if not fence:
        return fence
    pins: dict[int, list] = {attempt_id: [] for attempt_id in fence}
    for row in db.execute(
        f"""SELECT pinned.attempt_id, pinned.upstream_work_item_id, pinned.generation,
                   upstream.artifact_state, upstream.current_generation
            FROM attempt_dependencies pinned
            JOIN work_items upstream ON upstream.id=pinned.upstream_work_item_id
            JOIN attempts a ON a.id=pinned.attempt_id
            WHERE a.state IN ({placeholders})""",
        ACTIVE_STATES,
    ):
        pins[int(row[0])].append(tuple(row[1:]))
    mutated = {
        int(row[0]) for row in db.execute("SELECT DISTINCT work_item_id FROM artifact_mutations")
    }
    return {
        attempt_id: (
            *values,
            tuple(sorted(pins[attempt_id])),
            values[1] in mutated or any(upstream[0] in mutated for upstream in pins[attempt_id]),
        )
        for attempt_id, values in fence.items()
    }


def check_inflight_attempts(before: sqlite3.Connection, after: sqlite3.Connection) -> None:
    """Raise InflightAttemptsChanged if the migration changes any completion fence."""
    old = completion_fence(before)
    new = completion_fence(after)
    changed = sorted(
        attempt_id for attempt_id, values in old.items() if new.get(attempt_id) != values
    )
    if changed:
        raise InflightAttemptsChanged(changed)

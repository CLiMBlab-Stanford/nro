"""Read and write the JSON documents kept beside work-item and execution rows.

The scheduler scans ``work_items`` and ``work_item_execution`` often, but only
claims, completions, assessment, and artifact-reuse lookups need their large
documents. Those live in the one-to-one tables ``work_item_payloads`` and
``work_item_execution_payloads``, so scans read only the narrow rows.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping

WORK_ITEM_PAYLOAD_COLUMNS = ("artifact_contract_json", "command_json", "input_paths_json")
EXECUTION_PAYLOAD_COLUMNS = (
    "context_json",
    "binding_sources_json",
    "provenance_json",
    "scientific_contract_json",
)


def work_item_payload_join(alias: str, payload: str = "payload") -> str:
    """Return the join that adds ``payload``'s documents to work-item rows named ``alias``."""
    return f"JOIN work_item_payloads {payload} ON {payload}.work_item_id={alias}.id"


def work_item_payload_columns(payload: str = "payload") -> str:
    """Return the select list of the work-item documents from ``payload``."""
    return ",".join(f"{payload}.{column}" for column in WORK_ITEM_PAYLOAD_COLUMNS)


def execution_payload_join(alias: str, payload: str = "execution_payload") -> str:
    """Return the join that adds execution documents to execution rows named ``alias``."""
    return (
        f"JOIN work_item_execution_payloads {payload} "
        f"ON {payload}.work_item_id={alias}.work_item_id"
    )


def execution_payload_columns(payload: str = "execution_payload") -> str:
    """Return the select list of the execution documents from ``payload``."""
    return ",".join(f"{payload}.{column}" for column in EXECUTION_PAYLOAD_COLUMNS)


def _upsert(
    database: sqlite3.Connection,
    table: str,
    columns: tuple[str, ...],
    work_item_id: int,
    values: Mapping[str, object],
) -> None:
    present = [column for column in columns if column in values]
    if not present:
        return
    if len(present) < len(columns):
        # SQLite checks NOT NULL on an upsert's proposed row before resolving
        # the conflict, so a partial update must name the existing row.
        cursor = database.execute(
            f"UPDATE {table} SET {','.join(f'{column}=?' for column in present)} "
            "WHERE work_item_id=?",
            (*(values[column] for column in present), work_item_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"Work item {work_item_id} has no stored {table} row to update")
        return
    assignments = ",".join(f"{column}=excluded.{column}" for column in present)
    database.execute(
        f"INSERT INTO {table}(work_item_id,{','.join(present)}) "
        f"VALUES (?,{','.join('?' for _ in present)}) "
        f"ON CONFLICT(work_item_id) DO UPDATE SET {assignments}",
        (work_item_id, *(values[column] for column in present)),
    )


def write_work_item_payload(
    database: sqlite3.Connection, work_item_id: int, values: Mapping[str, object]
) -> None:
    """Create or update a work item's documents from the matching keys of ``values``.

    A new work item must supply every document. Updating an existing one may
    supply only the documents that change.
    """
    _upsert(database, "work_item_payloads", WORK_ITEM_PAYLOAD_COLUMNS, work_item_id, values)


def write_execution_payload(
    database: sqlite3.Connection, work_item_id: int, values: Mapping[str, object]
) -> None:
    """Create or update an execution binding's documents from the matching keys of ``values``.

    A new binding must supply every document. Updating an existing one may
    supply only the documents that change.
    """
    _upsert(
        database,
        "work_item_execution_payloads",
        EXECUTION_PAYLOAD_COLUMNS,
        work_item_id,
        values,
    )


def with_work_item_payload(database: sqlite3.Connection, row: Mapping[str, object]) -> dict:
    """Return a work-item row with its documents added.

    Raises KeyError when the work item has no stored documents.
    """
    result = dict(row)
    payload = database.execute(
        f"SELECT {','.join(WORK_ITEM_PAYLOAD_COLUMNS)} FROM work_item_payloads WHERE work_item_id=?",
        (int(result["id"]),),
    ).fetchone()
    if payload is None:
        raise KeyError(f"Work item {result['id']} has no stored documents")
    result.update(zip(WORK_ITEM_PAYLOAD_COLUMNS, tuple(payload), strict=True))
    return result


def read_execution(database: sqlite3.Connection, work_item_id: int) -> dict | None:
    """Return a work item's execution binding with its documents, or None if it has none."""
    row = database.execute(
        f"""SELECT execution.*,{execution_payload_columns()} FROM work_item_execution execution
            {execution_payload_join("execution")} WHERE execution.work_item_id=?""",
        (int(work_item_id),),
    ).fetchone()
    return None if row is None else dict(row)


# Complete rows with their documents. Append a WHERE clause that names the
# ``item`` or ``execution`` alias.
WORK_ITEM_ROWS = (
    f"SELECT item.*,{work_item_payload_columns()} FROM work_items item "
    f"{work_item_payload_join('item')}"
)
EXECUTION_ROWS = (
    f"SELECT execution.*,{execution_payload_columns()} FROM work_item_execution execution "
    f"{execution_payload_join('execution')}"
)

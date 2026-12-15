"""Exchange scientific freshness results without importing a module catalog."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Mapping

from nro.orchestration import dependency_state
from nro.orchestration.sql_values import JSON_VALUES, json_values
from nro.orchestration.work_item_payloads import write_work_item_payload

PROTOCOL_VERSION = 6


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class AssessmentConflict(RuntimeError):
    """The graph changed while scientific validation was reading its artifacts."""


@dataclass(frozen=True)
class AssessmentSnapshot:
    """One consistent registry view for a scientific validator.

    Rows include the selected work items and all their ancestors. Mutable worker
    heartbeats and resource limits are excluded from the comparison token.
    This record grants no authority to update the represented work items.
    """

    bids_root: Path
    control: Path
    work_items: tuple[dict, ...]
    dependencies: tuple[dict, ...]
    configurations: tuple[dict, ...]
    completions: tuple[dict, ...]
    attempts: tuple[dict, ...]
    mutations: tuple[dict, ...]

    @property
    def paths(self) -> SimpleNamespace:
        """Supply filesystem context without a database handle to scientific checks."""
        return SimpleNamespace(bids_root=self.bids_root, control=self.control)

    def as_dict(self) -> dict:
        """Serialize a detached JSON-compatible snapshot for a validator process."""
        return json.loads(
            json.dumps(
                {
                    "protocol": PROTOCOL_VERSION,
                    "bids_root": str(self.bids_root),
                    "control": str(self.control),
                    "work_items": self.work_items,
                    "dependencies": self.dependencies,
                    "configurations": self.configurations,
                    "completions": self.completions,
                    "attempts": self.attempts,
                    "mutations": self.mutations,
                },
                allow_nan=False,
            )
        )

    @classmethod
    def from_dict(cls, value: Mapping) -> AssessmentSnapshot:
        """Decode a supported snapshot; reject a malformed transport envelope."""
        if (
            not isinstance(value, Mapping)
            or set(value)
            != {
                "protocol",
                "bids_root",
                "control",
                "work_items",
                "dependencies",
                "configurations",
                "completions",
                "attempts",
                "mutations",
            }
            or type(value["protocol"]) is not int
            or value["protocol"] != PROTOCOL_VERSION
        ):
            raise ValueError("Unsupported assessment snapshot")
        for key in ("bids_root", "control"):
            if not isinstance(value[key], str) or not Path(value[key]).is_absolute():
                raise ValueError("Assessment paths must be absolute")
        for key in (
            "work_items",
            "dependencies",
            "configurations",
            "completions",
            "attempts",
            "mutations",
        ):
            if not isinstance(value[key], list) or not all(
                isinstance(row, dict) for row in value[key]
            ):
                raise ValueError(f"Invalid assessment {key}")
        detached = json.loads(json.dumps(value, allow_nan=False))
        return cls(
            Path(detached["bids_root"]),
            Path(detached["control"]),
            *(
                tuple(detached[key])
                for key in (
                    "work_items",
                    "dependencies",
                    "configurations",
                    "completions",
                    "attempts",
                    "mutations",
                )
            ),
        )

    @property
    def fingerprint(self) -> str:
        """Identify the captured state for compare-and-swap publication, not freshness."""
        return _fingerprint(self.as_dict())


@dataclass(frozen=True)
class AssessmentReport:
    """Scientific decisions tied to one captured registry view.

    The scheduler validates this transport and checks the snapshot before writing.
    It does not infer scientific equivalence or interpret module configuration.
    """

    snapshot_fingerprint: str
    updates: tuple[dict, ...]

    def as_dict(self) -> dict:
        """Serialize decisions without transferring a database connection."""
        return json.loads(
            json.dumps(
                {
                    "protocol": PROTOCOL_VERSION,
                    "snapshot_fingerprint": self.snapshot_fingerprint,
                    "updates": self.updates,
                },
                allow_nan=False,
            )
        )

    @classmethod
    def from_dict(cls, value: Mapping) -> AssessmentReport:
        """Decode only supported, bounded update fields and valid artifact states."""
        if (
            not isinstance(value, Mapping)
            or set(value) != {"protocol", "snapshot_fingerprint", "updates"}
            or type(value["protocol"]) is not int
            or value["protocol"] != PROTOCOL_VERSION
            or not isinstance(value["snapshot_fingerprint"], str)
            or not isinstance(value["updates"], list)
        ):
            raise ValueError("Unsupported assessment report")
        seen = set()
        for update in value["updates"]:
            if not isinstance(update, dict) or set(update) != {
                "id",
                "state",
                "reason",
                "contract",
                "command",
                "inputs",
            }:
                raise ValueError("Invalid assessment update fields")
            if type(update["id"]) is not int or update["id"] < 1 or update["id"] in seen:
                raise ValueError("Assessment work-item IDs must be distinct positive integers")
            seen.add(update["id"])
            if update["state"] not in ("fresh", "missing", "stale", "corrupt") or not isinstance(
                update["reason"], str
            ):
                raise ValueError("Invalid assessment artifact state")
            if update["contract"] is not None and not isinstance(update["contract"], dict):
                raise ValueError("Invalid assessment contract")
            for key in ("command", "inputs"):
                item = update[key]
                if item is not None and (
                    not isinstance(item, list) or not all(isinstance(v, str) for v in item)
                ):
                    raise ValueError(f"Invalid assessment {key}")
            if update["command"] is not None and update["contract"] is None:
                raise ValueError("Assessment command changes require a changed contract")
        detached = json.loads(json.dumps(value, allow_nan=False))
        return cls(detached["snapshot_fingerprint"], tuple(detached["updates"]))


def _capture_locked(registry, db, *, work_item_ids=None, projects=None) -> AssessmentSnapshot:
    """Read the selected work items, their upstream closure, and related records.

    The closure is computed in SQL, so a narrow selection reads only its own
    rows. Reading every wide work-item row held the registry lock for minutes
    on a large registry while the scheduler assessed a few active items.
    """
    if work_item_ids is None and projects is None:
        selected_ids = None
    else:
        conditions, parameters = [], []
        if work_item_ids is not None:
            conditions.append(f"id IN ({JSON_VALUES})")
            parameters.append(json_values(sorted({int(value) for value in work_item_ids})))
        if projects is not None:
            conditions.append(f"project IN ({JSON_VALUES})")
            parameters.append(json_values(sorted({str(value) for value in projects})))
        selected_ids = [
            int(row[0])
            for row in db.execute(
                f"""WITH RECURSIVE closure(id) AS (
                        SELECT id FROM work_items WHERE {" AND ".join(conditions)}
                        UNION SELECT edge.upstream_work_item_id
                        FROM work_item_dependencies edge
                        JOIN closure child ON child.id=edge.work_item_id
                    ) SELECT id FROM closure ORDER BY id""",
                parameters,
            )
        ]
    item_filter = "" if selected_ids is None else f"WHERE i.id IN ({JSON_VALUES})"
    edge_filter = "" if selected_ids is None else f"WHERE work_item_id IN ({JSON_VALUES})"
    selection = () if selected_ids is None else (json_values(selected_ids),)
    work_items = [
        dict(row)
        for row in db.execute(
            f"""SELECT i.*, payload.artifact_contract_json, payload.command_json,
                      payload.input_paths_json, e.branch AS execution_branch,
                      EXISTS(SELECT 1 FROM branch_work_items b
                             WHERE b.work_item_id=i.id) AS branch_owned
               FROM work_items i
               JOIN work_item_payloads payload ON payload.work_item_id=i.id
               LEFT JOIN work_item_execution e ON e.work_item_id=i.id
               {item_filter}
               ORDER BY i.id""",
            selection,
        )
    ]
    edges = [
        dict(row)
        for row in db.execute(
            f"""SELECT * FROM work_item_dependencies {edge_filter}
                ORDER BY work_item_id, upstream_work_item_id, role""",
            selection,
        )
    ]
    selected = {row["id"] for row in work_items}
    # Resources and heartbeats can change while validation is in progress without
    # changing its conclusions. Generation, graph, recipe, and attempt changes cannot.
    work_items = [
        {
            key: value
            for key, value in row.items()
            if key not in {"memory_gb", "max_memory_gb", "updated_at"}
        }
        for row in work_items
    ]
    lineages = {row["module_lineage_id"] for row in work_items}
    configs = tuple(
        dict(row)
        for row in db.execute(
            "SELECT id, config_fingerprint, resolved_yaml FROM module_lineages ORDER BY id"
        )
        if row["id"] in lineages
    )
    from nro.orchestration.completion_records import completion_records

    completions = tuple(completion_records(db, tuple(sorted(selected))).values())
    attempts = tuple(
        dict(row)
        for row in db.execute(
            "SELECT id, work_item_id, state FROM attempts WHERE state IN "
            "('queued', 'running', 'cancel_requested') ORDER BY id"
        )
        if row["work_item_id"] in selected
    )
    mutations = tuple(
        dict(row)
        for row in db.execute("SELECT * FROM artifact_mutations ORDER BY work_item_id")
        if row["work_item_id"] in selected
    )
    return AssessmentSnapshot(
        registry.paths.bids_root,
        registry.paths.control,
        tuple(work_items),
        tuple(edges),
        configs,
        completions,
        attempts,
        mutations,
    )


def capture_assessment(
    registry, *, work_item_ids: Iterable[int] | None = None, projects: Iterable[str] | None = None
) -> AssessmentSnapshot:
    """Read selected records and their dependency closure in one locked transaction."""
    with registry.connection() as db:
        return _capture_locked(registry, db, work_item_ids=work_item_ids, projects=projects)


def apply_assessment(
    registry, snapshot: AssessmentSnapshot, report: AssessmentReport
) -> dict[int, tuple[str, str]]:
    """Publish a report atomically only while its captured registry state still matches.

    Reject the whole report on conflict, including changes to an upstream outside
    the original selection. Caller authorization and validator selection precede
    this operation; neither a snapshot nor its fingerprint grants write access.
    """
    from nro.orchestration.contract_migrations import retired_input
    from nro.orchestration.registry import utcnow

    report = AssessmentReport.from_dict(report.as_dict())
    selected = {row["id"] for row in snapshot.work_items}
    if (
        report.snapshot_fingerprint != snapshot.fingerprint
        or {update["id"] for update in report.updates} != selected
    ):
        raise ValueError("Assessment report does not match its captured selection")
    now = utcnow()
    by_id = {row["id"]: row for row in snapshot.work_items}
    for update in report.updates:
        if update["contract"] is not None:
            original = json.loads(by_id[update["id"]]["artifact_contract_json"])

            def fixed(contract):
                result = {
                    key: value
                    for key, value in contract.items()
                    if key not in {"configuration", "contract_schema", "processing"}
                }
                # A contract migration may retire inputs that now enter the
                # contract by another identity, so their removal is allowed.
                if isinstance(result.get("inputs"), list):
                    result["inputs"] = [
                        path
                        for path in result["inputs"]
                        if not retired_input(str(contract.get("module")), path)
                    ]
                return result

            if fixed(original) != fixed(update["contract"]):
                raise ValueError(
                    "Assessment cannot change work-item identity, dependencies, or output paths"
                )
        if update["inputs"] is not None and any(
            not Path(path).is_absolute() or ".." in Path(path).parts for path in update["inputs"]
        ):
            raise ValueError("Assessment input paths must be normalized and absolute")
    with registry.connection(write=True) as db:
        current = _capture_locked(registry, db, work_item_ids=selected)
        if current.fingerprint != snapshot.fingerprint:
            raise AssessmentConflict(
                "Registry state changed during assessment; retry with a new snapshot"
            )
        for update in report.updates:
            work_item_id = update["id"]
            if update["contract"] is not None:
                contract = json.dumps(update["contract"], sort_keys=True, separators=(",", ":"))
                # Scientific code has already normalized the contract. This hash
                # checks its serialized identity without importing that code.
                contract_fingerprint = _fingerprint(update["contract"])
                db.execute(
                    """UPDATE work_items SET artifact_state=?, artifact_reason=?,
                              artifact_fingerprint=?, updated_at=? WHERE id=?""",
                    (update["state"], update["reason"], contract_fingerprint, now, work_item_id),
                )
                write_work_item_payload(
                    db,
                    work_item_id,
                    {
                        "artifact_contract_json": contract,
                        **(
                            {"command_json": json.dumps(update["command"])}
                            if update["command"] is not None
                            else {}
                        ),
                        **(
                            {"input_paths_json": json.dumps(update["inputs"])}
                            if update["inputs"] is not None
                            else {}
                        ),
                    },
                )
                db.execute(
                    """UPDATE attempts SET state='cancel_requested', error_type='WorkItemGraphChanged',
                              error_message='Work-item contract changed while work was active'
                              WHERE work_item_id=? AND state IN ('queued', 'running')""",
                    (work_item_id,),
                )
            else:
                db.execute(
                    """UPDATE work_items SET artifact_state=?, artifact_reason=?, updated_at=?
                       WHERE id=?""",
                    (update["state"], update["reason"], now, work_item_id),
                )
                if update["inputs"] is not None:
                    write_work_item_payload(
                        db, work_item_id, {"input_paths_json": json.dumps(update["inputs"])}
                    )
            if update["state"] == "fresh":
                db.executemany(
                    """UPDATE work_item_dependencies SET required_generation=?
                                  WHERE work_item_id=? AND upstream_work_item_id=?""",
                    [
                        (
                            by_id[edge["upstream_work_item_id"]]["current_generation"],
                            work_item_id,
                            edge["upstream_work_item_id"],
                        )
                        for edge in snapshot.dependencies
                        if edge["work_item_id"] == work_item_id
                    ],
                )
        dependency_state.synchronize(db, now=now)
        return {
            row["id"]: (row["artifact_state"], row["artifact_reason"])
            for row in db.execute("SELECT id, artifact_state, artifact_reason FROM work_items")
            if row["id"] in selected
        }

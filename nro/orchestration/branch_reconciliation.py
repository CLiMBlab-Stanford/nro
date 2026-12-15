"""Rebind active requests using their stored scientific graphs and current artifacts."""

import json
from pathlib import Path

from nro.orchestration.artifact_resolution import (
    ArtifactCandidate,
    fingerprint_canonicalization,
    requested_closures,
    scientific_contract_fingerprint,
    scientific_contracts,
    without_legacy_contracts,
)
from nro.orchestration.branch_planning import resolve_branch_plan
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.compiled_request import decode_spec
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.execution_cache import cache_publication
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.request_plans import decode_plan, plan_reconciliation_summary
from nro.orchestration.sql_values import JSON_VALUES, chunks, json_values


def _reconstructed_candidates(
    db,
    project: str,
    *,
    fresh_only: bool = True,
    contract_fingerprints: set[str] | None = None,
) -> tuple[ArtifactCandidate, ...]:
    """Read every project row, rebuilding contracts that older admissions did not store."""
    state_filter = " AND i.artifact_state='fresh' AND i.current_generation>=0" if fresh_only else ""
    rows = [
        dict(row)
        for row in db.execute(
            """SELECT i.*, payload.artifact_contract_json,payload.command_json,
        payload.input_paths_json, c.directory_label,c.config_fingerprint,
        e.branch,e.logical_key,ep.scientific_contract_json FROM work_items i
        JOIN work_item_payloads payload ON payload.work_item_id=i.id
        JOIN module_lineages c ON c.id=i.module_lineage_id
        LEFT JOIN work_item_execution e ON e.work_item_id=i.id
        LEFT JOIN work_item_execution_payloads ep ON ep.work_item_id=i.id
        WHERE i.project=?"""
            + state_filter,
            (project,),
        )
    ]
    if fresh_only and any(not row["scientific_contract_json"] for row in rows):
        # Old rows without a detached scientific contract need their complete
        # project graph for reconstruction. Current admissions store the contract.
        rows = [
            dict(row)
            for row in db.execute(
                """SELECT i.*, payload.artifact_contract_json,payload.command_json,
            payload.input_paths_json, c.directory_label,c.config_fingerprint,
            e.branch,e.logical_key,ep.scientific_contract_json FROM work_items i
            JOIN work_item_payloads payload ON payload.work_item_id=i.id
            JOIN module_lineages c ON c.id=i.module_lineage_id
            LEFT JOIN work_item_execution e ON e.work_item_id=i.id
            LEFT JOIN work_item_execution_payloads ep ON ep.work_item_id=i.id
            WHERE i.project=?""",
                (project,),
            )
        ]
    by_id = {row["id"]: row for row in rows}
    parents = {}
    for edge in db.execute(
        """SELECT d.work_item_id,u.work_item_key AS upstream_key
           FROM work_item_dependencies d
           JOIN work_items i ON i.id=d.work_item_id
           JOIN work_items u ON u.id=d.upstream_work_item_id
           WHERE i.project=?""",
        (project,),
    ):
        if edge["work_item_id"] in by_id:
            parents.setdefault(edge["work_item_id"], []).append(edge["upstream_key"])
    contracts = {}
    if any(not row["scientific_contract_json"] for row in rows):
        specs = []
        for row in rows:
            contract = json.loads(row["artifact_contract_json"])
            specs.append(
                WorkItemSpec.create(
                    key=row["work_item_key"],
                    module=row["module"],
                    project=row["project"],
                    participant=row["participant"],
                    entities=json.loads(row["entities_json"]),
                    scope=row["scope"],
                    module_lineage_id=row["module_lineage_id"],
                    config_fingerprint=row["config_fingerprint"],
                    directory_label=row["directory_label"],
                    runtime_config=Path(row["runtime_config_path"]),
                    command=json.loads(row["command_json"]),
                    dependencies=parents.get(row["id"], ()),
                    input_paths=tuple(map(Path, json.loads(row["input_paths_json"]))),
                    output_root=Path(row["output_root"]),
                    output_prefix=row["output_prefix"],
                    expected_outputs=tuple(map(Path, json.loads(row["expected_outputs_json"]))),
                    output_format=contract["output"]["format"],
                    processing=contract.get("processing", {}),
                    resource_class=row["resource_class"],
                )
            )
        contracts = scientific_contracts(specs)
    decoded = {
        row["id"]: (
            json.loads(row["scientific_contract_json"])
            if row["scientific_contract_json"]
            else contracts[row["work_item_key"]]
        )
        for row in rows
    }
    closures = _project_closures(
        db,
        project,
        {
            work_item_id: scientific_contract_fingerprint(value)
            for work_item_id, value in decoded.items()
        },
    )
    candidates = []
    for row in rows:
        if fresh_only and not (row["artifact_state"] == "fresh" and row["current_generation"] >= 0):
            continue
        contract = decoded[row["id"]]
        contract_fingerprint = closures[row["id"]]
        if contract_fingerprints is not None and contract_fingerprint not in contract_fingerprints:
            continue
        candidates.append(
            ArtifactCandidate(
                row["branch"] or "main",
                row["logical_key"] or row["work_item_key"],
                contract,
                row["current_generation"],
                Path(row["output_root"]),
                {"work_item_id": row["id"]},
                contract_fingerprint,
            )
        )
    return tuple(candidates)


# Columns needed to describe a candidate. Selecting them, rather than every
# work-item column, avoids decoding the large command and contract documents.
_CANDIDATE_COLUMNS = """i.id,i.work_item_key,i.artifact_state,i.current_generation,i.output_root,
    e.branch,e.logical_key,ep.scientific_contract_json"""
_CANDIDATE_JOINS = """JOIN work_item_execution e ON e.work_item_id=i.id
    JOIN work_item_execution_payloads ep ON ep.work_item_id=i.id"""


def _has_unbound_rows(db, project: str) -> bool:
    """Return whether a project row has no stored scientific contract."""
    return (
        db.execute(
            """SELECT 1 FROM work_items i
               LEFT JOIN work_item_execution e ON e.work_item_id=i.id
               WHERE i.project=? AND e.work_item_id IS NULL LIMIT 1""",
            (project,),
        ).fetchone()
        is not None
    )


def _candidate(row, fingerprint: str) -> ArtifactCandidate:
    return ArtifactCandidate(
        row["branch"] or "main",
        row["logical_key"] or row["work_item_key"],
        json.loads(row["scientific_contract_json"]),
        row["current_generation"],
        Path(row["output_root"]),
        {"work_item_id": row["id"]},
        fingerprint,
    )


def _project_closures(db, project: str, local: dict[int, str]) -> dict[int, str]:
    """Return the closure fingerprint of each project work item with a local fingerprint.

    Each work item's parents are its recorded dependency edges, keyed by the
    parent's logical key as the contracts cite it.
    """
    from nro.orchestration.artifact_resolution import closure_fingerprint, parent_citation

    parents: dict[int, list[tuple[int, str]]] = {}
    for row in db.execute(
        """SELECT d.work_item_id,d.upstream_work_item_id,
                  COALESCE(e.logical_key,u.work_item_key) AS upstream_key
           FROM work_item_dependencies d
           JOIN work_items i ON i.id=d.work_item_id
           JOIN work_items u ON u.id=d.upstream_work_item_id
           LEFT JOIN work_item_execution e ON e.work_item_id=u.id
           WHERE i.project=?""",
        (project,),
    ):
        edge = (int(row[1]), parent_citation(str(row[2])))
        values = parents.setdefault(int(row[0]), [])
        if edge not in values:
            values.append(edge)
    result: dict[int, str] = {}

    def visit(work_item_id: int, active: frozenset[int]) -> str | None:
        if work_item_id in result:
            return result[work_item_id]
        if work_item_id not in local or work_item_id in active:
            return None
        inner = active | {work_item_id}
        result[work_item_id] = closure_fingerprint(
            local[work_item_id],
            {key: visit(upstream, inner) for upstream, key in parents.get(work_item_id, ())},
        )
        return result[work_item_id]

    for work_item_id in sorted(local):
        visit(work_item_id, frozenset())
    return result


def branch_closures(db, registry_id: str) -> dict[int, str]:
    """Return the closure fingerprint of each work item a branch registry records.

    The closures come from the branch's recorded contracts and their
    citations, keyed by work-item ID.
    """
    rows = db.execute(
        "SELECT logical_key,work_item_id,scientific_contract_json FROM branch_work_items "
        "WHERE registry_id=?",
        (registry_id,),
    ).fetchall()
    closures = requested_closures({str(row[0]): json.loads(row[2]) for row in rows})
    return {int(row[1]): closures[str(row[0])] for row in rows}


def candidates_locked(
    db,
    project: str,
    *,
    fresh_only: bool = True,
    contract_fingerprints: set[str] | None = None,
    computed: dict[int, tuple[str, str]] | None = None,
) -> tuple[ArtifactCandidate, ...]:
    """Read compiled producer contracts; no source or scientific module is loaded.

    Each candidate carries the closure fingerprint of its recorded ancestry.
    Its own contract fingerprint comes from ``scientific_fingerprints`` when
    that entry was computed by the running code, and is computed here
    otherwise. When ``computed`` is given, it receives each newly computed
    contract fingerprint with the contract text it hashed, keyed by work-item
    ID, for ``remember_fingerprints``. With ``contract_fingerprints``, only
    candidates whose closure fingerprint is listed are decoded. Candidates are
    ordered by work-item ID.
    """
    if _has_unbound_rows(db, project):
        return _reconstructed_candidates(
            db, project, fresh_only=fresh_only, contract_fingerprints=contract_fingerprints
        )
    tag = fingerprint_canonicalization()
    local: dict[int, str] = {
        int(work_item_id): str(value)
        for work_item_id, value in db.execute(
            """SELECT f.work_item_id,f.fingerprint FROM scientific_fingerprints f
               JOIN work_items i ON i.id=f.work_item_id
               WHERE f.canonicalization=? AND i.project=?""",
            (tag, project),
        )
    }
    misses = db.execute(
        """SELECT ep.work_item_id,ep.scientific_contract_json FROM work_items i
           JOIN work_item_execution_payloads ep ON ep.work_item_id=i.id
           LEFT JOIN scientific_fingerprints f ON f.work_item_id=i.id AND f.canonicalization=?
           WHERE i.project=? AND f.work_item_id IS NULL""",
        (tag, project),
    )
    for work_item_id, text in misses:
        local[int(work_item_id)] = scientific_contract_fingerprint(json.loads(text))
        if computed is not None:
            computed[int(work_item_id)] = (local[int(work_item_id)], text)
    closures = _project_closures(db, project, local)
    wanted = None if contract_fingerprints is None else set(contract_fingerprints)
    selected = sorted(
        work_item_id
        for work_item_id, value in closures.items()
        if wanted is None or value in wanted
    )
    state_filter = " AND i.artifact_state='fresh' AND i.current_generation>=0" if fresh_only else ""
    candidates = []
    for chunk in chunks(selected):
        for row in db.execute(
            f"""SELECT {_CANDIDATE_COLUMNS} FROM work_items i
                {_CANDIDATE_JOINS}
                WHERE i.id IN ({JSON_VALUES}){state_filter} ORDER BY i.id""",
            (json_values(chunk),),
        ):
            candidates.append(_candidate(row, closures[int(row["id"])]))
    return tuple(candidates)


def remember_fingerprints(db, computed: dict[int, tuple[str, str]]) -> None:
    """Store fingerprints from ``candidates_locked`` whose contracts are unchanged.

    Call inside a write transaction. An entry is skipped when its work item's
    contract changed after it was hashed, so a concurrent admission between the
    read and this write cannot leave a stale fingerprint.
    """
    if not computed:
        return
    tag = fingerprint_canonicalization()
    db.executemany(
        """INSERT INTO scientific_fingerprints(work_item_id,canonicalization,fingerprint)
           SELECT ?,?,? WHERE EXISTS (
               SELECT 1 FROM work_item_execution_payloads
               WHERE work_item_id=? AND scientific_contract_json=?)
           ON CONFLICT(work_item_id) DO UPDATE SET
               canonicalization=excluded.canonicalization, fingerprint=excluded.fingerprint""",
        (
            (work_item_id, tag, value, work_item_id, text)
            for work_item_id, (value, text) in computed.items()
        ),
    )


def warm_fingerprints(registry, *, batch_size: int = 2000, progress=None) -> int:
    """Fill ``scientific_fingerprints`` for every stored contract the running code lacks.

    Each batch reads and stores its fingerprints in one write transaction.
    Batches advance by work-item ID, so an entry that cannot be stored does not
    repeat. ``progress`` receives the running count after each batch. Returns
    the number of fingerprints computed.
    """
    tag = fingerprint_canonicalization()
    computed_total = 0
    after = 0
    while True:
        with registry.connection(write=True) as db:
            rows = db.execute(
                """SELECT e.work_item_id,e.scientific_contract_json
                   FROM work_item_execution_payloads e
                   LEFT JOIN scientific_fingerprints f
                     ON f.work_item_id=e.work_item_id AND f.canonicalization=?
                   WHERE e.work_item_id>? AND f.work_item_id IS NULL
                   ORDER BY e.work_item_id LIMIT ?""",
                (tag, after, batch_size),
            ).fetchall()
            if not rows:
                return computed_total
            remember_fingerprints(
                db,
                {
                    int(work_item_id): (
                        scientific_contract_fingerprint(json.loads(text)),
                        text,
                    )
                    for work_item_id, text in rows
                },
            )
        after = int(rows[-1][0])
        computed_total += len(rows)
        if progress is not None:
            progress(computed_total)


def resolve_payload(topology, payload, candidates):
    """Resolve stored specifications without recompiling their scientific meaning."""
    if payload.get("protocol") != 1:
        raise ValueError("Unsupported compiled request protocol")
    context = ExecutionContext.from_dict(payload["context"])
    if (
        context.paths.branch != payload["branch"]
        or context.project != payload["project"]
        or topology.records[payload["branch"]].registry_id != payload["registry_id"]
    ):
        raise ValueError("Compiled request ownership changed")
    return resolve_branch_plan(
        topology,
        context.paths,
        tuple(decode_spec(value) for value in payload["specifications"]),
        payload["terminals"],
        candidates,
        validate=lambda _: True,
        inherit=payload["inherit"],
        contracts=payload.get("contracts"),
    )


def narrow_payload(payload: dict, targets) -> dict:
    """Restrict a compiled request to ``targets`` and their dependencies.

    The stored contracts are restricted with the specifications, because
    resolution requires them to cover exactly the requested graph.
    """
    by_key = {value["key"]: value for value in payload["specifications"]}
    required, pending = set(), list(targets)
    while pending:
        key = pending.pop()
        if key not in required:
            required.add(key)
            pending.extend(by_key[key]["dependencies"])
    narrowed = dict(
        payload,
        terminals=sorted(targets),
        specifications=[by_key[key] for key in sorted(required)],
    )
    contracts = payload.get("contracts")
    if isinstance(contracts, dict):
        narrowed["contracts"] = {
            key: contracts[key] for key in sorted(required) if key in contracts
        }
    return narrowed


@cache_publication
def reconcile_branch_requests(registry) -> int:
    """Replace unavailable inherited inputs locally, preserving request and code pins.

    Only active demand is reconsidered. A newer scientific request supersedes an
    older graph for the same branch identity. Captured attempt dependencies remain
    until shutdown even when the current request is rebound.
    """
    from nro.orchestration import dependency_state
    from nro.orchestration.branch_admission import _admit_resolved
    from nro.orchestration.registry import utcnow
    from nro.orchestration.source_snapshots import SourceSnapshot

    branches = BranchStore(registry.paths.control)
    if not branches.path.exists():
        return 0
    changed = 0
    with branches._lock():
        topology = branches.read().topology
        with registry.connection(write=True) as db:
            requests = [
                dict(row)
                for row in db.execute("""SELECT p.* FROM request_plans p
                JOIN requests r ON r.id=p.request_id WHERE r.state='active' ORDER BY r.created_at DESC""")
            ]
            for request in requests:
                summary = plan_reconciliation_summary(request["payload_json"])
                # Requests without inherited inputs are compacted immediately
                # after admission. Their registered graph is already complete
                # and cannot require branch-local replay.
                if not summary["has_specifications"]:
                    continue
                owner = topology.records.get(summary["branch"])
                if owner is None or owner.retired or owner.registry_id != summary["registry_id"]:
                    ids = [
                        row[0]
                        for row in db.execute(
                            "SELECT work_item_id FROM request_work_items WHERE request_id=?",
                            (request["request_id"],),
                        )
                    ]
                    db.execute(
                        "UPDATE requests SET state='cancelled' WHERE id=?", (request["request_id"],)
                    )
                    dependency_state.invalidate(
                        db, ids, now=utcnow(), reason="Owning branch retired", include_roots=True
                    )
                    continue
                needs_replay = False
                for selected in summary["inherited"]:
                    row = db.execute(
                        "SELECT artifact_state,artifact_fingerprint FROM work_items WHERE id=?",
                        (selected["id"],),
                    ).fetchone()
                    if (
                        row is None
                        or row["artifact_state"] != "fresh"
                        or row["artifact_fingerprint"] != selected["contract"]
                        or selected["branch"] not in topology.ancestors(summary["branch"])
                    ):
                        needs_replay = True
                        break
                if not needs_replay:
                    continue
                payload = decode_plan(request["payload_json"])
                active_targets = {
                    row[0]
                    for row in db.execute(
                        """SELECT e.logical_key
                    FROM request_work_items ri JOIN work_item_execution e ON e.work_item_id=ri.work_item_id
                    WHERE ri.request_id=? AND ri.role='target' AND ri.demand_state='active' """,
                        (request["request_id"],),
                    )
                }
                if not active_targets:
                    continue
                payload = narrow_payload(payload, active_targets)
                specifications = tuple(decode_spec(value) for value in payload["specifications"])
                contracts = scientific_contracts(specifications)
                # Plans admitted before schema 30 cite parents by contract
                # fingerprint; replay them with identity citations.
                payload = without_legacy_contracts(payload)
                superseded = any(
                    scientific_contract_fingerprint(json.loads(row["scientific_contract_json"]))
                    != scientific_contract_fingerprint(contracts[row["logical_key"]])
                    for row in db.execute(
                        "SELECT logical_key,scientific_contract_json FROM branch_work_items WHERE registry_id=?",
                        (payload["registry_id"],),
                    )
                    if row["logical_key"] in contracts
                )
                if superseded:
                    db.execute(
                        "UPDATE requests SET state='superseded' WHERE id=?",
                        (request["request_id"],),
                    )
                    continue
                SourceSnapshot(
                    Path(payload["source"]["root"]), payload["source"]["digest"]
                ).verify()
                # Selection admits only candidates whose fingerprint equals a
                # requested contract's, so the others need not be decoded.
                wanted = {
                    *requested_closures(contracts).values(),
                    *requested_closures(payload.get("contracts") or {}).values(),
                }
                computed: dict[int, tuple[str, str]] = {}
                candidates = candidates_locked(
                    db, payload["project"], contract_fingerprints=wanted, computed=computed
                )
                remember_fingerprints(db, computed)
                plan = resolve_payload(topology, payload, candidates)
                _admit_resolved(registry, db, plan, payload, request_id=request["request_id"])
                changed += 1
    return changed

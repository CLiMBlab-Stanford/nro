"""Convert recorded parent citations from contract fingerprints to work-item identities.

Before scheduler schema 30, a recorded scientific contract cited each parent
by a fingerprint of the parent's contract. That fingerprint depended on the
code that computed it, so a release that canonicalized a parent differently
made every consumer look scientifically changed. Schema 30 cites each parent
by its logical work-item key.

A fingerprint citation is converted only when it identifies its parent:

* it equals the fingerprint of a recorded form of that parent's contract; or
* the parent is fresh and the consumer read the parent's current artifact,
  shown by a dependency edge that requires the parent's current generation or
  by an admission record of the parent's current artifact fingerprint.

When the other citations of a contract are identified, a single remaining
citation is assigned to the single remaining parent, and input citations are
assigned by the parent's output prefix. A contract with any other citation is
left unchanged, so its consumer becomes stale at its next admission, as it
would have before. No work item changes state.

Every replaced contract is kept in ``retired_parent_citations`` so the public
ownership receipts that still carry the old citations can be converted after
the registry, without guessing.

This module is part of the immutable migration chain. It reads only registry
rows and must not import the scientific catalog or any code whose behavior can
change between releases.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field

_HEX = frozenset("0123456789abcdef")


def _fingerprint(value: object) -> str:
    """Hash JSON as ``nro.definitions.store.fingerprint`` did at schema 30."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def legacy_citation(value: object) -> bool:
    """Return whether a citation is a schema-29 contract fingerprint."""
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def logical_citation(key: str) -> str:
    """Return the logical work-item key that schema 30 uses as a citation."""
    parts = key.split(":")
    return ":".join(parts[-2:]) if len(parts) > 2 else key


@dataclass
class Parent:
    """The recorded state of a parent that decides whether a citation identifies it."""

    key: str
    recorded: set[str]
    fresh: bool
    generation: int
    artifact_fingerprint: str
    prefix: str | None = None


@dataclass
class Consumer:
    """One recorded contract and the evidence of which parents its work item read."""

    contract: dict
    parents: tuple[int, ...]
    required: dict[int, int | None] = field(default_factory=dict)
    sources: dict[int, str] = field(default_factory=dict)


def convert(consumer: Consumer, parents: dict[int, Parent]) -> tuple[dict | None, str | None]:
    """Return the converted contract, or None with the reason it was left alone.

    A contract that cites no parent by fingerprint is returned unchanged.
    """
    contract = consumer.contract
    cited = list(contract.get("dependencies", ()))
    artifacts = [entry["artifact"] for entry in contract.get("inputs", ()) if "artifact" in entry]
    if not any(legacy_citation(value) for value in (*cited, *artifacts)):
        return contract, None
    if any(parent not in parents for parent in consumer.parents):
        return None, "a parent has no registry row"
    if len(cited) != len(consumer.parents):
        return None, "its citations do not match its parents"
    owner: dict[str, int] = {}
    for value in cited:
        matches = [parent for parent in consumer.parents if value in parents[parent].recorded]
        if len(matches) == 1:
            owner[value] = matches[0]
    unmatched = [parent for parent in consumer.parents if parent not in owner.values()]
    for parent in unmatched:
        state = parents[parent]
        read_current = (
            consumer.required.get(parent) == state.generation
            or consumer.sources.get(parent) == state.artifact_fingerprint
        )
        if not state.fresh or not read_current:
            return None, "a parent changed after this work item read it"
    remaining = [value for value in cited if value not in owner]
    if len(remaining) == 1 and len(unmatched) == 1:
        owner[remaining[0]] = unmatched[0]
    inputs = []
    for entry in contract.get("inputs", ()):
        if "artifact" not in entry:
            inputs.append(entry)
            continue
        parent = owner.get(entry["artifact"])
        if parent is None:
            # Compilation tests a parent's output prefix against the file name.
            member = str(entry.get("member", "")).rsplit("/", 1)[-1]
            candidates = [
                candidate
                for candidate in unmatched
                if not parents[candidate].prefix
                or member == parents[candidate].prefix
                or member.startswith(str(parents[candidate].prefix) + "_")
            ]
            parent = candidates[0] if len(candidates) == 1 else None
        if parent is None:
            return None, "an input cites no identifiable parent"
        inputs.append({**entry, "artifact": parents[parent].key})
    return {
        **contract,
        "dependencies": sorted(parents[parent].key for parent in consumer.parents),
        "inputs": sorted(inputs, key=_fingerprint),
    }, None


@dataclass
class Conversion:
    """The planned contract replacements and the contracts left alone, with reasons."""

    execution: dict[int, dict] = field(default_factory=dict)
    branch: dict[int, dict] = field(default_factory=dict)
    retired: dict[int, set[str]] = field(default_factory=lambda: defaultdict(set))
    unresolved: dict[tuple[str, int], str] = field(default_factory=dict)


def plan(database: sqlite3.Connection) -> Conversion:
    """Return every recorded contract whose parent citations convert.

    ``execution`` is keyed by work-item ID and ``branch`` by
    ``branch_work_items`` rowid. ``unresolved`` is keyed by table name and the
    same row identifier.
    """
    execution = {
        int(row[0]): (str(row[1]), str(row[2]) if row[2] is not None else "[]")
        for row in database.execute(
            """SELECT work_item_id,scientific_contract_json,binding_sources_json
               FROM work_item_execution_payloads"""
        )
    }
    branch = [
        (int(row[0]), int(row[1]), str(row[2]))
        for row in database.execute(
            "SELECT rowid,work_item_id,scientific_contract_json FROM branch_work_items"
        )
    ]
    recorded: dict[int, set[str]] = defaultdict(set)
    prefixes: dict[int, str | None] = {}
    for work_item_id, (text, _sources) in execution.items():
        value = json.loads(text)
        recorded[work_item_id].add(_fingerprint(value))
        prefixes[work_item_id] = (value.get("output") or {}).get("prefix")
    for _rowid, work_item_id, text in branch:
        value = json.loads(text)
        recorded[work_item_id].add(_fingerprint(value))
        prefixes.setdefault(work_item_id, (value.get("output") or {}).get("prefix"))
    parents: dict[int, Parent] = {}
    for row in database.execute(
        """SELECT w.id,w.work_item_key,w.artifact_state,w.current_generation,
                  w.artifact_fingerprint,w.output_prefix,e.logical_key
           FROM work_items w LEFT JOIN work_item_execution e ON e.work_item_id=w.id"""
    ):
        work_item_id = int(row[0])
        parents[work_item_id] = Parent(
            key=logical_citation(str(row[6] or row[1])),
            recorded=recorded.get(work_item_id, set()),
            fresh=row[2] == "fresh" and int(row[3]) >= 0,
            generation=int(row[3]),
            artifact_fingerprint=str(row[4]),
            prefix=prefixes.get(work_item_id, row[5]),
        )
    edges: dict[int, dict[int, int | None]] = defaultdict(dict)
    for row in database.execute(
        "SELECT work_item_id,upstream_work_item_id,required_generation FROM work_item_dependencies"
    ):
        edges[int(row[0])][int(row[1])] = None if row[2] is None else int(row[2])

    def consumer(work_item_id: int, text: str) -> Consumer:
        sources = {}
        if work_item_id in execution:
            for source in json.loads(execution[work_item_id][1]):
                sources[int(source["id"])] = str(source.get("contract"))
        return Consumer(
            contract=json.loads(text),
            parents=tuple(sorted(edges.get(work_item_id, {}))),
            required=edges.get(work_item_id, {}),
            sources=sources,
        )

    result = Conversion()
    for work_item_id, (text, _sources) in sorted(execution.items()):
        converted, reason = convert(consumer(work_item_id, text), parents)
        if reason is not None:
            result.unresolved[("work_item_execution_payloads", work_item_id)] = reason
        elif converted != json.loads(text):
            result.execution[work_item_id] = converted
            result.retired[work_item_id].add(text)
    for rowid, work_item_id, text in branch:
        converted, reason = convert(consumer(work_item_id, text), parents)
        if reason is not None:
            result.unresolved[("branch_work_items", rowid)] = reason
        elif converted != json.loads(text):
            result.branch[rowid] = converted
            result.retired[work_item_id].add(text)
    return result


@dataclass(frozen=True)
class CiteParentsByIdentity:
    """Replace fingerprint parent citations with identity citations where they identify the parent."""

    def apply(self, database: sqlite3.Connection) -> None:
        """Rewrite the recorded contracts and retain each replaced form."""
        conversion = plan(database)
        database.executemany(
            """UPDATE work_item_execution_payloads SET scientific_contract_json=?
               WHERE work_item_id=?""",
            ((json.dumps(value), key) for key, value in sorted(conversion.execution.items())),
        )
        database.executemany(
            "UPDATE branch_work_items SET scientific_contract_json=? WHERE rowid=?",
            ((json.dumps(value), key) for key, value in sorted(conversion.branch.items())),
        )
        database.executemany(
            """INSERT OR IGNORE INTO retired_parent_citations(work_item_id,contract_json)
               VALUES (?,?)""",
            (
                (work_item_id, text)
                for work_item_id, texts in sorted(conversion.retired.items())
                for text in sorted(texts)
            ),
        )

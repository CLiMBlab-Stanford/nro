"""Compare scientific graphs independently of branch-owned storage locations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Callable, Mapping, Sequence

from nro.definitions.store import fingerprint
from nro.orchestration.branches import BranchTopology
from nro.orchestration.contracts import WorkItemSpec


def scientific_contract_fingerprint(contract: Mapping) -> str:
    """Hash a scientific contract after applying declared compatibility migrations."""
    from nro.orchestration.catalog import MODULE_CATALOG, canonical_contract

    value = dict(contract)
    if value.get("module") in MODULE_CATALOG:
        value = canonical_contract(value)
    return fingerprint(value)


def parent_citation(key: str) -> str:
    """Return the identity by which a scientific contract cites a parent work item.

    A citation is the parent's logical work-item key. A development registry
    stores its own rows as ``<registry ID>:<logical key>``; the registry prefix
    is storage identity and is removed. A logical key is ``<module>:<digest>``.
    """
    parts = key.split(":")
    return ":".join(parts[-2:]) if len(parts) > 2 else key


def is_identity_citation(value: object) -> bool:
    """Return whether a recorded citation names a parent rather than hashing it.

    Before scheduler schema 30, a citation was a bare 64-character hexadecimal
    contract fingerprint. Any other string is a work-item key.
    """
    return isinstance(value, str) and not (
        len(value) == 64 and all(character in "0123456789abcdef" for character in value)
    )


def has_legacy_citations(contracts: Mapping[str, Mapping]) -> bool:
    """Return whether any contract still cites a parent by contract fingerprint."""
    return any(
        not is_identity_citation(value)
        for contract in contracts.values()
        for value in (
            *contract.get("dependencies", ()),
            *(entry["artifact"] for entry in contract.get("inputs", ()) if "artifact" in entry),
        )
    )


def without_legacy_contracts(payload: dict) -> dict:
    """Drop precompiled contracts that cite parents by contract fingerprint.

    A request compiled before scheduler schema 30 carries such contracts. The
    caller then compiles the stored specifications with the running code.
    """
    contracts = payload.get("contracts")
    if isinstance(contracts, dict) and has_legacy_citations(contracts):
        return dict(payload, contracts=None)
    return payload


def closure_fingerprint(local: str, parents: Mapping[str, str | None]) -> str:
    """Combine a contract's own fingerprint with the closure fingerprints of its parents."""
    return fingerprint({"contract": local, "parents": dict(sorted(parents.items()))})


def scientific_closure_fingerprints(
    contracts: Mapping[str, Mapping],
    *,
    local: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Fingerprint each contract together with the science of all its ancestors.

    ``contracts`` is keyed by logical work-item key and each contract cites
    its parents by that key. The result changes when any ancestor's canonical
    contract changes, so it decides whether two artifacts on different
    branches are scientifically equivalent. It is computed by the running
    code and never stored. ``local`` may supply precomputed
    ``scientific_contract_fingerprint`` values. A parent outside ``contracts``
    contributes no fingerprint, so its consumer matches nothing that has one.
    """
    local = dict(local or {})
    result: dict[str, str] = {}

    def visit(key: str, active: tuple[str, ...]) -> str:
        if key in result:
            return result[key]
        if key in active:
            raise ValueError("Scientific contracts cite one another cyclically")
        contract = contracts[key]
        own = local.get(key) or scientific_contract_fingerprint(contract)
        parents = {
            str(parent): (visit(str(parent), (*active, key)) if parent in contracts else None)
            for parent in contract.get("dependencies", ())
        }
        result[key] = closure_fingerprint(own, parents)
        return result[key]

    for key in contracts:
        visit(key, ())
    return result


def requested_closures(contracts: Mapping[str, Mapping]) -> dict[str, str]:
    """Return closure fingerprints for requested contracts keyed by work-item key.

    Requested keys may carry a development registry prefix; contracts cite
    logical keys.
    """
    closures = scientific_closure_fingerprints(
        {parent_citation(key): contract for key, contract in contracts.items()}
    )
    return {key: closures[parent_citation(key)] for key in contracts}


@cache
def fingerprint_canonicalization() -> str:
    """Identify the code that canonicalizes scientific contracts.

    Canonicalization applies the contract migrations and current metadata
    schemas defined by the running source, so a stored fingerprint is valid
    only for the source digest that computed it.
    """
    from nro.orchestration.source_snapshots import execution_source_root, source_fingerprint

    return source_fingerprint(execution_source_root())


def _logical_path(path: Path) -> Path:
    """Normalize a controlled output path without touching the filesystem."""
    return path.expanduser().absolute()


def _prefixes_overlap(first: str | None, second: str | None) -> bool:
    """Return whether two filename-prefix claims can select the same file."""
    if first is None or second is None:
        return True
    return first == second or first.startswith(second + "_") or second.startswith(first + "_")


def _member(path: str, root: str) -> str | None:
    """Return ``Path(path).relative_to(root)`` as text, or None outside ``root``.

    Both arguments are ``str`` of absolute ``Path`` values, which pathlib has
    already normalized, so a component-wise prefix test on the text matches
    ``Path.is_relative_to``.
    """
    if path == root:
        return "."
    base = root if root.endswith("/") else root + "/"
    return path[len(base) :] if path.startswith(base) else None


def output_contracts_overlap(
    first_root: Path,
    first_prefix: str | None,
    first_expected: Sequence[Path],
    second_root: Path,
    second_prefix: str | None,
    second_expected: Sequence[Path],
) -> bool:
    """Return whether two public-output contracts can select the same path."""
    first_root = _logical_path(first_root)
    second_root = _logical_path(second_root)
    first_outputs = {_logical_path(path) for path in first_expected}
    second_outputs = {_logical_path(path) for path in second_expected}
    if first_outputs & second_outputs:
        return True
    if first_root != second_root:
        return False
    if first_prefix is not None and second_prefix is not None:
        return _prefixes_overlap(first_prefix, second_prefix)
    if first_prefix is not None:
        return any(
            path.parent == first_root
            and (path.name == first_prefix or path.name.startswith(first_prefix + "_"))
            for path in second_outputs
        )
    if second_prefix is not None:
        return any(
            path.parent == second_root
            and (path.name == second_prefix or path.name.startswith(second_prefix + "_"))
            for path in first_outputs
        )
    return False


def output_claims_overlap(first: WorkItemSpec, second: WorkItemSpec) -> bool:
    """Return whether two work items claim any common public output namespace."""
    return output_contracts_overlap(
        first.output_root,
        first.output_prefix,
        first.expected_outputs,
        second.output_root,
        second.output_prefix,
        second.expected_outputs,
    )


def validate_output_ownership(work_items: Sequence[WorkItemSpec]) -> None:
    """Reject graphs in which distinct vertices can publish the same path."""
    ordered = sorted(work_items, key=lambda item: item.key)
    by_root: dict[Path, list[WorkItemSpec]] = {}
    expected_owners: dict[Path, WorkItemSpec] = {}
    for item in ordered:
        for output in item.expected_outputs:
            normalized = _logical_path(output)
            previous = expected_owners.get(normalized)
            if previous is not None:
                raise ValueError(
                    "Work-item output claims overlap: "
                    f"{previous.key} ({previous.output_root}, prefix={previous.output_prefix!r}) "
                    f"and {item.key} ({item.output_root}, prefix={item.output_prefix!r})"
                )
            expected_owners[normalized] = item
        by_root.setdefault(_logical_path(item.output_root), []).append(item)
    for group in by_root.values():
        for index, first in enumerate(group):
            for second in group[index + 1 :]:
                if output_claims_overlap(first, second):
                    raise ValueError(
                        "Work-item output claims overlap: "
                        f"{first.key} ({first.output_root}, prefix={first.output_prefix!r}) and "
                        f"{second.key} ({second.output_root}, prefix={second.output_prefix!r})"
                    )


def scientific_contracts(work_items: Sequence[WorkItemSpec]) -> dict[str, dict]:
    """Compile location-independent contracts for a complete work-item graph.

    Output members retain their relative paths. Direct source/resource paths
    remain exact. Paths inside a declared upstream artifact become references
    to that producer's logical work-item key and a relative member. No
    arbitrary path prefix, processing field, or dependency is discarded.

    A contract cites its parents by identity, not by a hash of their
    contracts, so a compatible change to how a parent's contract is
    canonicalized never changes its consumers. A scientific change to a
    parent changes the parent's own contract, which makes the parent and
    every consumer stale. Use ``scientific_closure_fingerprints`` to compare
    whole ancestries.
    """
    by_key = {item.key: item for item in work_items}
    if len(by_key) != len(work_items):
        raise ValueError("Work-item graph contains duplicate keys")
    validate_output_ownership(work_items)
    result: dict[str, dict] = {}
    references = {key: parent_citation(key) for key in by_key}
    logical_paths: dict[Path, str] = {}

    def logical(path: Path) -> str:
        value = logical_paths.get(path)
        if value is None:
            value = logical_paths[path] = str(_logical_path(Path(path)))
        return value

    pending = set(by_key)
    while pending:
        ready = sorted(key for key in pending if set(by_key[key].dependencies) <= result.keys())
        if not ready:
            raise ValueError("Work-item graph is cyclic or lacks a required dependency")
        for key in ready:
            spec = by_key[key]
            parents = [by_key[parent] for parent in sorted(set(spec.dependencies))]
            parent_roots = [(parent, logical(parent.output_root)) for parent in parents]
            inputs = []
            for path in spec.input_paths:
                resolved = logical(path)
                name = resolved.rsplit("/", 1)[-1]
                producers = []
                for parent, root in parent_roots:
                    member = _member(resolved, root)
                    if member is None:
                        continue
                    prefix = parent.output_prefix
                    if prefix and not (name == prefix or name.startswith(prefix + "_")):
                        continue
                    producers.append({"artifact": references[parent.key], "member": member})
                if len(producers) > 1:
                    raise ValueError(f"Direct input has ambiguous producer ownership: {path}")
                inputs.append(producers[0] if producers else {"source": resolved})
            root = logical(spec.output_root)
            members = []
            for path in spec.expected_outputs:
                member = _member(logical(path), root)
                if member is None:
                    raise ValueError(f"Expected output escapes its artifact root: {path}")
                members.append(member)
            result[key] = {
                "project": spec.project,
                "participant": spec.participant,
                "module": spec.module,
                "entities": dict(sorted(spec.entities.items())),
                "configuration": spec.config_fingerprint,
                "dependencies": sorted(references[parent.key] for parent in parents),
                "inputs": sorted(inputs, key=fingerprint),
                "output": {
                    "prefix": spec.output_prefix,
                    "expected": sorted(set(members)),
                    "format": spec.contract.output.format,
                },
                "processing": dict(spec.contract.processing),
            }
            pending.remove(key)
    return result


def _standalone_closure(contract: Mapping) -> str | None:
    """Return the closure fingerprint of a contract without parents, else None."""
    if contract.get("dependencies"):
        return None
    return closure_fingerprint(scientific_contract_fingerprint(contract), {})


@dataclass(frozen=True)
class ArtifactCandidate:
    """An owned artifact offered for validation against a requested scientific contract."""

    branch: str
    key: str
    contract: Mapping
    generation: int
    root: Path
    evidence: Mapping
    # The closure fingerprint of the artifact's recorded ancestry; see
    # ``scientific_closure_fingerprints``. None is valid only for a contract
    # without parents.
    contract_fingerprint: str | None = None


def select_artifact(
    topology: BranchTopology,
    branch: str,
    contract: Mapping,
    candidates: Sequence[ArtifactCandidate],
    *,
    validate: Callable[[ArtifactCandidate], bool],
    inherit: bool = True,
    expected: str | None = None,
) -> ArtifactCandidate | None:
    """Choose the nearest scientifically compatible, currently validated artifact.

    A stale local artifact does not hide a fresh ancestor. Siblings and descendants
    are never eligible. Validation must check current output and input evidence;
    a saved success flag alone is not sufficient. None means compute locally.

    Candidates match by closure fingerprint. ``expected`` is the requested
    contract's closure fingerprint; without it, only a contract without
    parents can match.
    """
    if expected is None:
        expected = _standalone_closure(contract)
    if expected is None:
        return None
    for owner in topology.ancestors(branch, inherit=inherit):
        eligible = [
            candidate
            for candidate in candidates
            if candidate.branch == owner
            and (candidate.contract_fingerprint or _standalone_closure(candidate.contract))
            == expected
            and validate(candidate)
        ]
        if len(eligible) > 1:
            raise ValueError(f"Multiple compatible artifacts have the same owner: {owner}")
        if eligible:
            return eligible[0]
    return None

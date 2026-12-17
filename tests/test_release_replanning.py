"""Replanning active work when a scheduler runs a new release."""

import sys

import pytest

from nro.definitions.store import ConfigStore
from nro.orchestration import manifests
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.registry import Registry
from nro.orchestration.release_replanning import METADATA_KEY, replan_for_release


@pytest.fixture
def graph(tmp_path):
    registry = Registry.for_project("demo", bids_root=tmp_path / "BIDS")
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)
    specs = []
    for name, parents in [("root", ()), ("leaf", ("root",)), ("other", ()), ("queued", ())]:
        output = tmp_path / "BIDS/demo/derivatives/nro/anat/main/sub-01" / name / "result.txt"
        output.parent.mkdir(parents=True)
        output.write_text("result")
        specs.append(
            WorkItemSpec.create(
                key=name,
                module="anat",
                project="demo",
                participant="01",
                entities={},
                scope="subject",
                module_lineage_id=registered.lineages["anat"],
                directory_label=registered.directory_for("anat"),
                config_fingerprint=workflow.configuration("anat").fingerprint,
                runtime_config=registry.runtime_config_path(registered, "anat"),
                command=(sys.executable, "-m", "nro.modules.anat"),
                input_paths=(),
                expected_outputs=(output,),
                output_root=output.parent,
                output_prefix=None,
                dependencies=parents,
                resource_class="large",
            )
        )
    registry.create_request(
        registered=registered,
        target_module="anat",
        selectors={},
        work_items=specs,
        terminal_work_item_keys=("leaf", "other", "queued"),
        concurrency=5,
        partition=None,
    )
    rows = {row["work_item_key"]: row for row in registry.work_item_rows()}
    with registry.connection(write=True) as db:
        db.execute("UPDATE work_items SET artifact_state='fresh', current_generation=1")
        db.execute(
            "UPDATE work_items SET artifact_state='stale' "
            "WHERE work_item_key IN ('leaf','other','queued')"
        )
    for worker in ("a", "b"):
        registry.register_worker(worker, resource_class="large")
    claimed = {
        registry.claim_ready_work_item(worker, ("large",)).work_item_key for worker in ("a", "b")
    }
    return registry, rows, claimed


def _attempt_state(registry, work_item_id):
    with registry.connection() as db:
        row = db.execute(
            "SELECT state FROM attempts WHERE work_item_id=? ORDER BY id DESC LIMIT 1",
            (work_item_id,),
        ).fetchone()
    return None if row is None else row[0]


def test_replan_assesses_demand_and_attempts_once_per_release(graph, monkeypatch):
    registry, rows, claimed = graph
    assessed = []
    monkeypatch.setattr(
        manifests,
        "assess_registry",
        lambda _registry, *, work_item_ids, compiled: assessed.append(
            (set(work_item_ids), compiled)
        ),
    )

    first = replan_for_release(registry, source_digest="release-a")

    # Demanded but unclaimed work is included, not only items with attempts.
    assert assessed == [({row["id"] for row in rows.values()}, False)]
    assert first == {"skipped": False, "assessed": 4, "changed": 0, "cancelled": 0, "held": 0}
    assert replan_for_release(registry, source_digest="release-a")["skipped"]
    assert len(assessed) == 1
    assert not replan_for_release(registry, source_digest="release-b")["skipped"]
    assert len(assessed) == 2
    with registry.connection() as db:
        assert (
            db.execute("SELECT value FROM metadata WHERE key=?", (METADATA_KEY,)).fetchone()[0]
            == "release-b"
        )


def test_replan_cancels_changed_work_and_its_readers(graph, monkeypatch):
    registry, rows, claimed = graph
    assert "leaf" in claimed

    def changed_root_contract(registry, *, work_item_ids, compiled):
        # What apply_assessment records when the new release changes a contract.
        with registry.connection(write=True) as db:
            db.execute(
                "UPDATE work_items SET artifact_state='stale', "
                "artifact_reason='Current module processing contract changed' WHERE id=?",
                (rows["root"]["id"],),
            )

    monkeypatch.setattr(manifests, "assess_registry", changed_root_contract)

    result = replan_for_release(registry, source_digest="release-b")

    assert result["cancelled"] >= 1
    assert _attempt_state(registry, rows["leaf"]["id"]) == "cancel_requested"
    unrelated = (claimed - {"leaf"}).pop()
    assert _attempt_state(registry, rows[unrelated]["id"]) == "running"


def test_a_failed_pass_is_retried_at_the_next_startup(graph, monkeypatch):
    registry, _rows, _claimed = graph

    def fail(*_args, **_kwargs):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(manifests, "assess_registry", fail)
    with pytest.raises(RuntimeError):
        replan_for_release(registry, source_digest="release-b")
    monkeypatch.setattr(manifests, "assess_registry", lambda *_args, **_kwargs: None)
    assert not replan_for_release(registry, source_digest="release-b")["skipped"]


def _planned_request(registry, tmp_path, digest="old-release"):
    from nro.orchestration.release_plan_check import record_planning
    from nro.orchestration.request_plans import encode_plan

    original = tmp_path / "implementations" / digest
    original.mkdir(parents=True)
    with registry.connection(write=True) as db:
        request_id = db.execute("SELECT id FROM requests").fetchone()[0]
        db.execute(
            "INSERT INTO request_plans VALUES (?,?)",
            (
                request_id,
                encode_plan(
                    {
                        "branch": "main",
                        "source": {"root": str(original), "digest": digest},
                        "site": str(tmp_path / "site.toml"),
                        "python": "/old/python",
                    }
                ),
            ),
        )
    record_planning(registry, [request_id], argv=["-P", "demo"], checkout=tmp_path)
    return request_id


def _demand(registry, request_id):
    with registry.connection() as db:
        return {
            key: state
            for key, state in db.execute(
                """SELECT w.work_item_key, link.demand_state FROM request_work_items link
                   JOIN work_items w ON w.id=link.work_item_id WHERE link.request_id=?""",
                (request_id,),
            )
        }


def _planner(keys_by_digest):
    calls = []

    def plan(message, *, stop=None):
        calls.append(message)
        keys = keys_by_digest[message["source"]["digest"]]
        return {"entries": [{"payload": {"specifications": [{"key": key} for key in keys]}}]}

    return plan, calls


def test_plan_check_holds_then_cancels_only_work_the_new_release_drops(graph, tmp_path):
    from types import SimpleNamespace

    from nro.orchestration.release_plan_check import check_request, hold_for_check

    registry, rows, _claimed = graph
    request_id = _planned_request(registry, tmp_path)
    with registry.connection(write=True) as db:
        assert hold_for_check(db, "same-release-as-plan") == [request_id]
    assert set(_demand(registry, request_id).values()) == {"held"}
    statuses = {row["work_item_key"]: row for row in registry.work_item_status_snapshot()}
    held = [row for row in statuses.values() if row["status"] == "Held"]
    assert held and all("Checking whether" in row["held_reason"] for row in held)

    keys = {row["work_item_key"] for row in rows.values()}
    plan, calls = _planner({"old-release": keys, "new-release": keys - {"other"}})
    outcome = check_request(
        registry,
        request_id,
        source=SimpleNamespace(root=tmp_path / "new", digest="new-release"),
        python=tmp_path / "python",
        plan=plan,
    )

    assert outcome == {"request": request_id, "dropped": 1, "released": 3}
    demand = _demand(registry, request_id)
    assert demand.pop("other") == "cancelled"
    assert set(demand.values()) == {"active"}
    # Both runs share the request's arguments and site; only the code differs.
    assert [call["argv"] for call in calls] == [["-P", "demo"]] * 2
    assert {call["site"] for call in calls} == {str(tmp_path / "site.toml")}
    assert [call["python"] for call in calls] == ["/old/python", str(tmp_path / "python")]


def test_plan_check_skips_requests_planned_by_the_running_release(graph, tmp_path):
    from nro.orchestration.release_plan_check import hold_for_check

    registry, _rows, _claimed = graph
    request_id = _planned_request(registry, tmp_path, digest="current")
    with registry.connection(write=True) as db:
        assert hold_for_check(db, "current") == []
    assert set(_demand(registry, request_id).values()) == {"active"}


def test_a_failed_plan_check_keeps_the_hold_and_explains(graph, tmp_path):
    from types import SimpleNamespace

    from nro.orchestration.release_plan_check import check_request, hold_for_check

    registry, _rows, _claimed = graph
    request_id = _planned_request(registry, tmp_path)
    with registry.connection(write=True) as db:
        hold_for_check(db, "new-release")

    def fail(_message, *, stop=None):
        raise RuntimeError("Planning failed: definitions unavailable")

    outcome = check_request(
        registry,
        request_id,
        source=SimpleNamespace(root=tmp_path / "new", digest="new-release"),
        python=tmp_path / "python",
        plan=fail,
    )

    assert "definitions unavailable" in outcome["error"]
    assert set(_demand(registry, request_id).values()) == {"held"}
    reasons = {
        row["held_reason"]
        for row in registry.work_item_status_snapshot()
        if row["status"] == "Held"
    }
    assert len(reasons) == 1 and "nro run --resume" in reasons.pop()


def test_a_passed_plan_check_repins_unchanged_work_to_the_current_release(graph, tmp_path):
    import json
    from types import SimpleNamespace

    from nro.orchestration.compiled_request import encode_spec
    from nro.orchestration.release_plan_check import check_request, hold_for_check

    registry, rows, _claimed = graph
    request_id = _planned_request(registry, tmp_path)
    with registry.connection(write=True) as db:
        hold_for_check(db, "new-release")
    workflow = ConfigStore().resolve("main")
    registered = registry.register_workflow(workflow)

    def spec(key, config):
        output = tmp_path / "BIDS/demo/derivatives/nro/anat/main/sub-01" / key / "result.txt"
        return encode_spec(
            WorkItemSpec.create(
                key=key,
                module="anat",
                project="demo",
                participant="01",
                entities={},
                scope="subject",
                module_lineage_id=registered.lineages["anat"],
                directory_label=registered.directory_for("anat"),
                config_fingerprint=config,
                runtime_config=registry.runtime_config_path(registered, "anat"),
                command=(sys.executable, "-m", "nro.modules.anat", "--new"),
                input_paths=(),
                expected_outputs=(output,),
                output_root=output.parent,
                output_prefix=None,
                dependencies=(),
                resource_class="large",
            )
        )

    current = workflow.configuration("anat").fingerprint
    keys = {row["work_item_key"] for row in rows.values()}
    old = {"entries": [{"payload": {"specifications": [{"key": key} for key in keys]}}]}
    new = {
        "entries": [
            {
                "payload": {
                    "specifications": [
                        spec("root", current),
                        spec("leaf", current),
                        spec("other", current),
                        spec("queued", "changed-configuration"),
                    ]
                }
            }
        ]
    }

    def plan(message, *, stop=None):
        return new if message["source"]["digest"] == "new-release" else old

    def command(value, *, site=None):
        return ("/new/python", "/new/source_launcher.py", "new-release", "-", "-", *value[1:])

    before = {key: row["command_json"] for key, row in rows.items()}
    check_request(
        registry,
        request_id,
        source=SimpleNamespace(root=tmp_path / "new", digest="new-release", command=command),
        python=tmp_path / "python",
        plan=plan,
    )
    with registry.connection() as db:
        after = {
            key: json.loads(value)
            for key, value in db.execute(
                """SELECT w.work_item_key, p.command_json FROM work_items w
                   JOIN work_item_payloads p ON p.work_item_id=w.id"""
            )
        }
    for key in ("leaf", "other"):
        assert after[key][2] == "new-release" and after[key][-1] == "--new"
    # A changed revision keeps its admission command until `nro run` readmits it.
    assert after["queued"] == json.loads(before["queued"])


def test_hold_detail_names_a_definitions_schema_change():
    from nro.orchestration.release_plan_check import hold_detail

    error = RuntimeError(
        "Planning failed: Traceback (most recent call last):\n  File x\n"
        "ValueError: Definitions schema 11 is unsupported; expected 10: /defs."
    )
    detail = hold_detail(error)
    assert "Traceback" not in detail
    assert detail.startswith("The definitions store changed schema in this release")
    assert detail.endswith("Run `nro run --resume` to replan it.")
    other = hold_detail(RuntimeError("Planning failed: Traceback\n  File x\nOSError: gone"))
    assert other == "Plan check failed: OSError: gone. Run `nro run --resume` to replan it."

"""Definition drafts, validation, and guarded publication in isolated stores."""

import fcntl
import importlib
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from nro.definitions import editor as definition_editor
from nro.definitions import store as store_module
from nro.definitions.authoring import definition_target, validate_definition
from nro.definitions.store import ConfigStore
from nro.modules.contrasts.authoring import discover_event_files, model_draft
from nro.modules.contrasts.task_models import validate_task_model

definition_cli = importlib.import_module("nro.bin.def")


def edit(argv):
    definition_cli.main(["edit", *argv])


def remove(argv):
    definition_cli.main(["rm", *argv])


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "store"
    shutil.copytree(ConfigStore().root, root)
    monkeypatch.setattr(store_module, "definitions_roots", lambda: (root,))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    return ConfigStore()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    from nro.definitions.migrations import MANIFEST, refresh_manifest

    for parent in path.parents:
        if (parent / MANIFEST).is_file():
            refresh_manifest(parent)
            break
    return path


def _events(path, labels, column="trial_type"):
    return _write(
        path,
        f"onset\tduration\t{column}\tresponse_time\n"
        + "".join(f"{i * 2}\t1\t{label}\t0.5\n" for i, label in enumerate(labels)),
    )


def _interactive(monkeypatch, editor, responses):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("VISUAL", "test-editor --wait")
    monkeypatch.setenv("EDITOR", "unused-editor")
    monkeypatch.setattr(definition_editor.subprocess, "run", editor)
    answers = iter(responses)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))


def test_event_discovery_uses_inheritance_and_source_runs(tmp_path):
    bids = tmp_path / "bids"
    root_table = _events(bids / "alpha" / "task-newtask_events.tsv", ["A"])
    _write(bids / "alpha/sub-01/func/sub-01_task-newtask_bold.nii.gz", "x")
    _write(bids / "alpha/sub-02/func/sub-02_task-newtask_bold.nii.gz", "x")
    specific = _events(bids / "beta/sub-01/ses-1/func/sub-01_ses-1_task-newtask_events.tsv", ["B"])
    _write(specific.with_name("sub-01_ses-1_task-newtask_bold.nii.gz"), "x")
    _write(bids / "alpha/sub-01/derivatives/copy/func/sub-01_task-newtask_bold.nii.gz", "x")
    assert discover_event_files("newtask", bids) == (root_table, specific)
    assert discover_event_files("newtask", bids, projects=("alpha",), participants=("sub-02",)) == (
        root_table,
    )
    with pytest.raises(ValueError, match="Unknown BIDS project"):
        discover_event_files("newtask", bids, projects=("missing",))
    with pytest.raises(ValueError, match="Unknown participant"):
        discover_event_files("newtask", bids, participants=("99",))
    with pytest.raises(ValueError, match="No source BOLD"):
        discover_event_files("missing", bids)
    root_table.unlink()
    with pytest.raises(FileNotFoundError, match="No applicable BIDS"):
        discover_event_files("newtask", bids)


def test_model_draft_unions_conditions_without_inferring_other_predictors(tmp_path):
    paths = [
        _events(tmp_path / "one.tsv", ["S", "S", "n/a"]),
        _events(tmp_path / "two.tsv", ["N", "S"]),
    ]
    messages = []
    model = validate_task_model(yaml.safe_load(model_draft(paths, report=messages.append)))
    assert model["conditions"] == "trial_type"
    assert model["contrasts"] == {"N": {"N": 1}, "S": {"S": 1}}
    assert model["model_set"] == []
    assert "hrf" not in model
    assert "aggregation" not in model
    assert "predictors" not in model
    assert any("1/2 tables" in line for line in messages)
    assert any("no condition label" in line for line in messages)


def test_model_draft_records_explicit_source_tasks(tmp_path):
    table = _events(tmp_path / "events.tsv", ["A", "B"])
    model = yaml.safe_load(model_draft([table], source_tasks=("sentences", "pictures")))
    assert model["tasks"] == ["sentences", "pictures"]


def test_draft_requires_resolution_of_ambiguous_condition_columns(tmp_path):
    table = _events(tmp_path / "events.tsv", ["A", "B"], column="condition")
    with pytest.raises(ValueError, match="Choose --conditions"):
        model_draft([table])
    model = yaml.safe_load(model_draft([table], choose=lambda columns: "condition"))
    assert model["conditions"] == "condition"
    with pytest.raises(ValueError, match="must occur in every"):
        model_draft([table], conditions="absent")
    other = _events(tmp_path / "other.tsv", ["C"])
    with pytest.raises(ValueError, match="trial_type is absent"):
        model_draft([table, other])


def test_draft_maps_unsafe_contrast_names_without_losing_conditions(tmp_path):
    table = _events(tmp_path / "events.tsv", ["A B", "A-B", "trial_type.C"])
    model = yaml.safe_load(model_draft([table]))
    assert len(model["contrasts"]) == 3
    assert {key for weights in model["contrasts"].values() for key in weights} == {
        "A B",
        "A-B",
        "trial_type.trial_type.C",
    }
    from nro.modules.contrasts.compiler import task_node

    node = task_node(model)
    assert {name for contrast in node["Contrasts"] for name in contrast["ConditionList"]} == {
        "trial_type.A B",
        "trial_type.A-B",
        "trial_type.trial_type.C",
    }


def test_model_draft_uses_compact_shorthand_with_equivalent_compilation(tmp_path):
    from copy import deepcopy

    from nro.modules.contrasts.compiler import task_node

    text = model_draft([_events(tmp_path / "events.tsv", ["E", "H"])])
    assert "  E: {E: 1}\n" in text
    model = yaml.safe_load(text)
    qualified = deepcopy(model)
    qualified["contrasts"] = {
        name: {f"trial_type.{key}": weight for key, weight in weights.items()}
        for name, weights in model["contrasts"].items()
    }
    assert task_node(model) == task_node(qualified)


@pytest.mark.parametrize(
    "text",
    [
        "onset\tduration\ttrial_type\n",
        "onset\tduration\ttrial_type\n0\t-1\tA\n",
        "onset\tduration\ttrial_type\nNaN\t1\tA\n",
        "onset\tduration\ttrial_type\ttrial_type\n0\t1\tA\tB\n",
    ],
)
def test_malformed_events_do_not_create_partial_drafts(tmp_path, text):
    with pytest.raises(ValueError):
        model_draft([_write(tmp_path / "events.tsv", text)])


def test_create_model_draft_and_register_local_file(store, tmp_path):
    events = _events(tmp_path / "events.tsv", ["A", "B"])
    output = tmp_path / "draft.yml"
    edit(["contrasts", "newtask", "--events", str(events), "--output", str(output)])
    target = store.root / "contrasts/newtask/main.yml"
    assert not target.exists()
    edit(["contrasts", "newtask", "--file", str(output)])
    assert target.read_text().endswith(output.read_text())
    with pytest.raises(SystemExit):
        edit(["contrasts", "newtask", "--from", "other"])
    edit(["contrasts", "newtask", "--file", str(output)])
    assert yaml.safe_load(target.read_text())["contrasts_set"] == []


def test_create_multitask_model_draft_uses_analysis_namespace(store, tmp_path):
    events = _events(tmp_path / "events.tsv", ["A", "B"])
    output = tmp_path / "draft.yml"
    edit(
        [
            "contrasts",
            "language",
            "--task",
            "sentences",
            "pictures",
            "--events",
            str(events),
            "--output",
            str(output),
        ]
    )
    assert yaml.safe_load(output.read_text())["tasks"] == ["sentences", "pictures"]


def test_config_and_workflow_initialization(store, tmp_path):
    config = tmp_path / "config.yml"
    edit(["module", "clean", "alternative", "--output", str(config)])
    assert yaml.safe_load(config.read_text()) is None
    assert "# Current main defaults" in config.read_text()
    config.write_text("minimum_temporal_rank: 25\n")
    edit(["module", "clean", "alternative", "--file", str(config)])
    assert store.load_configuration("clean", "alternative").values["minimum_temporal_rank"] == 25
    workflow = _write(tmp_path / "workflow.yml", "clean: alternative\n")
    edit(["workflow", "experiment", "--file", str(workflow)])
    assert store.resolve("experiment").selections["clean"] == "alternative"
    expanded = tmp_path / "expanded.yml"
    edit(["workflow", "copy", "--from", "experiment", "--output", str(expanded)])
    assert yaml.safe_load(expanded.read_text())["clean"] == "alternative"
    assert yaml.safe_load(expanded.read_text())["networks"] == "main"


def test_markup_initialization_and_publication(store, tmp_path):
    draft = tmp_path / "markup.yml"
    edit(["markup", "alternative", "--output", str(draft)])
    assert yaml.safe_load(draft.read_text()) == {}
    draft.write_text(
        "demo:\n  sub-01:\n    T1w: anat/sub-01_T1w.nii.gz\n    exclude:\n      - ses-bad\n"
    )
    edit(["markup", "alternative", "--file", str(draft)])
    assert (
        definition_target(store, "markup", "alternative")
        .path.read_text()
        .endswith(draft.read_text())
    )


def test_markup_edit_does_not_revalidate_unrelated_event_catalog(store, tmp_path):
    _write(
        store.root / "events/orphan.tsv",
        "onset\tduration\ttrial_type\n0\t1\tA\n",
    )
    draft = tmp_path / "markup.yml"
    draft.write_text("demo:\n  sub-01:\n    lesion: true\n")
    edit(["markup", "--file", str(draft)])
    assert definition_target(store, "markup", "main").path.read_text().endswith(draft.read_text())

    from nro.definitions.repository import validate_store

    with pytest.raises(ValueError, match="Unindexed event table"):
        validate_store(store.root, require_site=True)


def test_copy_model_removes_execution_membership(store, tmp_path):
    output = tmp_path / "draft.yml"
    edit(["contrasts", "langlocSN", "dev", "--from", "langlocSN", "main", "--output", str(output)])
    assert yaml.safe_load(output.read_text())["contrasts_set"] == []


@pytest.mark.parametrize(
    "kind,identifier,text",
    [
        ("model", "newtask", "conditions: trial_type\ncontrasts: {}\n"),
        ("model", "newtask", "conditions: trial_type\nconditions: other\n"),
        ("config", "clean/alternate", "typo: 2\n"),
        ("config", "clean/alternate", "minimum_temporal_rank: wrong\n"),
        ("config", "clean/main", "minimum_temporal_rank: wrong\n"),
        ("workflow", "alternate", "clean: absent\n"),
        ("workflow", "alternate", "unknown: main\n"),
        ("markup", "alternate", "demo:\n  sub-01:\n    exclude: ses-bad\n"),
    ],
)
def test_validation_rejects_invalid_staged_definitions(store, kind, identifier, text):
    with pytest.raises(ValueError):
        validate_definition(store, definition_target(store, kind, identifier), text)


def test_edit_existing_preserves_comments_without_save_confirmation(store, monkeypatch):
    target = definition_target(store, "config", "clean/main").path
    _write(target, "minimum_temporal_rank: 25\n")
    original = target.read_bytes()

    def editor(command, **kwargs):
        assert command[:2] == ["test-editor", "--wait"]
        assert target.read_bytes() == original
        draft = Path(command[-1])
        assert draft != target
        draft.write_text(draft.read_text() + "\n# Reviewed settings.\n")
        return subprocess.CompletedProcess(command, 0)

    _interactive(monkeypatch, editor, [])
    edit(["module", "clean", "main"])
    assert target.read_text().endswith("# Reviewed settings.\n")


def test_invalid_edit_can_be_corrected_before_publication(store, monkeypatch):
    target = store.root / "workflows/new_workflow.yml"
    calls = []

    def editor(command, **kwargs):
        assert not target.exists()
        calls.append(command)
        Path(command[-1]).write_text("unknown: main\n" if len(calls) == 1 else "clean: main\n")

    _interactive(monkeypatch, editor, ["y"])
    edit(["workflow", "new"])
    assert len(calls) == 2
    assert target.read_text().endswith("clean: main\n")


@pytest.mark.parametrize("outcome", ["invalid", "editor_error", "interrupt", "conflict"])
def test_failed_or_cancelled_edits_preserve_store_and_draft(store, monkeypatch, outcome, capsys):
    target = store.workflow_path("main")[1]
    original = target.read_text()
    drafts = []

    def editor(command, **kwargs):
        draft = Path(command[-1])
        drafts.append(draft)
        draft.write_text("unknown: main\n" if outcome == "invalid" else "clean: main\n")
        if outcome == "conflict":
            target.write_text(original + "# Another author's change.\n")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "editor_error":
            raise subprocess.CalledProcessError(1, command)

    _interactive(monkeypatch, editor, ["n"] if outcome == "invalid" else [])
    with pytest.raises(SystemExit):
        edit(["workflow", "main"])
    expected = original + "# Another author's change.\n" if outcome == "conflict" else original
    assert target.read_text() == expected
    assert drafts[0].is_file()
    assert drafts[0].is_relative_to(store.root)
    assert ".definition-drafts" in drafts[0].parts
    permissions = drafts[0].stat().st_mode & 0o777
    assert permissions & 0o057 == 0
    assert permissions & 0o020
    assert "Draft retained" in capsys.readouterr().err


def test_existing_group_maintainable_draft_directory_is_accepted(store) -> None:
    target = store.workflow_path("main")[1]
    draft = definition_editor.definition_draft_path(target, store.root)
    draft.parent.chmod(0o770)

    assert definition_editor.definition_draft_path(target, store.root) == draft


def test_publicly_accessible_draft_directory_is_rejected(store) -> None:
    target = store.workflow_path("main")[1]
    draft = definition_editor.definition_draft_path(target, store.root)
    draft.parent.chmod(0o777)

    with pytest.raises(ValueError, match="unsafe permissions"):
        definition_editor.definition_draft_path(target, store.root)


def test_exiting_editor_without_write_does_not_publish_or_retain_fresh_draft(
    store, monkeypatch, capsys
):
    target = store.workflow_path("main")[1]
    original = target.read_bytes()

    _interactive(monkeypatch, lambda command, **kwargs: None, [])
    edit(["workflow", "main"])

    assert target.read_bytes() == original
    assert not definition_editor.definition_draft_path(target, store.root).exists()
    assert "No editor write detected" in capsys.readouterr().out


def test_exiting_editor_without_write_skips_store_integrity_scan(store, monkeypatch):
    target = store.workflow_path("main")[1]

    def unexpected_integrity_scan(*_args, **_kwargs):
        raise AssertionError("read-only draft preparation must not scan the store")

    monkeypatch.setattr(
        "nro.definitions.migrations.validate_store_integrity",
        unexpected_integrity_scan,
    )
    _interactive(monkeypatch, lambda command, **kwargs: None, [])

    edit(["workflow", "main"])

    assert target.is_file()


def test_editor_write_publishes_an_unchanged_new_draft(store, monkeypatch):
    target = store.root / "workflows/new_workflow.yml"

    def editor(command, **kwargs):
        draft = Path(command[-1])
        draft.write_text(draft.read_text())

    _interactive(monkeypatch, editor, [])
    edit(["workflow", "new"])

    assert target.is_file()
    assert store.resolve("new").workflow_id == "new"


def test_exiting_new_definition_without_write_does_not_create_it(store, monkeypatch):
    target = store.root / "workflows/new_workflow.yml"
    _interactive(monkeypatch, lambda command, **kwargs: None, [])

    edit(["workflow", "new"])

    assert not target.exists()


def test_exiting_reopened_invalid_draft_without_write_retains_it(store, monkeypatch):
    target = store.workflow_path("main")[1]
    calls = 0

    def editor(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            Path(command[-1]).write_text("unknown: main\n")

    _interactive(monkeypatch, editor, ["y"])
    edit(["workflow", "main"])

    draft = definition_editor.definition_draft_path(target, store.root)
    assert draft.read_text().endswith("unknown: main\n")


def test_later_edit_offers_and_recovers_saved_draft(store, monkeypatch, capsys):
    target = store.workflow_path("main")[1]
    saved_text = "clean: main\n# unfinished work\n"

    def first_editor(command, **kwargs):
        Path(command[-1]).write_text(saved_text)
        raise KeyboardInterrupt

    _interactive(monkeypatch, first_editor, [])
    with pytest.raises(SystemExit):
        edit(["workflow", "main"])

    def second_editor(command, **kwargs):
        draft = Path(command[-1])
        assert draft.read_text().endswith(saved_text)
        draft.write_text(draft.read_text() + "# recovered\n")

    _interactive(monkeypatch, second_editor, [""])
    edit(["workflow", "main"])

    report = capsys.readouterr()
    assert "A saved draft is available" in report.out
    assert "Recovered the saved draft" in report.out
    assert target.read_text().endswith("# recovered\n")
    assert not definition_editor.definition_draft_path(target, store.root).exists()


def test_later_edit_can_discard_saved_draft_and_start_over(store, monkeypatch):
    target = store.workflow_path("main")[1]
    published = target.read_text()

    def first_editor(command, **kwargs):
        Path(command[-1]).write_text("clean: main\n# discard me\n")
        raise KeyboardInterrupt

    _interactive(monkeypatch, first_editor, [])
    with pytest.raises(SystemExit):
        edit(["workflow", "main"])

    def second_editor(command, **kwargs):
        assert Path(command[-1]).read_text() == published

    _interactive(monkeypatch, second_editor, ["s"])
    edit(["workflow", "main"])

    assert target.read_text() == published
    assert not definition_editor.definition_draft_path(target, store.root).exists()


def test_noninteractive_edit_does_not_overwrite_saved_draft(store, monkeypatch, tmp_path):
    target = store.workflow_path("main")[1]
    draft = definition_editor.definition_draft_path(target, store.root)
    draft.write_text("clean: main\n# saved work\n")
    source = _write(tmp_path / "replacement.yml", "clean: main\n# replacement\n")

    with pytest.raises(SystemExit):
        edit(["workflow", "main", "--file", str(source)])

    assert draft.read_text() == "clean: main\n# saved work\n"
    assert not target.read_text().endswith("# replacement\n")


def test_noninteractive_edit_without_file_is_an_error(store):
    for argv in (["workflow", "absent"], ["workflow", "main"], ["workflow", "new"]):
        with pytest.raises(SystemExit):
            edit(argv)
    assert not (store.root / "workflows/new_workflow.yml").exists()


@pytest.mark.parametrize(
    "available,expected",
    [
        ({"vi", "nano"}, "/bin/nano"),
        ({"vi"}, "/bin/vi"),
    ],
)
def test_editor_fallback_prefers_nano(store, monkeypatch, available, expected):
    def editor(command, **kwargs):
        assert command[0] == expected

    _interactive(monkeypatch, editor, [])
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.delenv("EDITOR", raising=False)
    monkeypatch.setattr(
        definition_editor.shutil,
        "which",
        lambda name: f"/bin/{name}" if name in available else None,
    )
    edit(["workflow", "main"])


@pytest.mark.parametrize("extra", [["--from", "main"], ["--output", "draft.yml"]])
def test_existing_target_rejects_creation_options(store, monkeypatch, extra):
    _interactive(monkeypatch, lambda *a, **kw: pytest.fail("Editor must not start"), [])
    with pytest.raises(SystemExit):
        edit(["workflow", "main", *extra])


def test_guarded_save_rejects_conflicts_and_preserves_modes(tmp_path):
    target = _write(tmp_path / "model.yml", "original")
    target.chmod(0o664)
    with pytest.raises(ValueError, match="changed during editing"):
        definition_editor.save_definition(target, "new", expected=b"different")
    definition_editor.save_definition(target, "new", expected=b"original")
    assert target.read_text() == "new"
    assert target.stat().st_mode & 0o777 == 0o664
    with pytest.raises(ValueError):
        definition_editor.save_definition(target, "overwrite", expected=None)
    link = tmp_path / "link.yml"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symbolic link"):
        definition_editor.read_definition(link)


def test_guarded_save_respects_another_authors_lock(tmp_path):
    target = _write(tmp_path / "model.yml", "original")
    lock = target.with_name(f".{target.name}.edit.lock")
    with lock.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Another writer"):
            definition_editor.save_definition(target, "new", expected=b"original")
    assert target.read_text() == "original"


def test_local_output_cannot_overwrite_or_bypass_store_publication(store, tmp_path):
    output = _write(tmp_path / "draft.yml", "keep this draft")
    with pytest.raises(SystemExit):
        edit(["workflow", "new", "--output", str(output)])
    assert output.read_text() == "keep this draft"
    alias = tmp_path / "store-link"
    alias.symlink_to(store.root, target_is_directory=True)
    with pytest.raises(SystemExit):
        edit(["workflow", "new", "--output", str(alias / "workflows/new_workflow.yml")])
    assert not (store.root / "workflows/new_workflow.yml").exists()


def test_delete_model_then_recreate_from_event_defaults(store, tmp_path, capsys):
    target = store.root / "contrasts/newtask/main.yml"
    _write(target, "model_set: main\nconditions: trial_type\ncontrasts:\n  AvB: {A: 1, B: -1}\n")
    original = target.read_bytes()
    unrelated = _write(
        target.parent / "alternative.yml",
        "model_set: []\nconditions: trial_type\ncontrasts:\n  A: {A: 1}\n",
    )
    remove(["contrasts", "newtask", "--yes"])
    report = capsys.readouterr().out
    backup = Path(report.split("Recovery copy: ", 1)[1].split(" (temporary", 1)[0])
    assert backup.read_bytes() == original
    assert not target.exists()
    assert yaml.safe_load(unrelated.read_text())["contrasts"] == {"A": {"A": 1}}
    events = _events(tmp_path / "events.tsv", ["A", "B"])
    draft = tmp_path / "reset.yml"
    edit(["contrasts", "newtask", "--events", str(events), "--output", str(draft)])
    edit(["contrasts", "newtask", "--file", str(draft)])
    model = yaml.safe_load(target.read_text())
    assert model["contrasts_set"] == []
    assert model["contrasts"] == {"A": {"A": 1}, "B": {"B": 1}}


@pytest.mark.parametrize("response", ["n", "y"])
def test_delete_requires_confirmation(store, monkeypatch, response):
    target = _write(store.root / "workflows/experiment_workflow.yml", "{}\n")
    with pytest.raises(SystemExit):
        remove(["workflow", "experiment"])
    assert target.exists()
    _interactive(
        monkeypatch,
        lambda *args, **kwargs: pytest.fail("Deletion must not open an editor"),
        [response],
    )
    remove(["workflow", "experiment"])
    assert target.exists() == (response == "n")


def test_delete_rejects_changed_targets_after_confirmation(store, monkeypatch):
    target = _write(store.root / "workflows/experiment_workflow.yml", "{}\n")
    _interactive(monkeypatch, lambda *args, **kwargs: None, [])

    def confirm(prompt):
        target.write_text("clean: main\n")
        return "y"

    monkeypatch.setattr("builtins.input", confirm)
    with pytest.raises(SystemExit):
        remove(["workflow", "experiment"])
    assert target.read_text() == "clean: main\n"


def test_delete_main_config_restores_packaged_default_and_warns_about_references(store, capsys):
    main = _write(store.configs / "clean/main_clean.yml", "minimum_temporal_rank: 25\n")
    assert store.load_configuration("clean", "main").values["minimum_temporal_rank"] == 25
    remove(["module", "clean", "main", "--yes"])
    assert not main.exists()
    assert store.load_configuration("clean", "main").values["minimum_temporal_rank"] == 30
    assert "packaged main configuration" in capsys.readouterr().out
    alternative = _write(store.configs / "clean/alternative_clean.yml", "{}\n")
    workflow = _write(store.root / "workflows/experiment_workflow.yml", "clean: alternative\n")
    with pytest.raises(SystemExit):
        remove(["module", "clean", "alternative", "--yes"])
    assert alternative.exists()
    assert workflow.read_text() == "clean: alternative\n"
    assert "experiment" in capsys.readouterr().out


def test_delete_checks_identity_and_uses_authoring_lock(store):
    target = _write(store.root / "workflows/experiment_workflow.yml", "{}\n")
    for identifier in ("absent", "../experiment"):
        with pytest.raises(SystemExit):
            remove(["workflow", identifier, "--yes"])
    lock = target.with_name(f".{target.name}.edit.lock")
    with lock.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit):
            remove(["workflow", "experiment", "--yes"])
    assert target.exists()


def test_definition_listing_reports_active_layers(store, capsys):
    _write(store.configs / "anat/fast_anat.yml", "surface_reconstruction_engine: fastsurfer\n")
    definition_cli.main(["ls", "module", "anat", "--json"])
    rows = yaml.safe_load(capsys.readouterr().out)

    assert {(row["id"], row["source"]) for row in rows} == {
        ("main", "packaged"),
        ("fast", "selected"),
    }

    definition_cli.main(["ls", "workflow"])
    output = capsys.readouterr().out
    assert output.startswith("ID")
    assert "main" in output


def test_new_froi_analysis_starts_from_draft_and_is_validated(store, monkeypatch):
    target = store.root / "froi/lang/main.yml"
    calls = []

    def editor(command, **kwargs):
        draft = Path(command[-1])
        calls.append(draft.read_text())
        draft.write_text(
            "select: {source: network:lang}\n"
            + (
                "evaluate: [contrast:langloc/main:S-N]\nfroi_set: [main]\n"
                if len(calls) > 1
                else ""
            )
        )

    _interactive(monkeypatch, editor, ["y"])
    edit(["froi", "lang"])
    assert "source: network:lang" in calls[0]
    assert len(calls) == 2
    assert "contrast:langloc/main:S-N" in target.read_text()


def test_modules_without_analyses_point_to_module_edit(store, capsys):
    with pytest.raises(SystemExit):
        edit(["clean", "main"])
    assert "nro def edit module clean" in capsys.readouterr().err

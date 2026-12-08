import os
from pathlib import Path

import pytest

from nro.orchestration.runner_graph import RunnerGraph, StagePlan, Step, artifact_decision


def test_shared_artifact_rule_detects_newer_input_without_deleting_output(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.write_text("one")
    output.write_text("result")
    assert artifact_decision((output,), False, inputs=(source,))[0] is False

    newer = output.stat().st_mtime + 2
    os.utime(source, (newer, newer))
    should_run, reason = artifact_decision((output,), False, inputs=(source,))
    assert should_run
    assert "newer" in reason
    assert output.exists()


def test_symlinked_output_counts_from_when_the_link_was_written(tmp_path: Path) -> None:
    raw = tmp_path / "raw_bold.nii.gz"
    motion = tmp_path / "motion.par"
    output = tmp_path / "desc-marss_bold.nii.gz"
    raw.write_text("acquired long ago")
    motion.write_text("estimated later")
    old, later = raw.stat().st_mtime - 10_000, raw.stat().st_mtime - 100
    os.utime(raw, (old, old))
    os.utime(motion, (later, later))
    # A pass-through step links its output to the unchanged source file.
    output.symlink_to(raw)

    assert artifact_decision((output,), False, inputs=(motion,))[0] is False

    newer = output.lstat().st_mtime + 2
    os.utime(motion, (newer, newer))
    should_run, reason = artifact_decision((output,), False, inputs=(motion,))
    assert should_run
    assert "newer" in reason


def test_missing_inputs_are_ignored_but_existing_private_changes_are_not(
    tmp_path: Path,
) -> None:
    output = tmp_path / "derivative"
    missing_work = tmp_path / "work" / "checkpoint"
    output.write_text("published")
    assert artifact_decision((output,), False, inputs=(missing_work,))[0] is False

    missing_work.parent.mkdir()
    missing_work.write_text("changed")
    newer = output.stat().st_mtime + 2
    os.utime(missing_work, (newer, newer))
    assert artifact_decision((output,), False, inputs=(missing_work,))[0] is True


def test_completion_marker_governs_freshness_for_retained_outputs(tmp_path: Path) -> None:
    retained = tmp_path / "retained"
    generated = tmp_path / "generated"
    source = tmp_path / "source"
    marker = tmp_path / "stage.complete"
    for path in (retained, generated, source, marker):
        path.write_text(path.name)
    os.utime(retained, (1, 1))
    os.utime(generated, (2, 2))
    os.utime(source, (3, 3))
    os.utime(marker, (4, 4))

    should_run, reason = artifact_decision(
        (retained, generated, marker),
        False,
        inputs=(source,),
        freshness_marker=marker,
    )

    assert should_run is False
    assert reason == "Output(s) exist and are up to date."


def test_completion_marker_must_be_a_declared_output(tmp_path: Path) -> None:
    output = tmp_path / "output"
    marker = tmp_path / "stage.complete"
    output.write_text("output")
    marker.write_text("complete")

    with pytest.raises(ValueError, match="must also be a declared output"):
        artifact_decision((output,), False, freshness_marker=marker)


def test_completion_marker_does_not_change_the_scientific_contract(tmp_path: Path) -> None:
    output = tmp_path / "output"
    marker = tmp_path / "stage.complete"
    outputs = (output, marker)
    without_marker = RunnerGraph("test")
    without_marker.add(Step.command_step(("true",), outputs=outputs))
    without_marker.freeze()
    with_marker = RunnerGraph("test")
    with_marker.add(Step.command_step(("true",), outputs=outputs, freshness_marker=marker))
    with_marker.freeze()

    assert with_marker.contract_payload(signature="same") == without_marker.contract_payload(
        signature="same"
    )


def test_frozen_graph_infers_dependencies_from_all_declared_producers(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    intermediate = tmp_path / "intermediate"
    result = tmp_path / "result"
    graph = RunnerGraph("test")
    producer = graph.add(
        Step.python(
            name="Produce intermediate",
            inputs=(source,),
            outputs=(intermediate,),
            action=lambda: None,
        )
    )
    consumer = graph.add(
        Step.python(
            name="Produce result",
            inputs=(intermediate,),
            outputs=(result,),
            action=lambda: None,
        )
    )

    graph.freeze()

    assert graph.dependencies(consumer) == (producer.id,)
    assert graph.ordered_steps() == (producer, consumer)


def test_graph_construction_does_not_consult_artifact_freshness(
    tmp_path: Path,
) -> None:
    output = tmp_path / "derivative"
    output.write_text("published")
    graph = RunnerGraph("test")
    step = graph.add(Step.python(name="Always declared", outputs=(output,), action=lambda: None))

    graph.freeze()

    assert graph.steps == (step,)
    assert graph.results == {}


def test_stage_plan_binds_steps_to_typed_products(tmp_path: Path) -> None:
    step = Step.python(
        name="Produce output",
        outputs=(tmp_path / "output",),
        action=lambda: None,
    )
    plan = StagePlan(steps=(step,), products={"output": step.outputs[0]})

    assert plan.steps == (step,)
    assert plan.products == {"output": tmp_path / "output"}

    with pytest.raises(TypeError, match="only Step"):
        StagePlan(steps=(object(),), products=None)  # type: ignore[arg-type]


def test_frozen_graph_rejects_mutation(tmp_path: Path) -> None:
    graph = RunnerGraph("test").freeze()
    with pytest.raises(RuntimeError, match="after the runner graph is frozen"):
        graph.add(
            Step.python(
                name="Too late",
                outputs=(tmp_path / "output",),
                action=lambda: None,
            )
        )


def test_graph_rejects_duplicate_output_producers(tmp_path: Path) -> None:
    output = tmp_path / "output"
    graph = RunnerGraph("test")
    graph.add(Step.python(name="First", outputs=(output,), action=lambda: None))
    with pytest.raises(ValueError, match="Duplicate step id"):
        graph.add(Step.python(name="Second", outputs=(output,), action=lambda: None))


def test_substantive_contract_ignores_command_rendering(tmp_path: Path) -> None:
    contract = tmp_path / "runner-contract.json"
    source = tmp_path / "source"
    output = tmp_path / "output"

    original = RunnerGraph("test")
    original.add(
        Step.command_step(
            ["tool", "--input", str(source), "--output", str(output)],
            name="Transform",
            inputs=(source,),
            outputs=(output,),
        )
    )
    original.freeze().reconcile_contract(contract, signature="same-data-and-workflow")

    reformatted = RunnerGraph("test")
    reformatted.add(
        Step.command_step(
            ["tool", f"--input={source}", f"--output={output}"],
            name="Transform",
            inputs=(source,),
            outputs=(output,),
        )
    )
    reformatted.freeze().bind_contract(contract, signature="same-data-and-workflow")
    assert reformatted.changed_steps(contract, signature="new-data-and-workflow") == frozenset()


def test_changed_steps_compares_scientific_declarations_independently(tmp_path: Path) -> None:
    contract = tmp_path / "runner-contract.json"
    first_output = tmp_path / "first.txt"
    second_output = tmp_path / "second.txt"
    original = RunnerGraph("test")
    first = original.add(
        Step.python(
            name="First label",
            outputs=(first_output,),
            action=lambda: None,
            parameters={"resolution": 1},
        )
    )
    original.add(
        Step.python(
            name="Second",
            outputs=(second_output,),
            action=lambda: None,
            parameters={"method": "same"},
        )
    )
    original.freeze().reconcile_contract(contract, signature="old-work_item")

    current = RunnerGraph("test")
    changed = current.add(
        Step.python(
            name="Renamed first label",
            outputs=(first_output,),
            action=lambda: None,
            parameters={"resolution": 2},
        )
    )
    current.add(
        Step.python(
            name="Second",
            outputs=(second_output,),
            action=lambda: None,
            parameters={"method": "same"},
        )
    )
    current.freeze()

    assert first.id == changed.id
    assert current.changed_steps(contract, signature="old-work_item") == frozenset({changed.id})


def _work_graph(work_root, public_root, *, tool="tool", work_root_known=True):
    """Return a two-step graph: a WORK intermediate published to a public file."""
    intermediate = work_root / "nro" / "func" / "item" / "reg" / "series.nii"
    published = public_root / "series.nii.gz"
    graph = RunnerGraph("func", work_root=work_root if work_root_known else None)
    graph.add(
        Step.command_step(
            [tool, "--out", str(intermediate)],
            name="Resample",
            outputs=(intermediate,),
        )
    )
    graph.add(
        Step.command_step(
            ["gzip", str(intermediate), str(published)],
            name="Publish",
            inputs=(intermediate,),
            outputs=(published,),
        )
    )
    return graph.freeze()


def test_contract_writes_work_paths_relative_to_the_work_root(tmp_path: Path) -> None:
    import json

    contract = tmp_path / "runner-contract.json"
    work, public = tmp_path / "WORK" / "derivatives", tmp_path / "BIDS"
    graph = _work_graph(work, public)
    graph.reconcile_contract(contract, signature="s")
    text = contract.read_text()
    assert "$NRO_WORK/nro/func/item/reg/series.nii" in text
    assert str(work) not in text
    publish = json.loads(text)["nodes"][1]
    assert publish["outputs"] == [str((public / "series.nii.gz").resolve())]

    moved = _work_graph(tmp_path / "elsewhere" / "derivatives", public)
    assert [step.id for step in moved.ordered_steps()] == [
        step.id for step in graph.ordered_steps()
    ]
    assert moved.step_contract_changes(contract, signature="s") == {}


def test_legacy_absolute_work_contract_still_matches_and_is_settled(tmp_path: Path) -> None:
    import json

    contract = tmp_path / "runner-contract.json"
    work, public = tmp_path / "WORK" / "derivatives", tmp_path / "BIDS"
    _work_graph(work, public, work_root_known=False).reconcile_contract(contract, signature="s")
    assert "$NRO_WORK" not in contract.read_text()

    current = _work_graph(work, public)
    (public / "series.nii.gz").parent.mkdir(parents=True)
    (public / "series.nii.gz").write_text("x")
    assert current.step_contract_changes(contract, signature="s") == {}

    current.initialize_step_contract(contract, signature="s")
    nodes = json.loads(contract.read_text())["nodes"]
    assert [node["id"] for node in nodes] == [step.id for step in current.ordered_steps()]
    assert not any("accept_relocated_signatures" in node for node in nodes)
    assert all(str(work) not in json.dumps(node) for node in nodes)


def test_legacy_contract_translation_still_detects_real_changes(tmp_path: Path) -> None:
    contract = tmp_path / "runner-contract.json"
    work, public = tmp_path / "WORK" / "derivatives", tmp_path / "BIDS"
    _work_graph(work, public, work_root_known=False).reconcile_contract(contract, signature="s")
    current = _work_graph(work, public)
    current.initialize_step_contract(contract, signature="s")

    changed = _work_graph(work, public, tool="other-tool")
    resample = changed.ordered_steps()[0]
    assert changed.step_contract_changes(contract, signature="s") == {
        resample.id: "declaration_changed"
    }


def test_legacy_contract_translation_keeps_comparing_scientific_parameters(
    tmp_path: Path,
) -> None:
    contract = tmp_path / "runner-contract.json"
    work = tmp_path / "WORK" / "derivatives"
    output = work / "nro" / "clean" / "item" / "smooth" / "smoothed.nii"

    def graph(fwhm, work_root):
        built = RunnerGraph("clean", work_root=work_root)
        built.add(
            Step.python(
                name="Smooth",
                outputs=(output,),
                action=lambda: None,
                parameters={"fwhm": fwhm},
            )
        )
        return built.freeze()

    graph(4, None).reconcile_contract(contract, signature="s")
    assert graph(4, work).step_contract_changes(contract, signature="s") == {}
    changed = graph(6, work)
    assert changed.step_contract_changes(contract, signature="s") == {
        changed.ordered_steps()[0].id: "declaration_changed"
    }


def test_command_signature_ignores_work_location_inside_compound_tokens(tmp_path: Path) -> None:
    def graph(work_root):
        prefix = work_root / "nro" / "func" / "item" / "reg" / "syn_"
        built = RunnerGraph("func", work_root=work_root)
        built.add(
            Step.command_step(
                [
                    "antsRegistration",
                    "--output",
                    f"[{prefix},{prefix}Warped.nii.gz]",
                    "--bind",
                    f"{work_root}/nro:{work_root}/nro",
                ],
                name="Register",
                outputs=(Path(f"{prefix}Warped.nii.gz"),),
            )
        )
        return built.freeze()

    first = graph(tmp_path / "a" / "derivatives")
    second = graph(tmp_path / "b" / "derivatives")
    step = first.ordered_steps()[0]
    assert first._contract_step(step) == second._contract_step(second.ordered_steps()[0])


def _layout_graph(work, public, *, new_layout, move=None):
    """Return a graph whose intermediate lives in reg/ (old) or resample/ (new)."""
    item = work / "nro" / "func" / "item"
    folder = "resample" if new_layout else "reg"
    intermediate = item / folder / "series.nii"
    published = public / "series.nii.gz"
    graph = RunnerGraph("func", work_root=work)
    if new_layout:
        graph.step_root = item
        graph.layout_move = move
    graph.add(
        Step.command_step(
            ["tool", "--out", str(intermediate)], name="Resample", outputs=(intermediate,)
        )
    )
    graph.add(
        Step.command_step(
            ["gzip", str(intermediate), str(published)],
            name="Publish",
            inputs=(intermediate,),
            outputs=(published,),
        )
    )
    return graph.freeze()


def test_layout_move_keeps_saved_contracts_matching(tmp_path: Path) -> None:
    import json

    contract = tmp_path / "runner-contract.json"
    work, public = tmp_path / "WORK" / "derivatives", tmp_path / "BIDS"
    _layout_graph(work, public, new_layout=False).reconcile_contract(contract, signature="s")
    (public / "series.nii.gz").parent.mkdir(parents=True)
    (public / "series.nii.gz").write_text("x")

    # A layout move ships in a new release, so the graph signature changes.
    unmoved = _layout_graph(work, public, new_layout=True)
    assert set(unmoved.step_contract_changes(contract, signature="s2").values()) == {
        "declaration_changed"
    }

    def move(path: str) -> str:
        return path.replace("/item/reg/", "/item/resample/")

    moved = _layout_graph(work, public, new_layout=True, move=move)
    assert moved.step_contract_changes(contract, signature="s2") == {}
    moved.initialize_step_contract(contract, signature="s2")
    nodes = json.loads(contract.read_text())["nodes"]
    assert [node["id"] for node in nodes] == [step.id for step in moved.ordered_steps()]
    assert not any("accept_relocated_signatures" in node for node in nodes)


def test_step_root_requires_one_directory_per_step(tmp_path: Path) -> None:
    work = tmp_path / "WORK" / "derivatives"
    item = work / "nro" / "func" / "item"

    def graph(*outputs_by_step):
        built = RunnerGraph("func", work_root=work)
        built.step_root = item
        for index, outputs in enumerate(outputs_by_step):
            built.add(Step.python(name=f"step {index}", outputs=outputs, action=lambda: None))
        return built

    good = graph((item / "a" / "x",), (item / "b" / "y", item / "b" / "z")).freeze()
    assert [good.step_key(step) for step in good.ordered_steps()] == ["a", "b"]
    with pytest.raises(ValueError, match="share step directory 'a'"):
        graph((item / "a" / "x",), (item / "a" / "y",)).freeze()
    with pytest.raises(ValueError, match="several step directories"):
        graph((item / "a" / "x", item / "b" / "y")).freeze()
    with pytest.raises(ValueError, match="outside a step directory"):
        graph((item / "loose.txt",)).freeze()
    with pytest.raises(ValueError, match="outside a step directory"):
        graph((work / "elsewhere" / "x",)).freeze()

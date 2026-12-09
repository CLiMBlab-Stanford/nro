"""The cleaning graph keeps its step contracts across refactors."""

from __future__ import annotations

import pytest
from test_branch_cleaning_execution import cleaning_case  # noqa: F401 (fixture)

from nro.modules.clean import module as clean


@pytest.mark.parametrize("space", ["T1w", "fsnative"])
@pytest.mark.parametrize("smoothing", [0, 2])
def test_clean_graph_matches_golden_contract(
    cleaning_case,  # noqa: F811
    tmp_path,
    monkeypatch,
    space,
    smoothing,
):
    from graph_golden import assert_matches_golden, record_graph

    args, context, _, _ = cleaning_case
    session = "session" if "--ses-id" in args else "subject"

    def build():
        runner, _, _ = clean.build_module(
            args + ["--space", space, "--smoothing", str(smoothing)], execution_context=context
        )
        return runner

    assert_matches_golden(
        f"clean_{session}_{space}_smoothing-{smoothing}",
        record_graph(build, tmp_path, monkeypatch),
    )

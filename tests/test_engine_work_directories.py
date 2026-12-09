"""Module entry points and purge name work-item work directories the same way."""

from pathlib import Path

import pytest

from nro.engine.paths import WORK_DIRECTORY_MODULES, work_item_work_dir

ROOT = Path("/work/demo/derivatives/nro")


@pytest.mark.parametrize(
    ("module", "values", "expected"),
    [
        ("anat", {}, "anat/main/sub-1"),
        ("func", {"run_stem": "sub-1_task-a_bold"}, "func/main/sub-1/func/sub-1_task-a_bold"),
        (
            "func",
            {"ses_id": "ses-1", "run_stem": "sub-1_ses-1_task-a_bold"},
            "func/main/sub-1/ses-1/func/sub-1_ses-1_task-a_bold",
        ),
        (
            "clean",
            {
                "ses_id": "ses-1",
                "run_stem": "sub-1_ses-1_task-a",
                "space": "T1w",
                "smoothing_mm": 2,
            },
            "clean/main/sub-1/ses-1/sub-1_ses-1_task-a/space-T1w_smoothing-2mm",
        ),
        (
            "networks",
            {"space": "fsnative", "smoothing_mm": 0},
            "networks/main/space-fsnative_smoothing-0mm/sub-1",
        ),
        ("contrasts", {"prefix": "sub-1_model-x"}, "contrasts/main/sub-1_model-x"),
    ],
)
def test_work_item_work_dir_follows_each_module_layout(module, values, expected) -> None:
    root = ROOT / module / "main"
    assert work_item_work_dir(module, root, sub_id="sub-1", **values) == ROOT / expected


def test_work_item_work_dir_requires_the_values_a_module_uses() -> None:
    with pytest.raises(ValueError, match="run stem"):
        work_item_work_dir("func", ROOT, sub_id="sub-1")
    with pytest.raises(ValueError, match="space"):
        work_item_work_dir("dynconn", ROOT, sub_id="sub-1", smoothing_mm=0)
    with pytest.raises(ValueError, match="No work directory layout"):
        work_item_work_dir("analyses", ROOT, sub_id="sub-1")
    assert "analyses" not in WORK_DIRECTORY_MODULES

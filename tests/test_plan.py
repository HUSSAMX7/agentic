import pytest

from harness.plan import format_plan, normalize_plan, update_plan


def test_update_plan_keeps_latest_plan_in_run_state() -> None:
    run_state: dict = {}
    first = update_plan(
        run_state,
        [
            {"step": "Read inputs", "status": "in_progress"},
            {"step": "Write outputs", "status": "pending"},
        ],
    )
    second = update_plan(
        run_state,
        [
            {"step": "Read inputs", "status": "completed"},
            {"step": "Draft in work/", "status": "in_progress"},
            {"step": "Write outputs", "status": "pending"},
        ],
    )

    assert "[in_progress] Read inputs" in first
    assert run_state["plan"][1]["step"] == "Draft in work/"
    assert "[completed] Read inputs" in second
    assert format_plan(run_state["plan"]).startswith("[plan]")


def test_normalize_plan_rejects_two_in_progress_tasks() -> None:
    with pytest.raises(ValueError, match="in_progress"):
        normalize_plan(
            [
                {"step": "One", "status": "in_progress"},
                {"step": "Two", "status": "in_progress"},
            ]
        )

import pytest

from harness.agent import create_thread
from harness.plan import format_plan, format_plan_update, normalize_plan, update_plan
from harness.tools import UPDATE_PLAN_TOOL, execute_tool


PLAN = [
    {"step": "Read inputs", "status": "in_progress"},
    {"step": "Write outputs", "status": "pending"},
]


def test_update_plan_keeps_latest_plan_in_run_state() -> None:
    run_state: dict = {}
    first = update_plan(run_state, PLAN)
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


def test_update_plan_stores_explanation() -> None:
    run_state: dict = {}
    result = update_plan(
        run_state,
        PLAN,
        "Split writing after reviewing the source documents.",
    )

    assert run_state["plan_explanation"] == "Split writing after reviewing the source documents."
    assert result.startswith("[plan explanation]")
    assert "Split writing after reviewing the source documents." in result
    assert "[plan]" in result


def test_update_plan_without_explanation_clears_previous_explanation() -> None:
    run_state: dict = {}
    update_plan(run_state, PLAN, "Initial structure.")
    result = update_plan(
        run_state,
        [
            {"step": "Read inputs", "status": "completed"},
            {"step": "Write outputs", "status": "in_progress"},
        ],
    )

    assert run_state["plan_explanation"] is None
    assert "[plan explanation]" not in result
    assert result.startswith("[plan]")


def test_update_plan_treats_null_explanation_as_absent() -> None:
    run_state: dict = {}
    update_plan(run_state, PLAN, "Keep this only for the first update.")
    result = update_plan(run_state, PLAN, None)

    assert run_state["plan_explanation"] is None
    assert "[plan explanation]" not in result


def test_plan_explanations_are_independent_between_threads() -> None:
    parent = create_thread("parent")
    child = create_thread("child")

    update_plan(parent, PLAN, "Parent changed the structure.")
    update_plan(
        child,
        [
            {"step": "Child reads sources", "status": "in_progress"},
            {"step": "Child returns findings", "status": "pending"},
        ],
        "Child created its own plan.",
    )
    update_plan(
        child,
        [
            {"step": "Child reads sources", "status": "completed"},
            {"step": "Child returns findings", "status": "in_progress"},
        ],
    )

    assert parent["plan_explanation"] == "Parent changed the structure."
    assert child["plan_explanation"] is None
    assert parent["plan"][0]["step"] == "Read inputs"
    assert child["plan"][0]["step"] == "Child reads sources"


def test_normalize_plan_rejects_two_in_progress_tasks() -> None:
    with pytest.raises(ValueError, match="in_progress"):
        normalize_plan(
            [
                {"step": "One", "status": "in_progress"},
                {"step": "Two", "status": "in_progress"},
            ]
        )


def test_update_plan_tool_schema_allows_null_explanation() -> None:
    explanation = UPDATE_PLAN_TOOL["parameters"]["properties"]["explanation"]

    assert UPDATE_PLAN_TOOL["strict"] is True
    assert explanation["type"] == ["string", "null"]
    assert explanation["description"] == "Optional explanation for this plan update."
    assert "explanation" in UPDATE_PLAN_TOOL["parameters"]["required"]
    assert "plan" in UPDATE_PLAN_TOOL["parameters"]["required"]


def test_execute_tool_update_plan_accepts_null_explanation(tmp_path) -> None:
    run_state = create_thread("main")
    result = execute_tool(
        "update_plan",
        {"explanation": None, "plan": PLAN},
        {
            "root": tmp_path,
            "inputs": tmp_path,
            "work": tmp_path,
            "outputs": tmp_path,
        },
        {},
        run_state,
    )

    assert run_state["plan_explanation"] is None
    assert "[plan explanation]" not in result
    assert format_plan_update(run_state["plan"], run_state["plan_explanation"]) == result

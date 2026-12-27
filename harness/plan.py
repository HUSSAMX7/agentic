"""In-memory task plan for the current run."""

from __future__ import annotations

PLAN_STATUSES = ("pending", "in_progress", "completed")


def update_plan(run_state: dict, items: list[dict], explanation: str | None = None) -> str:
    plan = normalize_plan(items)
    run_state["plan"] = plan
    run_state["plan_explanation"] = normalize_explanation(explanation)
    return format_plan_update(plan, run_state["plan_explanation"])


def normalize_explanation(explanation: str | None) -> str | None:
    if explanation is None:
        return None
    text = str(explanation).strip()
    return text or None


def normalize_plan(items: list[dict]) -> list[dict[str, str]]:
    if not isinstance(items, list) or not items:
        raise ValueError("Plan must be a non-empty list of tasks.")

    plan: list[dict[str, str]] = []
    in_progress = 0
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Plan item {index} must be an object.")
        step = str(item.get("step") or "").strip()
        status = str(item.get("status") or "").strip()
        if not step:
            raise ValueError(f"Plan item {index} is missing a step description.")
        if status not in PLAN_STATUSES:
            allowed = ", ".join(PLAN_STATUSES)
            raise ValueError(f"Plan item {index} has invalid status '{status}'. Use: {allowed}.")
        if status == "in_progress":
            in_progress += 1
        plan.append({"step": step, "status": status})

    if in_progress > 1:
        raise ValueError("Only one plan task can be in_progress at a time.")
    return plan


def format_plan(plan: list[dict[str, str]] | None) -> str:
    if not plan:
        return "[plan] (empty)"
    lines = ["[plan]"]
    for index, item in enumerate(plan, start=1):
        lines.append(f"  {index}. [{item['status']}] {item['step']}")
    return "\n".join(lines)


def format_plan_update(plan: list[dict[str, str]] | None, explanation: str | None = None) -> str:
    plan_text = format_plan(plan)
    if not explanation:
        return plan_text
    return f"[plan explanation]\n{explanation}\n\n{plan_text}"

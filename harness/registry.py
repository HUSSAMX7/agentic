"""In-memory agent registry for a single run session."""

from __future__ import annotations

AGENT_STATUSES = ("pending", "running", "completed", "failed", "cancelled")


def create_registry() -> dict:
    return {}


def register_agent(
    registry: dict,
    thread: dict,
    *,
    role: str,
    parent_id: str | None = None,
    task_name: str | None = None,
) -> dict:
    agent_id = thread.get("id")
    if not agent_id:
        raise ValueError("Thread is missing an id.")
    if agent_id in registry:
        raise ValueError(f"Agent already registered: {agent_id}")
    if parent_id is not None and parent_id not in registry:
        raise ValueError(f"Parent agent not found: {parent_id}")

    agent = {
        "agent_id": agent_id,
        "parent_id": parent_id,
        "role": role,
        "task_name": task_name,
        "status": "pending",
        "thread": thread,
        "task_handle": None,
        "result": None,
        "error": None,
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "delivered": False,
    }
    registry[agent_id] = agent
    return agent


def get_agent(registry: dict, agent_id: str) -> dict:
    try:
        return registry[agent_id]
    except KeyError as exc:
        raise KeyError(f"Agent not found: {agent_id}") from exc


def update_agent_status(
    registry: dict,
    agent_id: str,
    status: str,
    *,
    result: str | None = None,
    error: str | None = None,
    task_handle=None,
) -> dict:
    if status not in AGENT_STATUSES:
        allowed = ", ".join(AGENT_STATUSES)
        raise ValueError(f"Invalid agent status '{status}'. Use: {allowed}.")

    agent = get_agent(registry, agent_id)
    agent["status"] = status
    if result is not None:
        agent["result"] = result
    if error is not None:
        agent["error"] = error
    if task_handle is not None:
        agent["task_handle"] = task_handle
    return agent


def list_children(registry: dict, parent_id: str) -> list[dict]:
    return [agent for agent in registry.values() if agent.get("parent_id") == parent_id]

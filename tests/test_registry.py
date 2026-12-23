import pytest

from harness.agent import create_thread
from harness.registry import (
    create_registry,
    get_agent,
    list_children,
    register_agent,
    update_agent_status,
)


def test_register_agent_reuses_thread_id_and_keeps_thread_state() -> None:
    registry = create_registry()
    thread = create_thread("main instructions")
    thread["history"].append({"role": "user", "content": "start"})
    thread["plan"].append({"step": "Read inputs", "status": "pending"})

    agent = register_agent(registry, thread, role="main")

    assert agent["agent_id"] == thread["id"]
    assert agent["parent_id"] is None
    assert agent["role"] == "main"
    assert agent["status"] == "pending"
    assert agent["thread"] is thread
    assert agent["thread"]["history"][0]["content"] == "start"
    assert agent["thread"]["plan"][0]["step"] == "Read inputs"
    assert agent["task_handle"] is None
    assert agent["result"] is None
    assert agent["error"] is None


def test_get_agent_and_update_status() -> None:
    registry = create_registry()
    thread = create_thread("main instructions")
    agent = register_agent(registry, thread, role="main")

    update_agent_status(registry, agent["agent_id"], "running")
    update_agent_status(registry, agent["agent_id"], "completed", result="done")

    stored = get_agent(registry, agent["agent_id"])
    assert stored["status"] == "completed"
    assert stored["result"] == "done"


def test_list_children_returns_direct_children_only() -> None:
    registry = create_registry()
    parent = register_agent(registry, create_thread("parent"), role="main")
    child = register_agent(
        registry,
        create_thread("child"),
        role="researcher",
        parent_id=parent["agent_id"],
    )
    register_agent(
        registry,
        create_thread("grandchild"),
        role="writer",
        parent_id=child["agent_id"],
    )

    children = list_children(registry, parent["agent_id"])

    assert [item["agent_id"] for item in children] == [child["agent_id"]]


def test_register_agent_rejects_duplicate_thread_id() -> None:
    registry = create_registry()
    thread = create_thread("main instructions")
    register_agent(registry, thread, role="main")

    with pytest.raises(ValueError, match="already registered"):
        register_agent(registry, thread, role="main")


def test_update_agent_status_rejects_unknown_status() -> None:
    registry = create_registry()
    agent = register_agent(registry, create_thread("main"), role="main")

    with pytest.raises(ValueError, match="Invalid agent status"):
        update_agent_status(registry, agent["agent_id"], "paused")


def test_get_agent_raises_for_missing_id() -> None:
    with pytest.raises(KeyError, match="Agent not found"):
        get_agent(create_registry(), "missing")

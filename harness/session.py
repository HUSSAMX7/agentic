"""Conversation context and per-turn runtime lifecycle."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import uuid4

from harness.agent import create_thread, run_task
from harness.registry import create_registry, get_agent, register_agent, update_agent_status
from harness.spawn import collect_undelivered_children, shutdown_agents, total_usage
from harness.store import finish_turn, list_completed_turns, start_turn
from harness.tools import tools_for_role
from harness.tracing import tracing_session


def build_model_context(completed_turns: list[dict]) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for turn in completed_turns:
        if turn.get("status") != "completed":
            continue
        user_message = str(turn.get("user_message") or "")
        final_response = str(turn.get("final_response") or "")
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": final_response})
    return history


def previous_context_messages(store: dict, thread_id: str) -> list[dict[str, str]]:
    return build_model_context(list_completed_turns(store, thread_id))


def start_main_turn(
    *,
    instructions: str,
    thread_id: str,
    prior_history: list[dict[str, Any]] | None = None,
) -> tuple[dict, dict, dict]:
    thread = create_thread(instructions, thread_id=thread_id)
    thread["history"] = list(prior_history or [])
    thread["plan"] = []
    thread["plan_explanation"] = None
    registry = create_registry()
    agent = register_agent(registry, thread, role="main", task_name="main")
    return thread, registry, agent


def make_on_event(runtime: dict):
    def on_event(event: dict[str, Any]) -> None:
        persist_event(runtime, event)

    return on_event


async def execute_turn(
    *,
    runtime: dict,
    request: str,
    max_steps: int,
    persist: bool = False,
) -> dict[str, Any]:
    thread = runtime["thread"]
    registry = runtime["registry"]
    agent = get_agent(registry, runtime["agent_id"])
    started = time.perf_counter()
    turn = None
    if persist:
        if runtime.get("turn_id"):
            turn = {"turn_id": runtime["turn_id"]}
        else:
            turn = start_turn(runtime["store"], runtime["conversation_id"], request)
            runtime["turn_id"] = turn["turn_id"]
        runtime["on_event"] = make_on_event(runtime)
        runtime["on_event_factory"] = make_on_event
    elif not runtime.get("turn_id"):
        runtime["turn_id"] = str(uuid4())

    tracing_metadata = {
        "thread_id": runtime.get("conversation_id") or thread["id"],
        "turn_id": runtime.get("turn_id") or "",
        "model": runtime.get("model"),
        "reasoning_effort": runtime["settings"].get("reasoning_effort") or "default",
        "agent_role": "main",
    }
    with tracing_session(metadata=tracing_metadata, tags=["agentic-harness"]):
        return await _execute_started_turn(
            runtime=runtime,
            request=request,
            max_steps=max_steps,
            persist=persist,
            turn=turn,
            agent=agent,
            started=started,
        )


async def _execute_started_turn(
    *,
    runtime: dict,
    request: str,
    max_steps: int,
    persist: bool,
    turn: dict | None,
    agent: dict,
    started: float,
) -> dict[str, Any]:
    thread = runtime["thread"]
    registry = runtime["registry"]
    task_handle = asyncio.create_task(
        run_task(
            thread,
            request,
            client=runtime.get("client"),
            model=runtime.get("model"),
            tools=tools_for_role("main"),
            execute_tool=runtime["execute_tool_factory"](runtime),
            execute_patch=runtime["execute_patch_factory"](runtime),
            response_fn=runtime.get("response_fn"),
            max_steps=max_steps,
            on_step=runtime["on_step_factory"](runtime),
            on_before_finish=lambda _text: collect_undelivered_children(runtime),
            reasoning_effort=runtime["settings"].get("reasoning_effort"),
            on_event=runtime.get("on_event"),
        )
    )
    update_agent_status(registry, agent["agent_id"], "running", task_handle=task_handle)
    agent["started_at"] = started
    text = ""
    steps = 0
    status = "completed"
    error = None
    try:
        text, _usages, steps = await task_handle
        update_agent_status(registry, agent["agent_id"], "completed", result=text)
    except asyncio.CancelledError:
        status = "cancelled"
        error = "cancelled"
        update_agent_status(registry, agent["agent_id"], "cancelled", error=error)
        raise
    except Exception as exc:
        status = "failed"
        error = str(exc)
        update_agent_status(registry, agent["agent_id"], "failed", error=error)
        raise
    finally:
        await shutdown_agents(registry)
        agent["finished_at"] = time.perf_counter()
        if persist and turn is not None:
            finish_turn(
                runtime["store"],
                turn["turn_id"],
                status,
                final_response=text if status == "completed" else None,
            )

    return {
        "text": text,
        "steps": steps,
        "status": status,
        "error": error,
        "turn_id": None if turn is None else turn["turn_id"],
        "elapsed": time.perf_counter() - started,
        "usage": total_usage(registry),
    }


def persist_event(runtime: dict, event: dict[str, Any]) -> None:
    store = runtime.get("store")
    turn_id = runtime.get("turn_id")
    thread_id = runtime.get("conversation_id")
    if store is None or not turn_id or not thread_id:
        return
    from harness.store import append_item

    agent = runtime["registry"][runtime["agent_id"]]
    append_item(
        store,
        turn_id=turn_id,
        thread_id=thread_id,
        agent_id=agent["agent_id"],
        parent_id=agent.get("parent_id"),
        item_type=str(event.get("kind") or "item"),
        payload=event,
    )

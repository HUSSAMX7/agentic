"""Spawn and wait for sub-agents using the existing registry and run_task loop."""

from __future__ import annotations

import asyncio
import copy
import json
import time
from typing import Any

from harness.agent import compose_instructions, create_thread, load_instructions, run_task
from harness.registry import get_agent, list_children, register_agent, update_agent_status
from harness.tools import tools_for_role

EMPTY_USAGE = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def snapshot_completed_history(thread: dict) -> list[dict[str, Any]]:
    history = thread.get("completed_history")
    if history is None:
        history = thread.get("history") or []
    return sanitize_history(copy.deepcopy(history))


def sanitize_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = copy.deepcopy(history)
    pending_calls: set[str] = set()
    for item in cleaned:
        if item.get("type") in {"function_call", "apply_patch_call"} and item.get("call_id"):
            pending_calls.add(item["call_id"])
        elif item.get("type") in {"function_call_output", "apply_patch_call_output"} and item.get(
            "call_id"
        ):
            pending_calls.discard(item["call_id"])

    if not pending_calls:
        return cleaned

    trimmed: list[dict[str, Any]] = []
    for item in cleaned:
        if item.get("type") in {"function_call", "apply_patch_call"} and item.get("call_id") in pending_calls:
            continue
        trimmed.append(item)
    return trimmed


def fork_child_history(parent_thread: dict, fork_turns: str) -> list[dict[str, Any]]:
    if fork_turns == "none":
        return []
    if fork_turns != "all":
        raise ValueError('fork_turns must be "all" or "none".')
    return snapshot_completed_history(parent_thread)


def spawn_agent(runtime: dict, arguments: dict) -> str:
    parent_id = runtime["agent_id"]
    parent = get_agent(runtime["registry"], parent_id)
    if parent.get("parent_id") is not None:
        raise ValueError("Sub-agents cannot spawn other agents.")

    task_name = str(arguments.get("task_name") or "").strip()
    message = str(arguments.get("message") or "").strip()
    fork_turns = str(arguments.get("fork_turns") or "all").strip() or "all"
    if not task_name:
        raise ValueError("task_name is required.")
    if not message:
        raise ValueError("message is required.")

    instructions = compose_instructions(
        load_instructions(runtime["settings"]["sub_agent_path"]),
    )
    child_thread = create_thread(instructions)
    child_thread["history"] = fork_child_history(parent["thread"], fork_turns)
    child_thread["plan"] = []

    child = register_agent(
        runtime["registry"],
        child_thread,
        role="sub",
        parent_id=parent_id,
        task_name=task_name,
    )
    child_runtime = {
        **runtime,
        "agent_id": child["agent_id"],
        "role": "sub",
    }
    factory = runtime.get("on_event_factory")
    if factory is not None:
        child_runtime["on_event"] = factory(child_runtime)
    persist = child_runtime.get("on_event")
    if persist is not None:
        persist(
            {
                "kind": "agent_spawned",
                "agent_id": child["agent_id"],
                "parent_id": parent_id,
                "task_name": task_name,
                "role": "sub",
            }
        )
    handle = asyncio.create_task(_run_child(child_runtime, message))
    update_agent_status(
        runtime["registry"],
        child["agent_id"],
        "running",
        task_handle=handle,
    )
    _print_agent_event(child, "spawned")
    return json.dumps(
        {
            "agent_id": child["agent_id"],
            "task_name": task_name,
            "status": "running",
        },
        ensure_ascii=False,
    )


async def wait_agent(runtime: dict, arguments: dict) -> str:
    agent_id = str(arguments.get("agent_id") or "").strip()
    if not agent_id:
        raise ValueError("agent_id is required.")

    child = get_agent(runtime["registry"], agent_id)
    if child.get("parent_id") != runtime["agent_id"]:
        raise ValueError("wait_agent can only wait for a direct child of the caller.")

    handle = child.get("task_handle")
    if child["status"] == "running" and handle is not None:
        try:
            await handle
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise

    child = get_agent(runtime["registry"], agent_id)
    if handle is not None and handle.cancelled() and child["status"] in {"pending", "running"}:
        update_agent_status(
            runtime["registry"],
            agent_id,
            "cancelled",
            error="cancelled",
        )
        child = get_agent(runtime["registry"], agent_id)
    child["delivered"] = True
    return format_agent_result(child)


async def collect_undelivered_children(runtime: dict) -> str | None:
    children = list_children(runtime["registry"], runtime["agent_id"])
    pending = [child for child in children if not child.get("delivered")]
    if not pending:
        return None

    reports = []
    for child in pending:
        handle = child.get("task_handle")
        if child["status"] == "running" and handle is not None:
            await handle
        child = get_agent(runtime["registry"], child["agent_id"])
        child["delivered"] = True
        reports.append(format_agent_result(child))

    joined = "\n\n".join(reports)
    return (
        "نتائج الوكلاء الفرعيين التي لم تُراجع بعد:\n\n"
        f"{joined}\n\n"
        "راجع هذه النتائج ثم قدّم الإجابة النهائية."
    )


async def shutdown_agents(registry: dict) -> None:
    handles = []
    for agent in registry.values():
        handle = agent.get("task_handle")
        if handle is not None and not handle.done():
            handle.cancel()
            handles.append(handle)
            if agent["status"] in {"pending", "running"}:
                update_agent_status(
                    registry,
                    agent["agent_id"],
                    "cancelled",
                    error="cancelled",
                )
    if handles:
        await asyncio.gather(*handles, return_exceptions=True)


async def _run_child(runtime: dict, message: str) -> str:
    agent = get_agent(runtime["registry"], runtime["agent_id"])
    agent["started_at"] = time.perf_counter()
    try:
        text, _usages, _steps = await run_task(
            agent["thread"],
            message,
            client=runtime.get("client"),
            model=runtime.get("model"),
            tools=tools_for_role("sub"),
            execute_tool=runtime["execute_tool_factory"](runtime),
            execute_patch=_child_patch_executor(runtime),
            response_fn=runtime.get("response_fn"),
            max_steps=int(runtime["settings"].get("sub_agent_max_steps", 16)),
            on_step=runtime["on_step_factory"](runtime),
            reasoning_effort=runtime["settings"].get("reasoning_effort"),
            on_event=runtime.get("on_event"),
        )
        update_agent_status(
            runtime["registry"],
            agent["agent_id"],
            "completed",
            result=text,
        )
        agent["finished_at"] = time.perf_counter()
        _print_agent_event(agent, "completed")
        return text
    except asyncio.CancelledError:
        update_agent_status(
            runtime["registry"],
            agent["agent_id"],
            "cancelled",
            error="cancelled",
        )
        agent["finished_at"] = time.perf_counter()
        _print_agent_event(agent, "cancelled")
        raise
    except Exception as exc:
        update_agent_status(
            runtime["registry"],
            agent["agent_id"],
            "failed",
            error=str(exc),
        )
        agent["finished_at"] = time.perf_counter()
        _print_agent_event(agent, "failed")
        return ""


def _child_patch_executor(runtime: dict):
    factory = runtime.get("execute_patch_factory")
    if factory is not None:
        return factory(runtime)

    async def execute_patch(call: dict) -> dict:
        from harness.tools import dispatch_apply_patch

        return dispatch_apply_patch(call, runtime)

    return execute_patch


def add_agent_usage(agent: dict, usages: list[dict[str, int]]) -> None:
    totals = agent.setdefault("usage", dict(EMPTY_USAGE))
    for usage in usages:
        totals["input_tokens"] += usage["input_tokens"]
        totals["output_tokens"] += usage["output_tokens"]
        totals["total_tokens"] += usage["total_tokens"]


def total_usage(registry: dict) -> dict[str, int]:
    totals = dict(EMPTY_USAGE)
    for agent in registry.values():
        usage = agent.get("usage") or EMPTY_USAGE
        totals["input_tokens"] += usage["input_tokens"]
        totals["output_tokens"] += usage["output_tokens"]
        totals["total_tokens"] += usage["total_tokens"]
    return totals


def format_agent_result(agent: dict) -> str:
    payload = {
        "agent_id": agent["agent_id"],
        "task_name": agent.get("task_name"),
        "status": agent["status"],
        "result": agent.get("result"),
        "error": agent.get("error"),
    }
    return json.dumps(payload, ensure_ascii=False)


def _print_agent_event(agent: dict, event: str) -> None:
    parent = agent.get("parent_id") or "-"
    task_name = agent.get("task_name") or "-"
    print(
        f"[agent] id={agent['agent_id']} parent={parent} "
        f"task={task_name} status={agent['status']} event={event}"
    )

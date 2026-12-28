"""Generic task helpers: instructions, in-memory history, multi-cycle execution."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from openai import AsyncOpenAI

from harness.llm import OnDelta, create_response, stream_response
from harness.tracing import traceable

StreamFn = Callable[..., Awaitable[tuple[str, dict[str, int] | None]]]
ResponseFn = Callable[..., Awaitable[dict[str, Any]]]
ToolFn = Callable[[str, str], Any]
PatchFn = Callable[[dict[str, Any]], Any]
FinishFn = Callable[[str], Awaitable[str | None]]


def load_instructions(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Instructions file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Instructions file is empty: {path}")
    return text


def compose_instructions(*parts: str) -> str:
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def build_task_request(task: str, extra_instructions: str = "") -> str:
    sections = [task.strip()]
    extra = extra_instructions.strip()
    if extra:
        sections.append("# تعليمات إضافية\n\n" + extra)
    sections.append(
        "نفّذ المهمة الآن حتى تكتمل. اقرأ الملفات اللازمة من مساحة العمل، "
        "واكتب المخرجات النهائية في outputs/."
    )
    return "\n\n".join(sections)


def create_thread(instructions: str, thread_id: str | None = None) -> dict:
    return {
        "id": thread_id or str(uuid4()),
        "instructions": instructions,
        "history": [],
        "plan": [],
        "plan_explanation": None,
    }


async def run_turn(
    thread: dict,
    user_text: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str | None = None,
    stream_fn: StreamFn | None = None,
    on_delta: OnDelta | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int] | None]:
    user_text = user_text.strip()
    if not user_text:
        raise ValueError("User input is empty.")

    thread["history"].append({"role": "user", "content": user_text})
    try:
        text, usage = await _call_model(
            thread,
            client=client,
            model=model,
            stream_fn=stream_fn,
            on_delta=on_delta,
            reasoning_effort=reasoning_effort,
        )
    except Exception:
        thread["history"].pop()
        raise

    thread["history"].append({"role": "assistant", "content": text})
    return text, usage


@traceable(name="run_task", run_type="chain")
async def run_task(
    thread: dict,
    request: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolFn | None = None,
    execute_patch: PatchFn | None = None,
    response_fn: ResponseFn | None = None,
    max_steps: int = 16,
    on_step: Callable[[int, dict[str, Any]], None] | None = None,
    on_before_finish: FinishFn | None = None,
    reasoning_effort: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, list[dict[str, int]], int]:
    request = request.strip()
    if not request:
        raise ValueError("Task request is empty.")

    thread["history"].append({"role": "user", "content": request})
    _emit_event(on_event, {"kind": "user_message", "content": request})
    usages: list[dict[str, int]] = []

    for step in range(1, max_steps + 1):
        thread["completed_history"] = copy.deepcopy(thread["history"])
        result = await _call_response(
            thread,
            client=client,
            model=model,
            tools=tools,
            response_fn=response_fn,
            reasoning_effort=reasoning_effort,
        )
        thread["history"].extend(result["output"])
        for item in result.get("output") or []:
            if isinstance(item, dict):
                _emit_event(on_event, {"kind": "model_item", "item": item, "step": step})
        if result.get("usage"):
            usages.append(result["usage"])
            _emit_event(on_event, {"kind": "usage", "usage": result["usage"], "step": step})
        if on_step is not None:
            on_step(step, result)

        actions = pending_tool_actions(result)
        if not actions:
            text = result.get("text") or ""
            if on_before_finish is not None:
                follow_up = await on_before_finish(text)
                if follow_up:
                    thread["history"].append({"role": "user", "content": follow_up})
                    _emit_event(on_event, {"kind": "user_message", "content": follow_up})
                    continue
            _emit_event(on_event, {"kind": "final_response", "content": text})
            return text, usages, step

        for call in actions:
            call_type = call.get("type")
            if call_type == "apply_patch_call":
                if execute_patch is None:
                    patch_result = {
                        "status": "failed",
                        "output": "Apply patch is not available for this agent.",
                    }
                else:
                    patch_result = execute_patch(call)
                    if inspect.isawaitable(patch_result):
                        patch_result = await patch_result
                status = "completed"
                output = ""
                if isinstance(patch_result, dict):
                    status = str(patch_result.get("status") or "failed")
                    output = str(patch_result.get("output") or "")
                else:
                    output = str(patch_result or "")
                    status = "failed" if output.lower().startswith("patch failed") else "completed"
                if status not in {"completed", "failed"}:
                    status = "failed"
                output_item = {
                    "type": "apply_patch_call_output",
                    "call_id": call.get("call_id"),
                    "status": status,
                    "output": output,
                }
                thread["history"].append(output_item)
                _emit_event(on_event, {"kind": "tool_output", "item": output_item})
                continue

            if execute_tool is None:
                raise RuntimeError("The model requested a tool, but no tool executor is configured.")
            output = execute_tool(call.get("name") or "", call.get("arguments") or "{}")
            if inspect.isawaitable(output):
                output = await output
            output_item = {
                "type": "function_call_output",
                "call_id": call.get("call_id"),
                "output": output,
            }
            thread["history"].append(output_item)
            _emit_event(on_event, {"kind": "tool_output", "item": output_item})
        thread["completed_history"] = copy.deepcopy(thread["history"])

    raise RuntimeError(f"Task did not finish within {max_steps} model calls.")


def _emit_event(
    on_event: Callable[[dict[str, Any]], None] | None,
    event: dict[str, Any],
) -> None:
    if on_event is not None:
        on_event(event)


def pending_tool_actions(result: dict[str, Any]) -> list[dict[str, Any]]:
    output = result.get("output") or []
    actions = [
        item
        for item in output
        if isinstance(item, dict) and item.get("type") in {"function_call", "apply_patch_call"}
    ]
    if actions:
        return actions
    function_calls = [
        item for item in (result.get("function_calls") or []) if isinstance(item, dict)
    ]
    patch_calls = [
        item for item in (result.get("apply_patch_calls") or []) if isinstance(item, dict)
    ]
    return [*function_calls, *patch_calls]


async def _call_model(
    thread: dict,
    *,
    client: AsyncOpenAI | None,
    model: str | None,
    stream_fn: StreamFn | None,
    on_delta: OnDelta | None,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int] | None]:
    history = list(thread["history"])
    if stream_fn is not None:
        return await stream_fn(
            instructions=thread["instructions"],
            history=history,
            on_delta=on_delta,
        )
    if client is None or not model:
        raise ValueError("A model client and model name are required.")
    return await stream_response(
        client,
        model=model,
        instructions=thread["instructions"],
        history=history,
        on_delta=on_delta,
        reasoning_effort=reasoning_effort,
    )


async def _call_response(
    thread: dict,
    *,
    client: AsyncOpenAI | None,
    model: str | None,
    tools: list[dict[str, Any]] | None,
    response_fn: ResponseFn | None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    history = list(thread["history"])
    if response_fn is not None:
        return await response_fn(
            instructions=thread["instructions"],
            history=history,
            tools=tools,
        )
    if client is None or not model:
        raise ValueError("A model client and model name are required.")
    return await create_response(
        client,
        model=model,
        instructions=thread["instructions"],
        history=history,
        tools=tools,
        reasoning_effort=reasoning_effort,
    )

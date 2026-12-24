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

StreamFn = Callable[..., Awaitable[tuple[str, dict[str, int] | None]]]
ResponseFn = Callable[..., Awaitable[dict[str, Any]]]
ToolFn = Callable[[str, str], Any]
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


def create_thread(instructions: str) -> dict:
    return {
        "id": str(uuid4()),
        "instructions": instructions,
        "history": [],
        "plan": [],
    }


async def run_turn(
    thread: dict,
    user_text: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str | None = None,
    stream_fn: StreamFn | None = None,
    on_delta: OnDelta | None = None,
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
        )
    except Exception:
        thread["history"].pop()
        raise

    thread["history"].append({"role": "assistant", "content": text})
    return text, usage


async def run_task(
    thread: dict,
    request: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: ToolFn | None = None,
    response_fn: ResponseFn | None = None,
    max_steps: int = 16,
    on_step: Callable[[int, dict[str, Any]], None] | None = None,
    on_before_finish: FinishFn | None = None,
) -> tuple[str, list[dict[str, int]], int]:
    request = request.strip()
    if not request:
        raise ValueError("Task request is empty.")

    thread["history"].append({"role": "user", "content": request})
    usages: list[dict[str, int]] = []

    for step in range(1, max_steps + 1):
        thread["completed_history"] = copy.deepcopy(thread["history"])
        result = await _call_response(
            thread,
            client=client,
            model=model,
            tools=tools,
            response_fn=response_fn,
        )
        thread["history"].extend(result["output"])
        if result.get("usage"):
            usages.append(result["usage"])
        if on_step is not None:
            on_step(step, result)

        function_calls = result.get("function_calls") or []
        if not function_calls:
            text = result.get("text") or ""
            if on_before_finish is not None:
                follow_up = await on_before_finish(text)
                if follow_up:
                    thread["history"].append({"role": "user", "content": follow_up})
                    continue
            return text, usages, step
        if execute_tool is None:
            raise RuntimeError("The model requested a tool, but no tool executor is configured.")

        for call in function_calls:
            output = execute_tool(call.get("name") or "", call.get("arguments") or "{}")
            if inspect.isawaitable(output):
                output = await output
            thread["history"].append(
                {
                    "type": "function_call_output",
                    "call_id": call.get("call_id"),
                    "output": output,
                }
            )
        thread["completed_history"] = copy.deepcopy(thread["history"])

    raise RuntimeError(f"Task did not finish within {max_steps} model calls.")


async def _call_model(
    thread: dict,
    *,
    client: AsyncOpenAI | None,
    model: str | None,
    stream_fn: StreamFn | None,
    on_delta: OnDelta | None,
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
    )


async def _call_response(
    thread: dict,
    *,
    client: AsyncOpenAI | None,
    model: str | None,
    tools: list[dict[str, Any]] | None,
    response_fn: ResponseFn | None,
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
    )

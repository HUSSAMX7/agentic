"""OpenAI Responses API helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from openai import AsyncOpenAI

from harness.tracing import wrap_client

OnDelta = Callable[[str], None]


def create_client(api_key: str) -> AsyncOpenAI:
    return wrap_client(AsyncOpenAI(api_key=api_key))


async def create_response(
    client: AsyncOpenAI,
    *,
    model: str,
    instructions: str,
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": history,
    }
    if tools:
        kwargs["tools"] = tools
    _apply_reasoning(kwargs, reasoning_effort)
    response = await client.responses.create(**kwargs)
    output_items = [_item_to_dict(item) for item in (response.output or [])]
    function_calls = [item for item in output_items if item.get("type") == "function_call"]
    apply_patch_calls = [item for item in output_items if item.get("type") == "apply_patch_call"]
    return {
        "text": response.output_text or "",
        "output": output_items,
        "function_calls": function_calls,
        "apply_patch_calls": apply_patch_calls,
        "usage": _usage_from_response(response),
    }


async def stream_response(
    client: AsyncOpenAI,
    *,
    model: str,
    instructions: str,
    history: list[dict[str, str]],
    on_delta: OnDelta | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int] | None]:
    kwargs: dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": history,
        "stream": True,
    }
    _apply_reasoning(kwargs, reasoning_effort)
    stream = await client.responses.create(**kwargs)
    return await collect_stream(stream, on_delta=on_delta)


async def collect_stream(
    stream: AsyncIterator[Any],
    *,
    on_delta: OnDelta | None = None,
) -> tuple[str, dict[str, int] | None]:
    chunks: list[str] = []
    usage: dict[str, int] | None = None

    async for event in stream:
        event_type = getattr(event, "type", None)
        if event_type == "response.output_text.delta":
            delta = event.delta or ""
            if not delta:
                continue
            chunks.append(delta)
            if on_delta is not None:
                on_delta(delta)
        elif event_type == "response.completed":
            usage = _usage_from_response(event.response)
        elif event_type in {"response.failed", "error"}:
            raise RuntimeError(_error_message(event))

    return "".join(chunks), usage


def _apply_reasoning(kwargs: dict[str, Any], reasoning_effort: str | None) -> None:
    if reasoning_effort:
        kwargs["reasoning"] = {"effort": reasoning_effort}


def _item_to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    data = {
        "type": getattr(item, "type", None),
        "id": getattr(item, "id", None),
        "call_id": getattr(item, "call_id", None),
        "name": getattr(item, "name", None),
        "arguments": getattr(item, "arguments", None),
        "operation": getattr(item, "operation", None),
        "role": getattr(item, "role", None),
        "content": getattr(item, "content", None),
        "status": getattr(item, "status", None),
    }
    return {key: value for key, value in data.items() if value is not None}


def _usage_from_response(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return {
        "input_tokens": int(usage.input_tokens),
        "output_tokens": int(usage.output_tokens),
        "total_tokens": int(usage.total_tokens),
    }


def _error_message(event: Any) -> str:
    error = getattr(event, "error", None) or getattr(event, "response", None)
    if error is None:
        return f"Model stream failed: {getattr(event, 'type', 'unknown error')}"
    message = getattr(error, "message", None)
    if message:
        return str(message)
    nested = getattr(error, "error", None)
    nested_message = getattr(nested, "message", None)
    if nested_message:
        return str(nested_message)
    return str(error)

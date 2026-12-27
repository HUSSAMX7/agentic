"""Optional LangSmith tracing for the local harness."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
_MAX_TRACE_CHARS = 4000


def tracing_enabled() -> bool:
    flag = os.getenv("LANGSMITH_TRACING", "").strip().lower()
    return (
        flag in {"1", "true", "yes", "on"}
        and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
        and bool(os.getenv("LANGSMITH_AGENT_ID", "").strip())
        and bool(os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "").strip())
    )


def tracing_status() -> str:
    if tracing_enabled():
        agent_id = os.getenv("LANGSMITH_AGENT_ID", "").strip()
        environment = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "").strip()
        endpoint = os.getenv("LANGSMITH_ENDPOINT", "").strip() or "https://api.smith.langchain.com"
        return f"enabled agent={agent_id} env={environment} endpoint={endpoint}"
    missing = [
        name
        for name in (
            "LANGSMITH_TRACING",
            "LANGSMITH_API_KEY",
            "LANGSMITH_AGENT_ID",
            "LANGSMITH_AGENT_ENVIRONMENT",
        )
        if not os.getenv(name, "").strip()
        or (
            name == "LANGSMITH_TRACING"
            and os.getenv(name, "").strip().lower() not in {"1", "true", "yes", "on"}
        )
    ]
    if missing:
        return "off (" + ", ".join(missing) + ")"
    return "off"


def wrap_client(client: Any) -> Any:
    if not tracing_enabled():
        return client
    from langsmith.wrappers import wrap_openai

    return wrap_openai(client)


def traceable(*, name: str, run_type: str = "chain") -> Callable[[F], F]:
    def decorator(func: F) -> F:
        traced: Callable[..., Any] | None = None

        def _traced() -> Callable[..., Any]:
            nonlocal traced
            if traced is None:
                from langsmith import traceable as ls_traceable

                traced = ls_traceable(name=name, run_type=run_type, process_inputs=_safe_inputs)(func)
            return traced

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not tracing_enabled():
                    return await func(*args, **kwargs)
                return await _traced()(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if not tracing_enabled():
                return func(*args, **kwargs)
            return _traced()(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def tracing_session(
    *,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Iterator[None]:
    if not tracing_enabled():
        yield
        return

    import langsmith as ls
    from langsmith import tracing_context

    address = ls.agent_address(
        os.environ["LANGSMITH_AGENT_ID"].strip(),
        os.environ["LANGSMITH_AGENT_ENVIRONMENT"].strip(),
    )
    with tracing_context(
        enabled=True,
        address=address,
        metadata=metadata,
        tags=tags,
    ):
        try:
            yield
        finally:
            flush_traces()


def flush_traces() -> None:
    if not tracing_enabled():
        return
    try:
        from langsmith import Client

        Client().flush()
    except Exception:
        return


def _safe_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in inputs.items():
        if key in {"client", "response_fn", "execute_tool", "execute_patch", "on_step", "on_before_finish", "runtime"}:
            continue
        cleaned[key] = _truncate(value)
    return cleaned


def _truncate(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) <= _MAX_TRACE_CHARS:
            return value
        return value[:_MAX_TRACE_CHARS] + "...[truncated]"
    if isinstance(value, dict):
        return {str(key): _truncate(item) for key, item in list(value.items())[:40]}
    if isinstance(value, (list, tuple)):
        items = [_truncate(item) for item in list(value)[:40]]
        if len(value) > 40:
            items.append("...[truncated]")
        return items
    return value

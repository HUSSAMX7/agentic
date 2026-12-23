from pathlib import Path

import pytest

from harness.agent import (
    build_task_request,
    compose_instructions,
    create_thread,
    load_instructions,
    run_task,
    run_turn,
)
from harness.llm import collect_stream


class FakeEvent:
    def __init__(self, type: str, **kwargs):
        self.type = type
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeUsage:
    def __init__(self, input_tokens: int, output_tokens: int, total_tokens: int):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens


class FakeResponse:
    def __init__(self, usage: FakeUsage | None):
        self.usage = usage


async def _aiter(events):
    for event in events:
        yield event


def test_load_instructions_reads_markdown(tmp_path: Path) -> None:
    path = tmp_path / "main_agent.md"
    path.write_text("# Role\nPresales agent\n", encoding="utf-8")

    assert load_instructions(path) == "# Role\nPresales agent"


def test_load_instructions_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_instructions(tmp_path / "missing.md")


def test_build_task_request_includes_optional_extra_instructions() -> None:
    request = build_task_request("Analyze the RFP.", "Focus on SLA.")

    assert "Analyze the RFP." in request
    assert "Focus on SLA." in request
    assert "outputs/" in request


def test_compose_instructions_joins_non_empty_parts() -> None:
    text = compose_instructions("agent", "", "runtime")
    assert text == "agent\n\nruntime"


@pytest.mark.asyncio
async def test_collect_stream_joins_deltas_and_reads_usage() -> None:
    deltas: list[str] = []
    events = [
        FakeEvent("response.output_text.delta", delta="Hello"),
        FakeEvent("response.output_text.delta", delta=" world"),
        FakeEvent(
            "response.completed",
            response=FakeResponse(FakeUsage(11, 4, 15)),
        ),
    ]

    text, usage = await collect_stream(_aiter(events), on_delta=deltas.append)

    assert text == "Hello world"
    assert deltas == ["Hello", " world"]
    assert usage == {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15}


@pytest.mark.asyncio
async def test_run_turn_sends_instructions_and_full_history() -> None:
    thread = create_thread("system prompt")
    calls: list[dict] = []

    async def fake_stream(*, instructions, history, on_delta):
        calls.append({"instructions": instructions, "history": list(history)})
        if on_delta:
            on_delta("ok")
        return "ok", {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}

    first_text, _ = await run_turn(thread, "first", stream_fn=fake_stream)
    second_text, _ = await run_turn(thread, "second", stream_fn=fake_stream)

    assert first_text == "ok"
    assert second_text == "ok"
    assert calls[0]["instructions"] == "system prompt"
    assert calls[0]["history"] == [{"role": "user", "content": "first"}]
    assert calls[1]["history"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"},
    ]
    assert thread["history"][-1] == {"role": "assistant", "content": "ok"}


@pytest.mark.asyncio
async def test_run_turn_rolls_back_user_message_on_failure() -> None:
    thread = create_thread("system prompt")

    async def failing_stream(**_kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await run_turn(thread, "hello", stream_fn=failing_stream)

    assert thread["history"] == []


@pytest.mark.asyncio
async def test_run_task_continues_until_the_model_stops_calling_tools() -> None:
    thread = create_thread("system prompt")
    calls: list[dict] = []

    async def fake_response(*, instructions, history, tools):
        calls.append({"instructions": instructions, "history": list(history), "tools": tools})
        if len(calls) == 1:
            return {
                "text": "",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "list_files",
                        "arguments": "{}",
                    }
                ],
                "function_calls": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "list_files",
                        "arguments": "{}",
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            }
        return {
            "text": "done",
            "output": [{"type": "message", "role": "assistant", "content": "done"}],
            "function_calls": [],
            "usage": {"input_tokens": 8, "output_tokens": 1, "total_tokens": 9},
        }

    executed: list[str] = []

    def execute_tool(name: str, arguments: str) -> str:
        executed.append(name)
        return "inputs/rfp.pdf"

    text, usages, steps = await run_task(
        thread,
        "Analyze the files.",
        tools=[{"type": "function", "name": "list_files"}],
        execute_tool=execute_tool,
        response_fn=fake_response,
    )

    assert text == "done"
    assert steps == 2
    assert executed == ["list_files"]
    assert len(usages) == 2
    assert calls[1]["history"][-1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "inputs/rfp.pdf",
    }

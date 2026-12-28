import asyncio
from pathlib import Path

import pytest

from harness.session import build_model_context, execute_turn, previous_context_messages, start_main_turn
from harness.store import (
    close_store,
    create_conversation,
    finish_turn,
    list_items,
    open_store,
    start_turn,
)
from harness.tools import dispatch_apply_patch, dispatch_tool


def _workspace(tmp_path: Path) -> dict:
    root = tmp_path / "workspace"
    inputs = root / "inputs"
    work = root / "work"
    outputs = root / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)
    return {
        "root": root,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": [],
    }


def _runtime(tmp_path: Path, response_fn, store=None, conversation_id: str | None = None) -> dict:
    thread, registry, agent = start_main_turn(
        instructions="main instructions",
        thread_id=conversation_id or "thread-main",
        prior_history=[],
    )
    runtime = {
        "registry": registry,
        "agent_id": agent["agent_id"],
        "role": "main",
        "thread": thread,
        "workspace": _workspace(tmp_path),
        "settings": {
            "parse_cache_dir": tmp_path / "cache",
            "sub_agent_path": Path("prompts/sub_agent.md"),
            "sub_agent_max_steps": 8,
            "reasoning_effort": None,
        },
        "client": None,
        "model": "gpt-test",
        "response_fn": response_fn,
        "store": store,
        "conversation_id": conversation_id,
    }

    def execute_tool_factory(current: dict):
        async def execute(name: str, arguments: str) -> str:
            return await dispatch_tool(name, arguments, current)

        return execute

    def execute_patch_factory(current: dict):
        async def execute_patch(call: dict) -> dict:
            return dispatch_apply_patch(call, current)

        return execute_patch

    def on_step_factory(_current: dict):
        def on_step(_step: int, _result: dict) -> None:
            return None

        return on_step

    runtime["execute_tool_factory"] = execute_tool_factory
    runtime["execute_patch_factory"] = execute_patch_factory
    runtime["on_step_factory"] = on_step_factory
    return runtime


def test_build_model_context_keeps_completed_exchanges_only() -> None:
    history = build_model_context(
        [
            {
                "status": "completed",
                "user_message": "أنشئ المستند",
                "final_response": "تم الإنشاء",
            },
            {
                "status": "failed",
                "user_message": "طلب فاشل",
                "final_response": None,
            },
            {
                "status": "completed",
                "user_message": "عدّل الفقرة",
                "final_response": "تم التعديل",
            },
        ]
    )

    assert history == [
        {"role": "user", "content": "أنشئ المستند"},
        {"role": "assistant", "content": "تم الإنشاء"},
        {"role": "user", "content": "عدّل الفقرة"},
        {"role": "assistant", "content": "تم التعديل"},
    ]


def test_start_main_turn_resets_plan_and_registry() -> None:
    first_thread, first_registry, first_agent = start_main_turn(
        instructions="تعليمات",
        thread_id="thread-1",
        prior_history=[{"role": "user", "content": "سابق"}],
    )
    first_thread["plan"] = [{"step": "old", "status": "completed"}]
    first_thread["plan_explanation"] = "قديم"
    second_thread, second_registry, second_agent = start_main_turn(
        instructions="تعليمات",
        thread_id="thread-1",
        prior_history=[{"role": "user", "content": "سابق"}],
    )

    assert first_agent["agent_id"] == "thread-1"
    assert second_agent["agent_id"] == "thread-1"
    assert second_thread["plan"] == []
    assert second_thread["plan_explanation"] is None
    assert second_thread["history"] == [{"role": "user", "content": "سابق"}]
    assert first_registry is not second_registry
    assert list(second_registry) == ["thread-1"]


@pytest.mark.asyncio
async def test_next_turn_excludes_tools_but_current_turn_keeps_them(tmp_path: Path) -> None:
    seen: list[list[dict]] = []

    async def fake_response(*, instructions, history, tools):
        seen.append(list(history))
        if any(item.get("type") == "function_call_output" for item in history):
            return {
                "text": "done",
                "output": [{"type": "message", "role": "assistant", "content": "done"}],
                "function_calls": [],
            }
        if history and history[-1].get("role") == "user" and history[-1].get("content") == "second":
            return {
                "text": "second-done",
                "output": [{"type": "message", "role": "assistant", "content": "second-done"}],
                "function_calls": [],
            }
        return {
            "text": "",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_list",
                    "name": "list_files",
                    "arguments": "{}",
                }
            ],
            "function_calls": [
                {
                    "type": "function_call",
                    "call_id": "call_list",
                    "name": "list_files",
                    "arguments": "{}",
                }
            ],
        }

    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path=str(tmp_path / "workspace"), title="chat")
    first = _runtime(tmp_path, fake_response, store, conversation["thread_id"])
    first["thread"]["history"] = previous_context_messages(store, conversation["thread_id"])
    await execute_turn(runtime=first, request="first", max_steps=4, persist=True)

    second = _runtime(tmp_path, fake_response, store, conversation["thread_id"])
    second["thread"]["history"] = previous_context_messages(store, conversation["thread_id"])
    await execute_turn(runtime=second, request="second", max_steps=4, persist=True)
    items = list_items(store, first_turn_id(store, conversation["thread_id"]))
    close_store(store)

    assert any(item.get("type") == "function_call_output" for item in seen[1])
    assert seen[2] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "second"},
    ]
    assert seen[2].count({"role": "user", "content": "second"}) == 1
    assert any(item["item_type"] == "tool_output" for item in items)


def first_turn_id(store, thread_id: str) -> str:
    from harness.store import list_turns

    return list_turns(store, thread_id)[0]["turn_id"]


@pytest.mark.asyncio
async def test_cancelled_turn_is_saved_and_excluded_from_next_context(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        raise asyncio.CancelledError()

    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path=str(tmp_path / "workspace"), title="chat")
    runtime = _runtime(tmp_path, fake_response, store, conversation["thread_id"])
    with pytest.raises(asyncio.CancelledError):
        await execute_turn(runtime=runtime, request="cancel please", max_steps=2, persist=True)

    context = previous_context_messages(store, conversation["thread_id"])
    from harness.store import list_turns

    turns = list_turns(store, conversation["thread_id"])
    close_store(store)

    assert context == []
    assert turns[0]["status"] == "cancelled"
    assert turns[0]["user_message"] == "cancel please"


@pytest.mark.asyncio
async def test_batch_turn_runs_without_persistence(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        return {
            "text": "batch-done",
            "output": [{"type": "message", "role": "assistant", "content": "batch-done"}],
            "function_calls": [],
        }

    runtime = _runtime(tmp_path, fake_response)
    result = await execute_turn(runtime=runtime, request="one task", max_steps=2, persist=False)

    assert result["text"] == "batch-done"
    assert result["status"] == "completed"
    assert result["turn_id"] is None
    assert runtime["turn_id"]


@pytest.mark.asyncio
async def test_failed_turn_is_saved_and_excluded_from_next_context(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        raise RuntimeError("model exploded")

    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path=str(tmp_path / "workspace"), title="chat")
    runtime = _runtime(tmp_path, fake_response, store, conversation["thread_id"])
    with pytest.raises(RuntimeError, match="model exploded"):
        await execute_turn(runtime=runtime, request="fail please", max_steps=2, persist=True)

    context = previous_context_messages(store, conversation["thread_id"])
    from harness.store import list_turns

    turns = list_turns(store, conversation["thread_id"])
    close_store(store)

    assert context == []
    assert turns[0]["status"] == "failed"
    assert turns[0]["user_message"] == "fail please"


@pytest.mark.asyncio
async def test_sub_agent_history_is_persisted_but_not_replayed(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        if "وكيل فرعي" in instructions:
            return {
                "text": "child-done",
                "output": [{"type": "message", "role": "assistant", "content": "child-done"}],
                "function_calls": [],
            }
        if not any(item.get("name") == "spawn_agent" for item in history if isinstance(item, dict)):
            return {
                "text": "",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "spawn_1",
                        "name": "spawn_agent",
                        "arguments": '{"task_name":"scan","message":"اقرأ","fork_turns":"none"}',
                    }
                ],
                "function_calls": [
                    {
                        "type": "function_call",
                        "call_id": "spawn_1",
                        "name": "spawn_agent",
                        "arguments": '{"task_name":"scan","message":"اقرأ","fork_turns":"none"}',
                    }
                ],
            }
        return {
            "text": "parent-done",
            "output": [{"type": "message", "role": "assistant", "content": "parent-done"}],
            "function_calls": [],
        }

    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path=str(tmp_path / "workspace"), title="chat")
    runtime = _runtime(tmp_path, fake_response, store, conversation["thread_id"])
    await execute_turn(runtime=runtime, request="delegate", max_steps=6, persist=True)
    context = previous_context_messages(store, conversation["thread_id"])
    from harness.store import list_turns

    items = list_items(store, list_turns(store, conversation["thread_id"])[0]["turn_id"])
    close_store(store)

    assert context == [
        {"role": "user", "content": "delegate"},
        {"role": "assistant", "content": "parent-done"},
    ]
    assert any(item["parent_id"] == conversation["thread_id"] for item in items)
    assert all(item.get("content") != "child-done" for item in context)

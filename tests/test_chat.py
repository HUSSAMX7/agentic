from pathlib import Path

import pytest

from harness.chat import run_chat
from harness.cli import _make_runtime, _parse_args
from harness.session import previous_context_messages
from harness.store import close_store, create_conversation, finish_turn, list_conversations, open_store, start_turn


@pytest.mark.asyncio
async def test_chat_creates_conversation_from_first_message(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    store = open_store(settings["sessions_db"])
    inputs = iter(["N", "أنشئ ملاحظة قصيرة", "/exit"])
    outputs: list[str] = []

    async def fake_response(*, instructions, history, tools):
        return {
            "text": "تم إنشاء الملاحظة",
            "output": [{"type": "message", "role": "assistant", "content": "تم إنشاء الملاحظة"}],
            "function_calls": [],
        }

    monkeypatch.setattr("harness.session.tools_for_role", lambda _role: [])
    await run_chat(
        settings=settings,
        store=store,
        client=None,
        make_runtime=lambda **kwargs: _runtime_with_mock(kwargs, fake_response),
        max_steps=4,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    conversations = list_conversations(store)
    close_store(store)

    assert conversations[0]["title"] == "أنشئ ملاحظة قصيرة"
    assert any("تم إنشاء الملاحظة" in line for line in outputs)
    assert any(line.startswith("Turn:") or line.startswith("Thread:") for line in outputs)


@pytest.mark.asyncio
async def test_opening_conversation_does_not_call_the_model(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = open_store(settings["sessions_db"])
    conversation = create_conversation(
        store,
        workspace_path=str(settings["workspace_dir"]),
        title="محادثة محفوظة",
    )
    turn = start_turn(store, conversation["thread_id"], "الرسالة السابقة")
    finish_turn(store, turn["turn_id"], "completed", final_response="الرد السابق")
    calls = {"count": 0}
    inputs = iter(["1", "/exit"])
    outputs: list[str] = []

    async def fake_response(**_kwargs):
        calls["count"] += 1
        return {"text": "nope", "output": [], "function_calls": []}

    await run_chat(
        settings=settings,
        store=store,
        client=None,
        make_runtime=lambda **kwargs: _runtime_with_mock(kwargs, fake_response),
        max_steps=4,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    close_store(store)

    assert calls["count"] == 0
    assert "الرسالة السابقة" in outputs
    assert "الرد السابق" in outputs


@pytest.mark.asyncio
async def test_chat_commands_are_not_sent_to_the_model(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = open_store(settings["sessions_db"])
    calls = {"count": 0}
    inputs = iter(["N", "/sessions", "Q"])
    outputs: list[str] = []

    async def fake_response(**_kwargs):
        calls["count"] += 1
        return {"text": "nope", "output": [], "function_calls": []}

    await run_chat(
        settings=settings,
        store=store,
        client=None,
        make_runtime=lambda **kwargs: _runtime_with_mock(kwargs, fake_response),
        max_steps=4,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    close_store(store)

    assert calls["count"] == 0
    assert outputs.count("Welcome back") == 2


@pytest.mark.asyncio
async def test_resume_edit_uses_current_file_and_apply_patch(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    workspace = Path(settings["workspace_dir"])
    document = workspace / "outputs" / "note.md"
    created = "فقرة أولى\n\nفقرة مطلوبة\n\nفقرة أخيرة"
    seen: list[list[dict]] = []

    async def fake_response(*, instructions, history, tools):
        seen.append(list(history))
        last_user = next(
            (item.get("content") for item in reversed(history) if item.get("role") == "user"),
            "",
        )
        if last_user == "أنشئ المستند":
            if any(item.get("type") == "apply_patch_call_output" for item in history):
                return {
                    "text": "تم إنشاء المستند",
                    "output": [{"type": "message", "role": "assistant", "content": "تم إنشاء المستند"}],
                    "function_calls": [],
                }
            patch_call = {
                "type": "apply_patch_call",
                "call_id": "create_1",
                "operation": {
                    "type": "create_file",
                    "path": "outputs/note.md",
                    "diff": "+فقرة أولى\n+\n+فقرة مطلوبة\n+\n+فقرة أخيرة\n",
                },
            }
            return {
                "text": "",
                "output": [patch_call],
                "function_calls": [],
                "apply_patch_calls": [patch_call],
            }
        if any(item.get("type") == "apply_patch_call_output" for item in history):
            return {
                "text": "تم تعديل الفقرة",
                "output": [{"type": "message", "role": "assistant", "content": "تم تعديل الفقرة"}],
                "function_calls": [],
            }
        if any(item.get("type") == "function_call_output" for item in history):
            patch_call = {
                "type": "apply_patch_call",
                "call_id": "patch_1",
                "operation": {
                    "type": "update_file",
                    "path": "outputs/note.md",
                    "diff": "@@\n فقرة أولى\n \n-فقرة مطلوبة\n+فقرة معدلة\n \n فقرة أخيرة\n",
                },
            }
            return {
                "text": "",
                "output": [patch_call],
                "function_calls": [],
                "apply_patch_calls": [patch_call],
            }
        return {
            "text": "",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "read_1",
                    "name": "read_file",
                    "arguments": '{"path":"outputs/note.md"}',
                }
            ],
            "function_calls": [
                {
                    "type": "function_call",
                    "call_id": "read_1",
                    "name": "read_file",
                    "arguments": '{"path":"outputs/note.md"}',
                }
            ],
        }

    store = open_store(settings["sessions_db"])
    first_inputs = iter(["N", "أنشئ المستند", "/exit"])
    first_outputs: list[str] = []
    await run_chat(
        settings=settings,
        store=store,
        client=None,
        make_runtime=lambda **kwargs: _runtime_with_mock(kwargs, fake_response),
        max_steps=6,
        input_fn=lambda _prompt: next(first_inputs),
        output_fn=first_outputs.append,
    )
    conversations = list_conversations(store)
    close_store(store)

    assert document.read_text(encoding="utf-8") == created
    document.write_text(created + "\nملاحظة خارجية\n", encoding="utf-8")

    reopened = open_store(settings["sessions_db"])
    second_seen_start = len(seen)
    second_inputs = iter(["1", "عدّل الفقرة المطلوبة فقط", "/exit"])
    second_outputs: list[str] = []
    await run_chat(
        settings=settings,
        store=reopened,
        client=None,
        make_runtime=lambda **kwargs: _runtime_with_mock(kwargs, fake_response),
        max_steps=6,
        input_fn=lambda _prompt: next(second_inputs),
        output_fn=second_outputs.append,
    )
    context = previous_context_messages(reopened, conversations[0]["thread_id"])
    close_store(reopened)

    text = document.read_text(encoding="utf-8")
    second_context = seen[second_seen_start]
    assert "فقرة معدلة" in text
    assert "فقرة أولى" in text
    assert "فقرة أخيرة" in text
    assert "ملاحظة خارجية" in text
    assert "فقرة مطلوبة" not in text
    assert second_context[0] == {"role": "user", "content": "أنشئ المستند"}
    assert second_context[1] == {"role": "assistant", "content": "تم إنشاء المستند"}
    assert second_context[2] == {"role": "user", "content": "عدّل الفقرة المطلوبة فقط"}
    assert all(item.get("type") != "function_call" for item in second_context)
    assert any(item.get("type") == "function_call_output" for item in seen[second_seen_start + 1])
    assert context[-1] == {"role": "assistant", "content": "تم تعديل الفقرة"}
    assert document.is_file()
    assert any("تم إنشاء المستند" in line for line in first_outputs)
    assert any("تم تعديل الفقرة" in line for line in second_outputs)


def test_batch_cli_still_defaults_to_task_mode(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["harness"])
    args = _parse_args()
    assert args.chat is False
    monkeypatch.setattr("sys.argv", ["harness", "--chat"])
    chat_args = _parse_args()
    assert chat_args.chat is True


def _settings(tmp_path: Path) -> dict:
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)
    (workspace / "work").mkdir()
    (workspace / "outputs").mkdir()
    return {
        "instructions_path": Path("prompts/main_agent.md"),
        "chat_runtime_path": Path("prompts/runtime_chat.md"),
        "runtime_path": Path("prompts/runtime.md"),
        "sub_agent_path": Path("prompts/sub_agent.md"),
        "workspace_dir": workspace,
        "sessions_db": tmp_path / "sessions" / "harness.db",
        "parse_cache_dir": tmp_path / "cache",
        "document_paths": [],
        "model": "gpt-test",
        "max_steps": 8,
        "sub_agent_max_steps": 8,
        "reasoning_effort": None,
        "api_key": "test",
        "llama_parse_api_key": "llx-test",
    }


def _runtime_with_mock(kwargs: dict, response_fn) -> dict:
    runtime = _make_runtime(
        registry=kwargs["registry"],
        agent=kwargs["agent"],
        thread=kwargs["thread"],
        workspace=kwargs["workspace"],
        settings=kwargs["settings"],
        client=kwargs["client"],
    )
    runtime["response_fn"] = response_fn
    return runtime

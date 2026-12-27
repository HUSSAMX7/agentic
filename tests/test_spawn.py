import asyncio
import json
from pathlib import Path

import pytest

from harness.agent import create_thread, run_task
from harness.registry import create_registry, get_agent, list_children, register_agent
from harness.spawn import (
    collect_undelivered_children,
    fork_child_history,
    shutdown_agents,
    snapshot_completed_history,
    total_usage,
    wait_agent,
)
from harness.tools import dispatch_apply_patch, dispatch_tool, tools_for_role


def _workspace(tmp_path: Path) -> dict:
    root = tmp_path / "workspace"
    inputs = root / "inputs"
    work = root / "work"
    outputs = root / "outputs"
    inputs.mkdir(parents=True)
    work.mkdir()
    outputs.mkdir()
    (inputs / "notes.md").write_text("source text", encoding="utf-8")
    return {
        "root": root,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": [inputs / "notes.md"],
    }


def _settings(tmp_path: Path, **overrides) -> dict:
    settings = {
        "parse_cache_dir": tmp_path / "cache",
        "sub_agent_path": Path("prompts/sub_agent.md"),
        "sub_agent_max_steps": 16,
        "max_steps": 8,
    }
    settings.update(overrides)
    return settings


def _final(text: str, usage: dict | None = None) -> dict:
    return {
        "text": text,
        "output": [{"type": "message", "role": "assistant", "content": text}],
        "function_calls": [],
        "usage": usage or {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    }


def _tool_call(name: str, arguments: dict, call_id: str, usage: dict | None = None) -> dict:
    payload = json.dumps(arguments, ensure_ascii=False)
    call = {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": payload,
    }
    return {
        "text": "",
        "output": [call],
        "function_calls": [call],
        "usage": usage or {"input_tokens": 2, "output_tokens": 2, "total_tokens": 4},
    }


def _runtime(tmp_path: Path, response_fn, **settings_overrides) -> dict:
    registry = create_registry()
    thread = create_thread("main instructions")
    agent = register_agent(registry, thread, role="main", task_name="main")
    runtime = {
        "registry": registry,
        "agent_id": agent["agent_id"],
        "role": "main",
        "workspace": _workspace(tmp_path),
        "settings": _settings(tmp_path, **settings_overrides),
        "client": None,
        "model": "gpt-test",
        "response_fn": response_fn,
    }

    def execute_tool_factory(current: dict):
        async def execute(name: str, arguments: str) -> str:
            return await dispatch_tool(name, arguments, current)

        return execute

    def on_step_factory(current: dict):
        def on_step(_step: int, result: dict) -> None:
            usage = result.get("usage")
            if not usage:
                return
            child = get_agent(current["registry"], current["agent_id"])
            totals = child.setdefault(
                "usage",
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            )
            totals["input_tokens"] += usage["input_tokens"]
            totals["output_tokens"] += usage["output_tokens"]
            totals["total_tokens"] += usage["total_tokens"]

        return on_step

    def execute_patch_factory(current: dict):
        async def execute_patch(call: dict) -> dict:
            return dispatch_apply_patch(call, current)

        return execute_patch

    runtime["execute_tool_factory"] = execute_tool_factory
    runtime["execute_patch_factory"] = execute_patch_factory
    runtime["on_step_factory"] = on_step_factory
    return runtime


def _is_child(instructions: str) -> bool:
    return "وكيل فرعي" in instructions


@pytest.mark.asyncio
async def test_spawn_registers_child_and_parent_continues_before_child_finishes(
    tmp_path: Path,
) -> None:
    child_started = asyncio.Event()
    release_child = asyncio.Event()
    parent_continued = asyncio.Event()
    spawned_id = {"value": ""}

    async def fake_response(*, instructions, history, tools):
        if _is_child(instructions):
            child_started.set()
            await release_child.wait()
            return _final("child-result")
        if not spawned_id["value"]:
            return _tool_call(
                "spawn_agent",
                {"task_name": "scan", "message": "Read the notes.", "fork_turns": "none"},
                "call_spawn",
            )
        if not parent_continued.is_set():
            parent_continued.set()
            return _tool_call("list_files", {}, "call_list")
        if "child-result" not in json.dumps(history, ensure_ascii=False):
            return _tool_call("wait_agent", {"agent_id": spawned_id["value"]}, "call_wait")
        return _final("parent-done")

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])

    async def execute(name: str, arguments: str) -> str:
        result = await dispatch_tool(name, arguments, runtime)
        if name == "spawn_agent":
            spawned_id["value"] = json.loads(result)["agent_id"]
        return result

    task = asyncio.create_task(
        run_task(
            parent["thread"],
            "Do the work.",
            tools=tools_for_role("main"),
            execute_tool=execute,
            response_fn=fake_response,
            on_step=runtime["on_step_factory"](runtime),
            on_before_finish=lambda _text: collect_undelivered_children(runtime),
        )
    )

    await asyncio.wait_for(child_started.wait(), timeout=1)
    await asyncio.wait_for(parent_continued.wait(), timeout=1)
    child = list_children(runtime["registry"], parent["agent_id"])[0]
    assert child["status"] == "running"
    assert child["parent_id"] == parent["agent_id"]
    assert child["task_name"] == "scan"
    release_child.set()
    text, _usages, _steps = await task
    await shutdown_agents(runtime["registry"])

    assert text == "parent-done"
    assert child["status"] == "completed"
    assert child["result"] == "child-result"


@pytest.mark.asyncio
async def test_two_children_run_concurrently(tmp_path: Path) -> None:
    running = 0
    max_running = 0
    release = asyncio.Event()
    both_started = asyncio.Event()
    spawned: list[str] = []

    async def fake_response(*, instructions, history, tools):
        nonlocal running, max_running
        if _is_child(instructions):
            running += 1
            max_running = max(max_running, running)
            if running == 2:
                both_started.set()
            await release.wait()
            running -= 1
            return _final("child-ok")
        if len(spawned) < 2:
            return _tool_call(
                "spawn_agent",
                {
                    "task_name": f"job-{len(spawned) + 1}",
                    "message": "Work independently.",
                    "fork_turns": "none",
                },
                f"call_spawn_{len(spawned) + 1}",
            )
        if not release.is_set():
            await asyncio.wait_for(both_started.wait(), timeout=2)
            release.set()
            return _final("parent-finished")
        return _final("parent-finished")

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])

    async def execute(name: str, arguments: str) -> str:
        result = await dispatch_tool(name, arguments, runtime)
        if name == "spawn_agent":
            spawned.append(json.loads(result)["agent_id"])
        return result

    text, _usages, _steps = await run_task(
        parent["thread"],
        "Do the work.",
        tools=tools_for_role("main"),
        execute_tool=execute,
        response_fn=fake_response,
        on_before_finish=lambda _text: collect_undelivered_children(runtime),
    )
    await shutdown_agents(runtime["registry"])

    assert text == "parent-finished"
    assert len(spawned) == 2
    assert max_running == 2
    assert all(get_agent(runtime["registry"], agent_id)["status"] == "completed" for agent_id in spawned)


@pytest.mark.asyncio
async def test_child_history_and_plan_are_independent(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        if _is_child(instructions):
            return _tool_call(
                "update_plan",
                {
                    "plan": [
                        {"step": "Child reads sources", "status": "in_progress"},
                        {"step": "Child returns findings", "status": "pending"},
                    ]
                },
                "child_plan",
            ) if not any(item.get("type") == "function_call" for item in history) else _final("child-plan-done")
        if not any(
            item.get("type") == "function_call" and item.get("name") == "spawn_agent"
            for item in history
        ):
            return _tool_call(
                "spawn_agent",
                {"task_name": "analyze", "message": "Analyze independently.", "fork_turns": "none"},
                "spawn_1",
            )
        return _final("parent-plan-done")

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])
    parent["thread"]["plan"] = [{"step": "Parent plan", "status": "in_progress"}]

    text, _usages, _steps = await run_task(
        parent["thread"],
        "Do the work.",
        tools=tools_for_role("main"),
        execute_tool=runtime["execute_tool_factory"](runtime),
        response_fn=fake_response,
        on_before_finish=lambda _text: collect_undelivered_children(runtime),
    )
    child = list_children(runtime["registry"], parent["agent_id"])[0]
    await shutdown_agents(runtime["registry"])

    assert text == "parent-plan-done"
    assert parent["thread"]["plan"][0]["step"] == "Parent plan"
    assert child["thread"]["plan"][0]["step"] == "Child reads sources"
    assert child["thread"]["id"] != parent["thread"]["id"]
    assert child["thread"]["history"] is not parent["thread"]["history"]
    assert child["thread"]["plan"] is not parent["thread"]["plan"]


def test_fork_turns_all_copies_completed_history_without_pending_calls() -> None:
    parent = create_thread("main")
    parent["history"] = [
        {"role": "user", "content": "start"},
        {"type": "function_call", "call_id": "c1", "name": "list_files", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        {"type": "function_call", "call_id": "c2", "name": "spawn_agent", "arguments": "{}"},
    ]
    parent["completed_history"] = parent["history"][:3]
    parent["plan"] = [{"step": "Parent", "status": "in_progress"}]

    copied = fork_child_history(parent, "all")
    empty = fork_child_history(parent, "none")

    assert copied == parent["completed_history"]
    assert copied is not parent["history"]
    assert copied[0] is not parent["completed_history"][0]
    assert all(item.get("call_id") != "c2" for item in copied)
    assert empty == []
    copied[0]["content"] = "changed"
    assert parent["completed_history"][0]["content"] == "start"


def test_sanitize_history_drops_unpaired_function_calls() -> None:
    history = [
        {"role": "user", "content": "start"},
        {"type": "function_call", "call_id": "open", "name": "spawn_agent", "arguments": "{}"},
    ]
    cleaned = snapshot_completed_history({"history": history})
    patch_cleaned = snapshot_completed_history(
        {
            "history": [
                {"role": "user", "content": "start"},
                {
                    "type": "apply_patch_call",
                    "call_id": "open_patch",
                    "operation": {"type": "update_file", "path": "work/a.md", "diff": "@@\n"},
                },
            ]
        }
    )
    assert cleaned == [{"role": "user", "content": "start"}]
    assert patch_cleaned == [{"role": "user", "content": "start"}]


@pytest.mark.asyncio
async def test_child_loop_can_manage_work_files_and_cannot_write_outputs(
    tmp_path: Path,
) -> None:
    child_steps = {"count": 0}

    async def fake_response(*, instructions, history, tools):
        if _is_child(instructions):
            child_steps["count"] += 1
            if child_steps["count"] == 1:
                patch_call = {
                    "type": "apply_patch_call",
                    "call_id": "child_create",
                    "operation": {
                        "type": "create_file",
                        "path": "work/child_loop.md",
                        "diff": "+مسودة الطفل\n",
                    },
                }
                return {
                    "text": "",
                    "output": [patch_call],
                    "function_calls": [],
                    "apply_patch_calls": [patch_call],
                }
            if child_steps["count"] == 2:
                return _tool_call(
                    "write_file",
                    {"path": "outputs/final.md", "content": "ممنوع"},
                    "child_output",
                )
            return _final("child-wrote-work")
        if not any(
            item.get("type") == "function_call" and item.get("name") == "spawn_agent"
            for item in history
        ):
            return _tool_call(
                "spawn_agent",
                {"task_name": "draft", "message": "Write a work note.", "fork_turns": "none"},
                "spawn_writer",
            )
        return _final("parent-done")

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])
    text, _usages, _steps = await run_task(
        parent["thread"],
        "Do the work.",
        tools=tools_for_role("main"),
        execute_tool=runtime["execute_tool_factory"](runtime),
        execute_patch=runtime["execute_patch_factory"](runtime),
        response_fn=fake_response,
        on_before_finish=lambda _text: collect_undelivered_children(runtime),
    )
    child = list_children(runtime["registry"], parent["agent_id"])[0]
    await shutdown_agents(runtime["registry"])

    assert text == "parent-done"
    assert child["status"] == "completed"
    assert "مسودة الطفل" in (runtime["workspace"]["work"] / "child_loop.md").read_text(encoding="utf-8")
    assert not (runtime["workspace"]["outputs"] / "final.md").exists()
    child_outputs = [
        item.get("output")
        for item in child["thread"]["history"]
        if item.get("type") == "function_call_output"
    ]
    assert any("work/" in str(output) for output in child_outputs)


@pytest.mark.asyncio
async def test_child_cannot_call_forbidden_tools(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, lambda **_kwargs: None)
    parent = get_agent(runtime["registry"], runtime["agent_id"])
    child_thread = create_thread("child")
    child = register_agent(
        runtime["registry"],
        child_thread,
        role="sub",
        parent_id=parent["agent_id"],
        task_name="read-only",
    )
    child_runtime = {**runtime, "agent_id": child["agent_id"], "role": "sub"}

    write_result = await dispatch_tool(
        "write_file",
        {"path": "work/child.md", "content": "shared draft"},
        child_runtime,
    )
    outputs_result = await dispatch_tool(
        "write_file",
        {"path": "outputs/hack.md", "content": "nope"},
        child_runtime,
    )
    spawn_result = await dispatch_tool(
        "spawn_agent",
        {"task_name": "nested", "message": "nope"},
        child_runtime,
    )

    assert "Wrote work/child.md" in write_result
    assert "work/" in outputs_result
    assert "Tool not allowed" in spawn_result
    assert (runtime["workspace"]["work"] / "child.md").read_text(encoding="utf-8") == "shared draft"
    assert not (runtime["workspace"]["outputs"] / "hack.md").exists()
    child_names = {tool.get("name") for tool in tools_for_role("sub") if tool.get("name")}
    assert child_names == {
        "update_plan",
        "list_files",
        "read_file",
        "search_files",
        "write_file",
    }
    assert {"type": "apply_patch"} in tools_for_role("main")
    assert {"type": "apply_patch"} in tools_for_role("sub")


@pytest.mark.asyncio
async def test_wait_agent_returns_result_failure_and_cancellation(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        if "fail-child" in instructions or any(
            item.get("content") == "fail please" for item in history if isinstance(item, dict)
        ):
            raise RuntimeError("child exploded")
        if any(item.get("content") == "hang please" for item in history if isinstance(item, dict)):
            await asyncio.sleep(10)
            return _final("too-late")
        return _final("waited-result")

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])

    spawn_ok = await dispatch_tool(
        "spawn_agent",
        {"task_name": "ok", "message": "succeed please", "fork_turns": "none"},
        runtime,
    )
    ok_id = json.loads(spawn_ok)["agent_id"]
    waited = json.loads(await wait_agent(runtime, {"agent_id": ok_id}))
    waited_again = json.loads(await wait_agent(runtime, {"agent_id": ok_id}))

    spawn_fail = await dispatch_tool(
        "spawn_agent",
        {"task_name": "bad", "message": "fail please", "fork_turns": "none"},
        runtime,
    )
    failed = json.loads(await wait_agent(runtime, {"agent_id": json.loads(spawn_fail)["agent_id"]}))

    spawn_hang = await dispatch_tool(
        "spawn_agent",
        {"task_name": "hang", "message": "hang please", "fork_turns": "none"},
        runtime,
    )
    hang_id = json.loads(spawn_hang)["agent_id"]
    get_agent(runtime["registry"], hang_id)["task_handle"].cancel()
    cancelled = json.loads(await wait_agent(runtime, {"agent_id": hang_id}))

    with pytest.raises(ValueError, match="direct child"):
        await wait_agent(runtime, {"agent_id": parent["agent_id"]})

    await shutdown_agents(runtime["registry"])

    assert waited["status"] == "completed"
    assert waited["result"] == "waited-result"
    assert waited_again["result"] == "waited-result"
    assert failed["status"] == "failed"
    assert "child exploded" in (failed["error"] or "")
    assert cancelled["status"] == "cancelled"


@pytest.mark.asyncio
async def test_sub_agent_step_budget(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        if _is_child(instructions):
            return _tool_call("list_files", {}, "loop")
        return _final("unused")

    runtime = _runtime(tmp_path, fake_response, sub_agent_max_steps=2)
    first = await dispatch_tool(
        "spawn_agent",
        {"task_name": "one", "message": "loop forever", "fork_turns": "none"},
        runtime,
    )
    second = await dispatch_tool(
        "spawn_agent",
        {"task_name": "two", "message": "also allowed", "fork_turns": "none"},
        runtime,
    )
    child = json.loads(await wait_agent(runtime, {"agent_id": json.loads(first)["agent_id"]}))
    second_child = json.loads(
        await wait_agent(runtime, {"agent_id": json.loads(second)["agent_id"]})
    )
    await shutdown_agents(runtime["registry"])

    assert "agent_id" in json.loads(second)
    assert child["status"] == "failed"
    assert second_child["status"] == "failed"
    assert "2 model calls" in (child["error"] or "")
    assert "2 model calls" in (second_child["error"] or "")


@pytest.mark.asyncio
async def test_shutdown_cancels_running_children(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def fake_response(*, instructions, history, tools):
        started.set()
        await asyncio.sleep(10)
        return _final("late")

    runtime = _runtime(tmp_path, fake_response)
    spawned = json.loads(
        await dispatch_tool(
            "spawn_agent",
            {"task_name": "long", "message": "keep working", "fork_turns": "none"},
            runtime,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    child = get_agent(runtime["registry"], spawned["agent_id"])
    await shutdown_agents(runtime["registry"])

    assert child["task_handle"].done()
    assert child["status"] == "cancelled"


@pytest.mark.asyncio
async def test_token_usage_is_counted_once_per_agent(tmp_path: Path) -> None:
    async def fake_response(*, instructions, history, tools):
        if _is_child(instructions):
            return _final("child", {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6})
        spawned = [
            item
            for item in history
            if isinstance(item, dict) and item.get("name") == "spawn_agent"
        ]
        waited = [
            item
            for item in history
            if isinstance(item, dict) and item.get("name") == "wait_agent"
        ]
        if not spawned:
            return _tool_call(
                "spawn_agent",
                {"task_name": "count", "message": "count tokens", "fork_turns": "none"},
                "spawn_count",
                {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9},
            )
        if not waited:
            child_id = None
            for item in history:
                if item.get("type") == "function_call_output" and "agent_id" in str(item.get("output")):
                    child_id = json.loads(item["output"])["agent_id"]
            return _tool_call(
                "wait_agent",
                {"agent_id": child_id},
                "wait_count",
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            )
        return _final("parent", {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5})

    runtime = _runtime(tmp_path, fake_response)
    parent = get_agent(runtime["registry"], runtime["agent_id"])
    await run_task(
        parent["thread"],
        "Do the work.",
        tools=tools_for_role("main"),
        execute_tool=runtime["execute_tool_factory"](runtime),
        response_fn=fake_response,
        on_step=runtime["on_step_factory"](runtime),
        on_before_finish=lambda _text: collect_undelivered_children(runtime),
    )
    child = list_children(runtime["registry"], parent["agent_id"])[0]
    await shutdown_agents(runtime["registry"])

    assert parent["usage"]["total_tokens"] == 14
    assert child["usage"]["total_tokens"] == 6
    assert total_usage(runtime["registry"])["total_tokens"] == 20
    assert parent["usage"]["total_tokens"] + child["usage"]["total_tokens"] == 20

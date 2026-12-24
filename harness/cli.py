"""One-shot task runner for the main agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from harness.agent import (
    build_task_request,
    compose_instructions,
    create_thread,
    load_instructions,
    run_task,
)
from harness.config import load_settings
from harness.llm import create_client
from harness.parse import read_document
from harness.plan import format_plan
from harness.registry import create_registry, get_agent, register_agent, update_agent_status
from harness.spawn import (
    add_agent_usage,
    collect_undelivered_children,
    shutdown_agents,
    total_usage,
)
from harness.tools import dispatch_tool, tools_for_role
from harness.workspace import prepare_workspace


def main() -> None:
    _configure_stdio()
    args = _parse_args()
    try:
        asyncio.run(run_cli(args))
    except KeyboardInterrupt:
        print("\nInterrupted.")


async def run_cli(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    settings = load_settings(task_path=args.task)
    instructions = compose_instructions(
        load_instructions(settings["instructions_path"]),
        load_instructions(settings["runtime_path"]),
    )
    task = load_instructions(settings["task_path"])
    extra = _load_extra_instructions(args)
    workspace = prepare_workspace(settings)
    _cache_input_documents(workspace, settings)

    thread = create_thread(instructions)
    registry = create_registry()
    agent = register_agent(registry, thread, role="main", task_name="main")
    client = create_client(settings["api_key"])
    request = build_task_request(task, extra)

    print("Task run started.")
    print(f"Thread: {thread['id']}")
    print(f"Agent: {agent['agent_id']} parent=- task=main status={agent['status']}")
    print(f"Model: {settings['model']}")
    print(f"Workspace: {workspace['root']}")
    print(f"Task: {settings['task_path']}")
    print(f"Max steps: {args.max_steps or settings['max_steps']}")
    print()

    runtime = {
        "registry": registry,
        "agent_id": agent["agent_id"],
        "role": "main",
        "workspace": workspace,
        "settings": settings,
        "client": client,
        "model": settings["model"],
        "execute_tool_factory": _make_execute,
        "on_step_factory": _make_on_step,
    }

    task_handle = asyncio.create_task(
        run_task(
            thread,
            request,
            client=client,
            model=settings["model"],
            tools=tools_for_role("main"),
            execute_tool=_make_execute(runtime),
            max_steps=args.max_steps or settings["max_steps"],
            on_step=_make_on_step(runtime),
            on_before_finish=lambda _text: collect_undelivered_children(runtime),
        )
    )
    update_agent_status(
        registry,
        agent["agent_id"],
        "running",
        task_handle=task_handle,
    )
    agent["started_at"] = started
    try:
        text, _usages, steps = await task_handle
        update_agent_status(registry, agent["agent_id"], "completed", result=text)
    except asyncio.CancelledError:
        update_agent_status(registry, agent["agent_id"], "cancelled", error="cancelled")
        raise
    except Exception as exc:
        update_agent_status(registry, agent["agent_id"], "failed", error=str(exc))
        raise
    finally:
        await shutdown_agents(registry)
        agent["finished_at"] = time.perf_counter()

    elapsed = time.perf_counter() - started
    totals = total_usage(registry)
    print()
    print(format_plan(thread.get("plan")))
    print()
    print(text or "(empty response)")
    print()
    print(f"Finished in {steps} model call(s).")
    _print_registry_summary(registry)
    print(
        "[tokens] total "
        f"input={totals['input_tokens']} "
        f"output={totals['output_tokens']} "
        f"total={totals['total_tokens']}"
    )
    print(f"[time] {elapsed:.1f}s")
    print(f"Outputs: {workspace['outputs']}")


def _make_execute(runtime: dict):
    async def execute(name: str, arguments: str) -> str:
        agent = get_agent(runtime["registry"], runtime["agent_id"])
        print(
            f"[tool] agent={agent['agent_id']} parent={agent.get('parent_id') or '-'} "
            f"task={agent.get('task_name') or '-'} name={name}"
        )
        result = await dispatch_tool(name, arguments, runtime)
        _print_tool_details(name, arguments, agent["thread"])
        return result

    return execute


def _make_on_step(runtime: dict):
    def on_step(step: int, result: dict) -> None:
        agent = get_agent(runtime["registry"], runtime["agent_id"])
        calls = result.get("function_calls") or []
        prefix = (
            f"[step {step}] agent={agent['agent_id']} "
            f"parent={agent.get('parent_id') or '-'} "
            f"task={agent.get('task_name') or '-'} "
            f"status={agent['status']}"
        )
        if calls:
            names = ", ".join(call.get("name") or "?" for call in calls)
            print(f"{prefix} tool calls: {names}")
        else:
            print(f"{prefix} final response")
        usage = result.get("usage")
        if usage:
            add_agent_usage(agent, [usage])
            _print_usage(usage, agent, total_usage(runtime["registry"]))

    return on_step


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the main agent on one task.")
    parser.add_argument("--task", type=Path, default=None, help="Markdown task file.")
    parser.add_argument("--extra", default="", help="Optional extra instructions.")
    parser.add_argument("--extra-file", type=Path, default=None, help="Optional extra instructions file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum model calls.")
    return parser.parse_args()


def _load_extra_instructions(args: argparse.Namespace) -> str:
    parts: list[str] = []
    if args.extra_file is not None:
        parts.append(load_instructions(args.extra_file))
    if args.extra.strip():
        parts.append(args.extra.strip())
    return "\n\n".join(parts)


def _cache_input_documents(workspace: dict, settings: dict) -> None:
    files = workspace.get("input_files") or []
    if not files:
        print("No input documents found.")
        return
    print(f"Reading {len(files)} input document(s)...")
    for path in files:
        text, cache_file, from_cache = read_document(path, settings)
        source = "cache" if from_cache else "LlamaParse"
        print(f"Read {path.name} from {source} ({len(text)} characters).")
        print(f"Saved markdown: {cache_file}")
    print()


def _print_tool_details(name: str, arguments: str, run_state: dict) -> None:
    last = run_state.get("last_tool") or {}
    if name == "update_plan" and not last.get("error"):
        print(format_plan(run_state.get("plan")))
        return
    if name in {"read_file", "write_file"}:
        path = last.get("path") or _argument_path(arguments)
        chars = last.get("chars")
        if path:
            print(f"[path] {path}")
        if chars is not None:
            label = "read" if name == "read_file" else "wrote"
            print(f"[chars] {label}={chars}")
    if last.get("error"):
        print(f"[tool-error] {last['error']}")


def _argument_path(arguments: str) -> str:
    try:
        payload = arguments if isinstance(arguments, dict) else json.loads(arguments or "{}")
    except Exception:
        return ""
    if isinstance(payload, dict):
        return str(payload.get("path") or "")
    return ""


def _print_usage(usage: dict[str, int], agent: dict, totals: dict[str, int]) -> None:
    agent_usage = agent.get("usage") or usage
    print(
        "[tokens] "
        f"agent={agent['agent_id']} "
        f"input={usage['input_tokens']} "
        f"output={usage['output_tokens']} "
        f"total={usage['total_tokens']} "
        f"| agent-total={agent_usage['total_tokens']} "
        f"| all-agents={totals['total_tokens']}"
    )


def _print_registry_summary(registry: dict) -> None:
    for agent in registry.values():
        usage = agent.get("usage") or {}
        started = agent.get("started_at")
        finished = agent.get("finished_at")
        elapsed = (finished - started) if started and finished else 0.0
        print(
            f"[agent] id={agent['agent_id']} parent={agent.get('parent_id') or '-'} "
            f"task={agent.get('task_name') or '-'} status={agent['status']} "
            f"tokens={usage.get('total_tokens', 0)} time={elapsed:.1f}s"
        )


def _configure_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


if __name__ == "__main__":
    main()

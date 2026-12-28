"""Interactive chat loop for persisted conversations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.agent import compose_instructions, load_instructions
from harness.session import execute_turn, previous_context_messages, start_main_turn
from harness.store import (
    create_conversation,
    last_completed_exchange,
    list_conversations,
    rename_conversation,
    start_turn,
    title_from_message,
)
from harness.workspace import prepare_workspace

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


async def run_chat(
    *,
    settings: dict,
    store: dict,
    client: Any,
    make_runtime: Callable[..., dict],
    max_steps: int,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    cache_inputs: Callable[[dict, dict], None] | None = None,
) -> None:
    instructions = compose_instructions(
        load_instructions(settings["instructions_path"]),
        load_instructions(settings["chat_runtime_path"]),
    )
    current: dict | None = None

    while True:
        if current is None:
            choice = _select_conversation(store, input_fn=input_fn, output_fn=output_fn)
            if choice is None:
                output_fn("Goodbye.")
                return
            current = choice
            _open_conversation(
                current,
                settings=settings,
                store=store,
                output_fn=output_fn,
                cache_inputs=cache_inputs,
            )
            if current.get("fresh"):
                output_fn("New conversation. Send the first message.")
            continue

        try:
            raw = input_fn("You > ").strip()
        except EOFError:
            output_fn("Goodbye.")
            return
        if not raw:
            continue
        command = raw.lower()
        if command == "/exit":
            output_fn("Goodbye.")
            return
        if command == "/sessions":
            current = None
            continue
        if command == "/new":
            current = {"fresh": True}
            output_fn("New conversation. Send the first message.")
            continue
        if command == "/rename":
            if current.get("fresh") or not current.get("thread_id"):
                output_fn("Start the conversation before renaming it.")
                continue
            title = input_fn("New title > ").strip()
            if not title:
                output_fn("Title was not changed.")
                continue
            renamed = rename_conversation(store, current["thread_id"], title)
            current["title"] = renamed["title"]
            output_fn(f"Renamed to: {renamed['title']}")
            continue
        if raw.startswith("/"):
            output_fn("Unknown command. Use /new, /sessions, /rename, or /exit.")
            continue

        if current.get("fresh") or not current.get("thread_id"):
            conversation = create_conversation(
                store,
                workspace_path=str(Path(settings["workspace_dir"]).resolve()),
                title=title_from_message(raw),
            )
            current = {**conversation, "fresh": False}
            _open_conversation(
                current,
                settings=settings,
                store=store,
                output_fn=output_fn,
                cache_inputs=cache_inputs,
                announce=False,
            )

        prior = previous_context_messages(store, current["thread_id"])
        thread, registry, agent = start_main_turn(
            instructions=instructions,
            thread_id=current["thread_id"],
            prior_history=prior,
        )
        workspace = _workspace_for_conversation(current, settings)
        runtime = make_runtime(
            registry=registry,
            agent=agent,
            thread=thread,
            workspace=workspace,
            settings=settings,
            client=client,
        )
        runtime["store"] = store
        runtime["conversation_id"] = current["thread_id"]
        runtime["thread"] = thread
        turn = start_turn(store, current["thread_id"], raw)
        runtime["turn_id"] = turn["turn_id"]

        output_fn("")
        output_fn(f"Thread: {current['thread_id']}")
        output_fn(f"Turn: {turn['turn_id']}")
        output_fn(f"Agent: {agent['agent_id']} parent=- task=main status={agent['status']}")
        output_fn(f"[context] previous_messages={len(prior)}")
        try:
            result = await execute_turn(
                runtime=runtime,
                request=raw,
                max_steps=max_steps,
                persist=True,
            )
        except Exception as exc:
            output_fn(f"Turn failed: {exc}")
            output_fn("The conversation is still available. You can continue or start another request.")
            continue

        output_fn("")
        output_fn(result["text"] or "(empty response)")
        output_fn("")
        output_fn(f"Turn: {result['turn_id']}")
        output_fn(f"Finished in {result['steps']} model call(s).")
        output_fn(
            "[tokens] total "
            f"input={result['usage']['input_tokens']} "
            f"output={result['usage']['output_tokens']} "
            f"total={result['usage']['total_tokens']}"
        )
        output_fn(f"[time] {result['elapsed']:.1f}s")


def _select_conversation(
    store: dict,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict | None:
    conversations = list_conversations(store)
    output_fn("Welcome back")
    output_fn("")
    output_fn("Recent conversations")
    output_fn("")
    if not conversations:
        output_fn("(none)")
        output_fn("")
    for index, item in enumerate(conversations, start=1):
        output_fn(f"[{index}] {item['title']}")
        output_fn(f"    Last updated: {_format_updated(item['updated_at'])}")
        output_fn("")
    output_fn("[N] New conversation")
    output_fn("[Q] Exit")
    output_fn("")
    while True:
        choice = input_fn("Select > ").strip()
        if choice.lower() == "q":
            return None
        if choice.lower() == "n":
            return {"fresh": True}
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(conversations):
                return conversations[index - 1]
        output_fn("Choose a conversation number, N, or Q.")


def _open_conversation(
    conversation: dict,
    *,
    settings: dict,
    store: dict,
    output_fn: OutputFn,
    cache_inputs: Callable[[dict, dict], None] | None,
    announce: bool = True,
) -> None:
    workspace = _workspace_for_conversation(conversation, settings)
    if cache_inputs is not None:
        cache_inputs(workspace, settings)
    if not announce or conversation.get("fresh") or not conversation.get("thread_id"):
        return
    output_fn(f"Conversation: {conversation['title']}")
    output_fn(f"Thread: {conversation['thread_id']}")
    output_fn(f"Workspace: {workspace['root']}")
    exchange = last_completed_exchange(store, conversation["thread_id"])
    if exchange is None:
        output_fn("No completed turns yet.")
        return
    output_fn("")
    output_fn("Last user message:")
    output_fn(exchange["user_message"])
    output_fn("")
    output_fn("Last assistant response:")
    output_fn(exchange.get("final_response") or "(empty response)")
    output_fn("")


def _workspace_for_conversation(conversation: dict, settings: dict) -> dict:
    workspace_settings = dict(settings)
    stored = conversation.get("workspace_path")
    if stored:
        workspace_settings["workspace_dir"] = Path(stored)
    return prepare_workspace(workspace_settings)


def _format_updated(value: str) -> str:
    text = (value or "").replace("T", " ")
    if text.endswith("+00:00"):
        text = text[: -len("+00:00")]
    return text[:16]

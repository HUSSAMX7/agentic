from pathlib import Path

from harness.store import (
    append_item,
    close_store,
    create_conversation,
    finish_turn,
    get_conversation,
    list_completed_turns,
    list_conversations,
    list_items,
    open_store,
    rename_conversation,
    start_turn,
    title_from_message,
)


def test_create_and_reload_conversation(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions" / "harness.db"
    store = open_store(db_path)
    created = create_conversation(store, workspace_path=str(tmp_path / "workspace"), title="أولى")
    close_store(store)

    reopened = open_store(db_path)
    loaded = get_conversation(reopened, created["thread_id"])
    close_store(reopened)

    assert loaded["thread_id"] == created["thread_id"]
    assert loaded["title"] == "أولى"
    assert loaded["workspace_path"] == str(tmp_path / "workspace")
    assert loaded["created_at"]
    assert loaded["updated_at"]


def test_conversations_are_independent_and_sorted_by_activity(tmp_path: Path) -> None:
    store = open_store(tmp_path / "harness.db")
    first = create_conversation(store, workspace_path="workspace", title="first")
    second = create_conversation(store, workspace_path="workspace", title="second")
    start_turn(store, first["thread_id"], "update first")
    listed = list_conversations(store)
    close_store(store)

    assert [item["thread_id"] for item in listed] == [first["thread_id"], second["thread_id"]]
    assert listed[0]["title"] == "first"
    assert listed[1]["title"] == "second"


def test_rename_and_title_from_first_message(tmp_path: Path) -> None:
    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path="workspace")
    renamed = rename_conversation(store, conversation["thread_id"], "عنوان جديد")
    close_store(store)

    assert renamed["title"] == "عنوان جديد"
    assert title_from_message("  إعداد العرض الفني لدارة الملك عبدالعزيز  ") == (
        "إعداد العرض الفني لدارة الملك عبدالعزيز"
    )


def test_turn_items_keep_order_and_agent_links(tmp_path: Path) -> None:
    store = open_store(tmp_path / "harness.db")
    conversation = create_conversation(store, workspace_path="workspace", title="chat")
    turn = start_turn(store, conversation["thread_id"], "أنشئ المستند")
    append_item(
        store,
        turn_id=turn["turn_id"],
        thread_id=conversation["thread_id"],
        agent_id="main",
        parent_id=None,
        item_type="user_message",
        payload={"content": "أنشئ المستند", "client": object(), "api_key": "secret"},
    )
    append_item(
        store,
        turn_id=turn["turn_id"],
        thread_id=conversation["thread_id"],
        agent_id="child",
        parent_id="main",
        item_type="model_item",
        payload={"item": {"type": "function_call", "name": "read_file"}},
    )
    finish_turn(store, turn["turn_id"], "completed", final_response="تم")
    items = list_items(store, turn["turn_id"])
    completed = list_completed_turns(store, conversation["thread_id"])
    close_store(store)

    assert [item["seq"] for item in items] == [1, 2]
    assert items[0]["payload"]["content"] == "أنشئ المستند"
    assert "client" not in items[0]["payload"]
    assert "api_key" not in items[0]["payload"]
    assert items[1]["parent_id"] == "main"
    assert completed[0]["final_response"] == "تم"


def test_resume_keeps_existing_workspace_files(tmp_path: Path) -> None:
    from harness.workspace import prepare_workspace

    workspace = tmp_path / "workspace"
    outputs = workspace / "outputs"
    outputs.mkdir(parents=True)
    (workspace / "inputs").mkdir()
    (workspace / "work").mkdir()
    document = outputs / "note.md"
    document.write_text("محتوى محفوظ\n", encoding="utf-8")

    store = open_store(tmp_path / "sessions" / "harness.db")
    conversation = create_conversation(store, workspace_path=str(workspace), title="chat")
    close_store(store)

    reopened = open_store(tmp_path / "sessions" / "harness.db")
    loaded = get_conversation(reopened, conversation["thread_id"])
    close_store(reopened)
    prepared = prepare_workspace({"workspace_dir": loaded["workspace_path"], "document_paths": []})

    assert prepared["root"] == workspace.resolve()
    assert document.read_text(encoding="utf-8") == "محتوى محفوظ\n"


def test_stale_running_turn_becomes_interrupted(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    store = open_store(db_path)
    conversation = create_conversation(store, workspace_path="workspace", title="chat")
    turn = start_turn(store, conversation["thread_id"], "hello")
    close_store(store)

    reopened = open_store(db_path)
    loaded = list_completed_turns(reopened, conversation["thread_id"])
    from harness.store import get_turn

    interrupted = get_turn(reopened, turn["turn_id"])
    close_store(reopened)

    assert loaded == []
    assert interrupted["status"] == "interrupted"

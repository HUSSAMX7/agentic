from pathlib import Path

from harness.tools import execute_tool
from harness.workspace import prepare_workspace, resolve_workspace_path


def _workspace(tmp_path: Path) -> dict:
    workspace_dir = tmp_path / "workspace"
    inputs = workspace_dir / "inputs"
    work = workspace_dir / "work"
    outputs = workspace_dir / "outputs"
    inputs.mkdir(parents=True)
    work.mkdir()
    outputs.mkdir()
    return {
        "root": workspace_dir,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": [],
    }


def test_prepare_workspace_copies_input_documents(tmp_path: Path) -> None:
    source = tmp_path / "source" / "rfp.pdf"
    source.parent.mkdir()
    source.write_bytes(b"%PDF")
    settings = {
        "workspace_dir": tmp_path / "workspace",
        "document_paths": [source],
    }

    workspace = prepare_workspace(settings)

    copied = workspace["inputs"] / "rfp.pdf"
    assert copied.is_file()
    assert copied.read_bytes() == b"%PDF"
    assert workspace["work"].is_dir()
    assert workspace["outputs"].is_dir()


def test_workspace_tools_read_cached_text_and_write_outputs(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace["inputs"] / "notes.md").write_text("scope text", encoding="utf-8")
    settings = {"parse_cache_dir": tmp_path / "cache"}
    run_state: dict = {}

    listing = execute_tool("list_files", {}, workspace, settings, run_state)
    content = execute_tool(
        "read_file",
        {"path": "inputs/notes.md"},
        workspace,
        settings,
        run_state,
    )
    written = execute_tool(
        "write_file",
        {"path": "outputs/result.md", "content": "done"},
        workspace,
        settings,
        run_state,
        role="main",
    )

    assert "inputs/notes.md" in listing
    assert "work/" in listing
    assert "scope text" in content
    assert "Wrote outputs/result.md" in written
    assert (workspace["outputs"] / "result.md").read_text(encoding="utf-8") == "done"
    assert run_state["last_tool"]["chars"] == 4


def test_write_file_allows_work_and_nested_folders(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    settings = {"parse_cache_dir": tmp_path / "cache"}

    written = execute_tool(
        "write_file",
        {"path": "work/drafts/chapter.md", "content": "draft text"},
        workspace,
        settings,
        {},
        role="main",
    )
    updated = execute_tool(
        "write_file",
        {"path": "work/drafts/chapter.md", "content": "revised draft"},
        workspace,
        settings,
        {},
        role="main",
    )
    content = execute_tool(
        "read_file",
        {"path": "work/drafts/chapter.md"},
        workspace,
        settings,
        {},
    )

    assert "Wrote work/drafts/chapter.md" in written
    assert "Wrote work/drafts/chapter.md" in updated
    assert "revised draft" in content


def test_write_file_rejects_inputs_and_workspace_root(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    settings = {"parse_cache_dir": tmp_path / "cache"}

    inputs_result = execute_tool(
        "write_file",
        {"path": "inputs/hack.md", "content": "nope"},
        workspace,
        settings,
        {},
        role="main",
    )
    root_result = execute_tool(
        "write_file",
        {"path": "notes.md", "content": "nope"},
        workspace,
        settings,
        {},
        role="main",
    )

    assert "read-only" in inputs_result
    assert "work/ or outputs/" in root_result
    assert not (workspace["inputs"] / "hack.md").exists()
    assert not (workspace["root"] / "notes.md").exists()


def test_update_plan_tool_stores_plan(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    run_state: dict = {}

    result = execute_tool(
        "update_plan",
        {
            "explanation": "Initial plan",
            "plan": [
                {"step": "Read source documents", "status": "in_progress"},
                {"step": "Write final deliverable", "status": "pending"},
            ],
        },
        workspace,
        {"parse_cache_dir": tmp_path / "cache"},
        run_state,
    )

    assert "[in_progress] Read source documents" in result
    assert run_state["plan"][0]["status"] == "in_progress"


def test_resolve_workspace_path_blocks_escape(tmp_path: Path) -> None:
    workspace = {"root": tmp_path / "workspace"}
    workspace["root"].mkdir()
    try:
        resolve_workspace_path(workspace, "../secret.txt")
        raised = False
    except ValueError:
        raised = True
    assert raised is True

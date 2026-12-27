from pathlib import Path

import pytest

from harness.agent import create_thread
from harness.patch import apply_patch_operation
from harness.registry import create_registry, register_agent
from harness.tools import dispatch_apply_patch, dispatch_tool, execute_tool


def _workspace(tmp_path: Path) -> dict:
    root = tmp_path / "workspace"
    inputs = root / "inputs"
    work = root / "work"
    outputs = root / "outputs"
    inputs.mkdir(parents=True)
    work.mkdir()
    outputs.mkdir()
    (inputs / "source.md").write_text("مصدر\n", encoding="utf-8")
    return {
        "root": root,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": [inputs / "source.md"],
    }


def _runtime(tmp_path: Path, role: str) -> dict:
    registry = create_registry()
    thread = create_thread(role)
    agent = register_agent(registry, thread, role=role, task_name=role)
    return {
        "registry": registry,
        "agent_id": agent["agent_id"],
        "role": role,
        "workspace": _workspace(tmp_path),
        "settings": {"parse_cache_dir": tmp_path / "cache"},
    }


@pytest.mark.asyncio
async def test_sub_agent_creates_edits_and_deletes_work_files(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, "sub")
    workspace = runtime["workspace"]

    created = dispatch_apply_patch(
        {
            "operation": {
                "type": "create_file",
                "path": "work/notes.md",
                "diff": "+مسودة أولى\n",
            }
        },
        runtime,
    )
    edited = dispatch_apply_patch(
        {
            "operation": {
                "type": "update_file",
                "path": "work/notes.md",
                "diff": "@@\n-مسودة أولى\n+مسودة محدّثة\n",
            }
        },
        runtime,
    )
    written = await dispatch_tool(
        "write_file",
        {"path": "work/extra.md", "content": "ملف إضافي\n"},
        runtime,
    )
    deleted = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "work/notes.md"}},
        runtime,
    )

    assert created["status"] == "completed"
    assert edited["status"] == "completed"
    assert "Wrote work/extra.md" in written
    assert deleted["status"] == "completed"
    assert not (workspace["work"] / "notes.md").exists()
    assert (workspace["work"] / "extra.md").read_text(encoding="utf-8") == "ملف إضافي\n"


@pytest.mark.asyncio
async def test_agents_share_work_artifacts(tmp_path: Path) -> None:
    main = _runtime(tmp_path, "main")
    workspace = main["workspace"]
    child_registry = main["registry"]
    child_thread = create_thread("sub")
    child = register_agent(
        child_registry,
        child_thread,
        role="sub",
        parent_id=main["agent_id"],
        task_name="writer",
    )
    sub = {
        **main,
        "agent_id": child["agent_id"],
        "role": "sub",
    }

    child_write = await dispatch_tool(
        "write_file",
        {"path": "work/shared.md", "content": "من الفرعي\n"},
        sub,
    )
    parent_read = await dispatch_tool("read_file", {"path": "work/shared.md"}, main)
    parent_write = await dispatch_tool(
        "write_file",
        {"path": "work/from_main.md", "content": "من الرئيسي\n"},
        main,
    )
    child_read = await dispatch_tool("read_file", {"path": "work/from_main.md"}, sub)

    assert "Wrote work/shared.md" in child_write
    assert "من الفرعي" in parent_read
    assert "Wrote work/from_main.md" in parent_write
    assert "من الرئيسي" in child_read
    assert (workspace["work"] / "shared.md").is_file()
    assert (workspace["work"] / "from_main.md").is_file()


@pytest.mark.asyncio
async def test_permission_violations_are_enforced_at_execution(tmp_path: Path) -> None:
    main = _runtime(tmp_path, "main")
    workspace = main["workspace"]
    child_thread = create_thread("sub")
    child = register_agent(
        main["registry"],
        child_thread,
        role="sub",
        parent_id=main["agent_id"],
        task_name="writer",
    )
    sub = {**main, "agent_id": child["agent_id"], "role": "sub"}
    (workspace["outputs"] / "final.md").write_text("نهائي\n", encoding="utf-8")

    sub_outputs = await dispatch_tool(
        "write_file",
        {"path": "outputs/final.md", "content": "اختراق\n"},
        sub,
    )
    sub_inputs = await dispatch_tool(
        "write_file",
        {"path": "inputs/source.md", "content": "اختراق\n"},
        sub,
    )
    main_inputs = await dispatch_tool(
        "write_file",
        {"path": "inputs/source.md", "content": "اختراق\n"},
        main,
    )
    sub_delete_output = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "outputs/final.md"}},
        sub,
    )
    main_delete_output = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "outputs/final.md"}},
        main,
    )
    sub_patch_output = dispatch_apply_patch(
        {
            "operation": {
                "type": "update_file",
                "path": "outputs/final.md",
                "diff": "@@\n-نهائي\n+معدل\n",
            }
        },
        sub,
    )

    assert "work/" in sub_outputs
    assert "read-only" in sub_inputs
    assert "read-only" in main_inputs
    assert sub_delete_output["status"] == "failed"
    assert main_delete_output["status"] == "failed"
    assert sub_patch_output["status"] == "failed"
    assert (workspace["outputs"] / "final.md").read_text(encoding="utf-8") == "نهائي\n"
    assert (workspace["inputs"] / "source.md").read_text(encoding="utf-8") == "مصدر\n"


@pytest.mark.asyncio
async def test_path_security_blocks_traversal_symlinks_and_directory_delete(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, "sub")
    workspace = runtime["workspace"]
    outside = tmp_path / "secret.md"
    outside.write_text("سري\n", encoding="utf-8")
    folder = workspace["work"] / "bundle.md"
    nested = folder / "keep.md"
    nested.parent.mkdir()
    nested.write_text("ابق\n", encoding="utf-8")

    escape_write = await dispatch_tool(
        "write_file",
        {"path": "../secret.md", "content": "hack"},
        runtime,
    )
    nested_escape = dispatch_apply_patch(
        {
            "operation": {
                "type": "create_file",
                "path": "work/../outputs/escape.md",
                "diff": "+خارج\n",
            }
        },
        runtime,
    )
    delete_escape = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "work/../inputs/source.md"}},
        runtime,
    )
    directory_delete = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "work/bundle.md"}},
        runtime,
    )

    assert "outside the workspace" in escape_write or "inside the workspace" in escape_write
    assert nested_escape["status"] == "failed"
    assert delete_escape["status"] == "failed"
    assert directory_delete["status"] == "failed"
    assert "directories" in directory_delete["output"]
    assert outside.read_text(encoding="utf-8") == "سري\n"
    assert not (workspace["outputs"] / "escape.md").exists()
    assert (workspace["inputs"] / "source.md").read_text(encoding="utf-8") == "مصدر\n"
    assert folder.is_dir()
    assert nested.is_file()


@pytest.mark.asyncio
async def test_symlink_file_and_parent_escapes_are_blocked(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, "sub")
    workspace = runtime["workspace"]
    outside_file = tmp_path / "secret.md"
    outside_dir = tmp_path / "outside"
    outside_file.write_text("سري\n", encoding="utf-8")
    outside_dir.mkdir()
    (outside_dir / "pwn.md").write_text("خارج\n", encoding="utf-8")
    link = workspace["work"] / "link.md"
    alias = workspace["work"] / "alias"
    try:
        link.symlink_to(outside_file)
        alias.symlink_to(outside_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available")

    symlink_write = await dispatch_tool(
        "write_file",
        {"path": "work/link.md", "content": "hack"},
        runtime,
    )
    symlink_delete = dispatch_apply_patch(
        {"operation": {"type": "delete_file", "path": "work/link.md"}},
        runtime,
    )
    parent_write = await dispatch_tool(
        "write_file",
        {"path": "work/alias/pwn.md", "content": "hack"},
        runtime,
    )
    parent_patch = dispatch_apply_patch(
        {
            "operation": {
                "type": "update_file",
                "path": "work/alias/pwn.md",
                "diff": "@@\n-خارج\n+معدل\n",
            }
        },
        runtime,
    )

    assert "Symbolic links" in symlink_write
    assert symlink_delete["status"] == "failed"
    assert "Symbolic links" in parent_write
    assert parent_patch["status"] == "failed"
    assert outside_file.read_text(encoding="utf-8") == "سري\n"
    assert (outside_dir / "pwn.md").read_text(encoding="utf-8") == "خارج\n"
    assert link.is_symlink()
    assert alias.is_symlink()


def test_sub_agent_patch_engine_rejects_outputs(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    result = apply_patch_operation(
        {
            "type": "create_file",
            "path": "outputs/final.md",
            "diff": "+نهائي\n",
        },
        workspace,
        role="sub",
    )
    write_result = execute_tool(
        "write_file",
        {"path": "outputs/final.md", "content": "نهائي"},
        workspace,
        {"parse_cache_dir": tmp_path / "cache"},
        {},
        role="sub",
    )

    assert result["status"] == "failed"
    assert "work/" in result["output"]
    assert "work/" in write_result
    assert not (workspace["outputs"] / "final.md").exists()

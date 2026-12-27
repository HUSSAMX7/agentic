from pathlib import Path

import pytest

from harness.patch import apply_patch_operation as apply_workspace_patch
from harness.tools import dispatch_apply_patch, tools_for_role
from harness.agent import create_thread
from harness.registry import create_registry, register_agent


def apply_patch_operation(operation: dict, workspace: dict, role: str = "main") -> dict:
    return apply_workspace_patch(operation, workspace, role)


def _workspace(tmp_path: Path) -> dict:
    root = tmp_path / "workspace"
    inputs = root / "inputs"
    work = root / "work"
    outputs = root / "outputs"
    inputs.mkdir(parents=True)
    work.mkdir()
    outputs.mkdir()
    return {
        "root": root,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": [],
    }


def _read(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)


def test_create_file_with_apply_patch(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    result = apply_patch_operation(
        {
            "type": "create_file",
            "path": "outputs/notes.md",
            "diff": "+# عنوان\n+فقرة أولى\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(workspace["outputs"] / "notes.md") == "# عنوان\nفقرة أولى"


def test_update_arabic_paragraph(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "draft.md"
    _write(path, "# النطاق\n\nالنص القديم هنا.\n\nخاتمة.\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/draft.md",
            "diff": "@@\n # النطاق\n \n-النص القديم هنا.\n+النص المحدّث هنا.\n \n خاتمة.\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "# النطاق\n\nالنص المحدّث هنا.\n\nخاتمة.\n"


def test_update_multiple_locations_in_same_file(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["outputs"] / "chapter.md"
    _write(path, "ألف\nباء\nجيم\nدال\nهاء\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "outputs/chapter.md",
            "diff": "@@\n ألف\n-باء\n+باء جديدة\n جيم\n@@\n دال\n-هاء\n+هاء جديدة\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "ألف\nباء جديدة\nجيم\nدال\nهاء جديدة\n"


def test_insert_section_between_two_sections(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["outputs"] / "scope.md"
    _write(path, "## أولًا\nنص أول.\n\n## ثانيًا\nنص ثان.\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "outputs/scope.md",
            "diff": (
                "@@\n ## أولًا\n نص أول.\n \n"
                "+## وسط\n"
                "+نص متوسط.\n"
                "+\n"
                " ## ثانيًا\n نص ثان.\n"
            ),
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "## أولًا\nنص أول.\n\n## وسط\nنص متوسط.\n\n## ثانيًا\nنص ثان.\n"


def test_append_to_end_of_document(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["outputs"] / "scope.md"
    _write(path, "مقدمة\nخاتمة\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "outputs/scope.md",
            "diff": "@@\n خاتمة\n+ملحق\n*** End of File\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "مقدمة\nخاتمة\nملحق\n"


def test_update_markdown_table(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "table.md"
    _write(
        path,
        "| البند | الحالة |\n|---|---|\n| التحليل | قيد العمل |\n| الخطة | معلّق |\n",
    )

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/table.md",
            "diff": (
                "@@\n | البند | الحالة |\n |---|---|\n"
                "-| التحليل | قيد العمل |\n"
                "+| التحليل | مكتمل |\n"
                " | الخطة | معلّق |\n"
            ),
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == (
        "| البند | الحالة |\n|---|---|\n| التحليل | مكتمل |\n| الخطة | معلّق |\n"
    )


def test_delete_paragraph(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "draft.md"
    _write(path, "فقرة باقية\n\nفقرة للحذف\n\nفقرة أخيرة\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/draft.md",
            "diff": "@@\n فقرة باقية\n \n-فقرة للحذف\n-\n فقرة أخيرة\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "فقرة باقية\n\nفقرة أخيرة\n"


def test_update_arabic_text_with_diacritics(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "tashkeel.md"
    _write(path, "البَيَانُ الأول\nالبَيَانُ الثاني\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/tashkeel.md",
            "diff": "@@\n-البَيَانُ الأول\n+البَيَانُ المحدَّث\n البَيَانُ الثاني\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "البَيَانُ المحدَّث\nالبَيَانُ الثاني\n"


def test_repeated_headings_use_anchor_context(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["outputs"] / "repeat.md"
    _write(path, "## ملخص\nنص أ\n\n## تفاصيل\nنص ب\n\n## ملخص\nنص ج\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "outputs/repeat.md",
            "diff": "@@ ## تفاصيل\n ## ملخص\n-نص ج\n+نص ج المحدّث\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "## ملخص\nنص أ\n\n## تفاصيل\nنص ب\n\n## ملخص\nنص ج المحدّث\n"


def test_context_mismatch_does_not_change_file(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "draft.md"
    original = "سطر موجود\n"
    _write(path, original)

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/draft.md",
            "diff": "@@\n سياق غير موجود\n-سطر موجود\n+سطر جديد\n",
        },
        workspace,
    )

    assert result["status"] == "failed"
    assert "Invalid Context" in result["output"] or "Patch failed" in result["output"]
    assert _read(path) == original


def test_failed_hunk_does_not_apply_partial_changes(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "draft.md"
    original = "ألف\nباء\nجيم\n"
    _write(path, original)

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/draft.md",
            "diff": "@@\n-ألف\n+ألف جديدة\n@@\n سياق مفقود\n-جيم\n+جيم جديدة\n",
        },
        workspace,
    )

    assert result["status"] == "failed"
    assert _read(path) == original


def test_preserves_crlf_line_endings(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "windows.md"
    _write(path, "سطر1\r\nسطر2\r\nسطر3\r\n")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/windows.md",
            "diff": "@@\n سطر1\n-سطر2\n+سطر2 معدل\n سطر3\n",
        },
        workspace,
    )

    assert result["status"] == "completed"
    assert _read(path) == "سطر1\r\nسطر2 معدل\r\nسطر3\r\n"


def test_rejects_inputs_and_workspace_escape(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace["inputs"] / "source.md").write_text("أصلي\n", encoding="utf-8")

    inputs_result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "inputs/source.md",
            "diff": "@@\n-أصلي\n+معدل\n",
        },
        workspace,
    )
    escape_result = apply_patch_operation(
        {
            "type": "create_file",
            "path": "../outside.md",
            "diff": "+خارج\n",
        },
        workspace,
    )
    nested_escape = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/../inputs/source.md",
            "diff": "@@\n-أصلي\n+معدل\n",
        },
        workspace,
    )
    suffix_result = apply_patch_operation(
        {
            "type": "create_file",
            "path": "outputs/notes.pdf",
            "diff": "+ليس نصًا\n",
        },
        workspace,
    )
    nested_create = apply_patch_operation(
        {
            "type": "create_file",
            "path": "outputs/drafts/new.md",
            "diff": "+مسودة\n",
        },
        workspace,
    )

    assert inputs_result["status"] == "failed"
    assert "read-only" in inputs_result["output"]
    assert (workspace["inputs"] / "source.md").read_text(encoding="utf-8") == "أصلي\n"
    assert escape_result["status"] == "failed"
    assert nested_escape["status"] == "failed"
    assert suffix_result["status"] == "failed"
    assert nested_create["status"] == "completed"
    assert not (tmp_path / "outside.md").exists()
    assert (workspace["outputs"] / "drafts" / "new.md").is_file()


def test_rejects_symlink_escape(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    outside = tmp_path / "secret.md"
    outside.write_text("سري\n", encoding="utf-8")
    link = workspace["work"] / "link.md"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are not available")

    result = apply_patch_operation(
        {
            "type": "update_file",
            "path": "work/link.md",
            "diff": "@@\n-سري\n+معدل\n",
        },
        workspace,
    )

    assert result["status"] == "failed"
    assert outside.read_text(encoding="utf-8") == "سري\n"


def test_main_agent_can_delete_work_file(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    path = workspace["work"] / "keep.md"
    _write(path, "احذفني\n")

    result = apply_patch_operation(
        {"type": "delete_file", "path": "work/keep.md"},
        workspace,
        role="main",
    )

    assert result["status"] == "completed"
    assert not path.exists()


def test_cannot_delete_outputs_or_inputs(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    output = workspace["outputs"] / "final.md"
    source = workspace["inputs"] / "source.md"
    _write(output, "نهائي\n")
    _write(source, "أصلي\n")

    output_result = apply_patch_operation(
        {"type": "delete_file", "path": "outputs/final.md"},
        workspace,
        role="main",
    )
    input_result = apply_patch_operation(
        {"type": "delete_file", "path": "inputs/source.md"},
        workspace,
        role="main",
    )

    assert output_result["status"] == "failed"
    assert "outputs/" in output_result["output"]
    assert output.is_file()
    assert input_result["status"] == "failed"
    assert "read-only" in input_result["output"]
    assert source.is_file()


def test_delete_file_does_not_remove_directories(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    folder = workspace["work"] / "drafts.md"
    nested = folder / "note.md"
    _write(nested, "مسودة\n")

    result = apply_patch_operation(
        {"type": "delete_file", "path": "work/drafts.md"},
        workspace,
        role="main",
    )

    assert result["status"] == "failed"
    assert "directories" in result["output"]
    assert folder.is_dir()
    assert nested.is_file()


def test_sub_agent_can_patch_work_but_not_outputs(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    registry = create_registry()
    thread = create_thread("child")
    agent = register_agent(registry, thread, role="sub", task_name="writer")
    runtime = {
        "registry": registry,
        "agent_id": agent["agent_id"],
        "role": "sub",
        "workspace": workspace,
    }

    created = dispatch_apply_patch(
        {
            "type": "apply_patch_call",
            "call_id": "call_patch",
            "operation": {
                "type": "create_file",
                "path": "work/child.md",
                "diff": "+مسودة فرعية\n",
            },
        },
        runtime,
    )
    blocked = dispatch_apply_patch(
        {
            "type": "apply_patch_call",
            "call_id": "call_out",
            "operation": {
                "type": "create_file",
                "path": "outputs/hack.md",
                "diff": "+ممنوع\n",
            },
        },
        runtime,
    )

    assert created["status"] == "completed"
    assert (workspace["work"] / "child.md").is_file()
    assert blocked["status"] == "failed"
    assert "work/" in blocked["output"]
    assert not (workspace["outputs"] / "hack.md").exists()
    assert {"type": "apply_patch"} in tools_for_role("sub")

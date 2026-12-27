from pathlib import Path

from harness.tools import execute_tool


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


def test_read_file_partial_uses_one_based_offset(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace["outputs"] / "chapter.md").write_text(
        "سطر1\nسطر2\nسطر3\nسطر4\n",
        encoding="utf-8",
    )
    settings = {"parse_cache_dir": tmp_path / "cache"}
    run_state: dict = {}

    full = execute_tool(
        "read_file",
        {"path": "outputs/chapter.md"},
        workspace,
        settings,
        {},
    )
    partial = execute_tool(
        "read_file",
        {"path": "outputs/chapter.md", "offset": 2, "limit": 2},
        workspace,
        settings,
        run_state,
    )

    assert "سطر1\nسطر2\nسطر3\nسطر4\n" in full
    assert "lines: 2-3 of 4" in partial
    assert "2 | سطر2" in partial
    assert "3 | سطر3" in partial
    assert "1 | سطر1" not in partial
    assert run_state["last_tool"]["partial"] is True
    assert run_state["last_tool"]["total_lines"] == 4


def test_read_file_partial_works_for_parsed_documents(tmp_path: Path, monkeypatch) -> None:
    workspace = _workspace(tmp_path)
    source = workspace["inputs"] / "rfp.pdf"
    source.write_bytes(b"%PDF-fake")
    settings = {"parse_cache_dir": tmp_path / "cache", "llama_parse_api_key": "llx-test"}

    def fake_parse(path: Path, _settings: dict) -> str:
        return "عنوان\nفقرة أولى\nفقرة ثانية\n"

    monkeypatch.setattr("harness.parse.parse_with_llamaparse", fake_parse)

    first = execute_tool(
        "read_file",
        {"path": "inputs/rfp.pdf", "offset": 2, "limit": 1},
        workspace,
        settings,
        {},
    )
    second = execute_tool(
        "read_file",
        {"path": "inputs/rfp.pdf", "offset": 3, "limit": 1},
        workspace,
        settings,
        {},
    )

    assert "2 | فقرة أولى" in first
    assert "[cache]" in second
    assert "3 | فقرة ثانية" in second


def test_search_files_finds_arabic_and_english_with_context(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace["work"] / "notes.md").write_text(
        "مقدمة\nنطاق العمل الحالي\nخاتمة\n",
        encoding="utf-8",
    )
    (workspace["outputs"] / "summary.md").write_text(
        "Intro\nProject Scope\nDone\n",
        encoding="utf-8",
    )
    settings = {"parse_cache_dir": tmp_path / "cache"}
    run_state: dict = {}

    arabic = execute_tool(
        "search_files",
        {"query": "نطاق العمل", "path": "work", "context_lines": 1},
        workspace,
        settings,
        run_state,
    )
    english = execute_tool(
        "search_files",
        {"query": "project scope", "path": "outputs/summary.md", "context_lines": 1},
        workspace,
        settings,
        {},
    )

    assert "work/notes.md:2: نطاق العمل الحالي" in arabic
    assert "1 | مقدمة" in arabic
    assert "3 | خاتمة" in arabic
    assert "outputs/summary.md:2: Project Scope" in english
    assert run_state["last_tool"]["matches"] == 1


def test_read_and_search_reject_workspace_root_files(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace["root"] / "secret.md").write_text("سري\n", encoding="utf-8")
    settings = {"parse_cache_dir": tmp_path / "cache"}

    read_result = execute_tool(
        "read_file",
        {"path": "secret.md"},
        workspace,
        settings,
        {},
    )
    search_result = execute_tool(
        "search_files",
        {"query": "سري", "path": "secret.md"},
        workspace,
        settings,
        {},
    )

    assert "inputs/, work/, or outputs/" in read_result
    assert "inputs/, work/, or outputs/" in search_result


def test_search_files_uses_parse_cache_and_respects_max_results(
    tmp_path: Path, monkeypatch
) -> None:
    workspace = _workspace(tmp_path)
    source = workspace["inputs"] / "study.docx"
    source.write_bytes(b"docx-fake")
    settings = {"parse_cache_dir": tmp_path / "cache", "llama_parse_api_key": "llx-test"}
    calls: list[Path] = []

    def fake_parse(path: Path, _settings: dict) -> str:
        calls.append(path)
        return "هدف المشروع\nهدف تشغيلي\nهدف تقني\n"

    monkeypatch.setattr("harness.parse.parse_with_llamaparse", fake_parse)

    first = execute_tool(
        "search_files",
        {"query": "هدف", "path": "inputs/study.docx", "max_results": 2},
        workspace,
        settings,
        {},
    )
    second = execute_tool(
        "search_files",
        {"query": "هدف تقني", "path": "inputs/study.docx"},
        workspace,
        settings,
        {},
    )

    assert first.count("inputs/study.docx:") == 2
    assert "Results truncated." in first
    assert "هدف تقني" in second
    assert calls == [source.resolve()]

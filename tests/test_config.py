from pathlib import Path

import pytest

from harness.config import load_document_paths, load_settings


def test_load_settings_reads_required_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("LLAMA_PARSE_API_KEY", "llx-test")
    monkeypatch.delenv("MAX_STEPS", raising=False)
    monkeypatch.delenv("SUB_AGENT_MAX_STEPS", raising=False)
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("SESSIONS_DB", raising=False)
    instructions = tmp_path / "agent.md"
    instructions.write_text("hello", encoding="utf-8")

    settings = load_settings(env_file=tmp_path / "missing.env", instructions_path=instructions)

    assert settings["api_key"] == "test-key"
    assert settings["model"] == "gpt-test"
    assert settings["llama_parse_api_key"] == "llx-test"
    assert settings["instructions_path"] == instructions
    assert settings["max_steps"] == 32
    assert settings["sub_agent_max_steps"] == 16
    assert settings["reasoning_effort"] is None
    assert settings["sessions_db"].name == "harness.db"
    assert settings["chat_runtime_path"].name == "runtime_chat.md"


def test_load_settings_reads_optional_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("LLAMA_PARSE_API_KEY", "llx-test")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "HIGH")

    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings["reasoning_effort"] == "high"


def test_load_settings_rejects_invalid_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("LLAMA_PARSE_API_KEY", "llx-test")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "ultra")

    with pytest.raises(RuntimeError, match="OPENAI_REASONING_EFFORT"):
        load_settings(env_file=tmp_path / "missing.env")


def test_load_settings_requires_api_key_and_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("LLAMA_PARSE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        load_settings(env_file=tmp_path / "missing.env")


def test_load_document_paths_reads_quoted_and_plain_lines(tmp_path: Path) -> None:
    documents = tmp_path / "documents.txt"
    documents.write_text(
        '"C:\\\\docs\\\\rfp.pdf"\n\nC:\\\\docs\\\\study.docx\n',
        encoding="utf-8",
    )

    paths = load_document_paths(documents)

    assert paths == [Path(r"C:\docs\rfp.pdf"), Path(r"C:\docs\study.docx")]

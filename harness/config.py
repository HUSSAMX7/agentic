"""Load runtime settings from the environment."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INSTRUCTIONS_PATH = PROJECT_ROOT / "prompts" / "main_agent.md"
DEFAULT_RUNTIME_PATH = PROJECT_ROOT / "prompts" / "runtime.md"
DEFAULT_CHAT_RUNTIME_PATH = PROJECT_ROOT / "prompts" / "runtime_chat.md"
DEFAULT_SUB_AGENT_PATH = PROJECT_ROOT / "prompts" / "sub_agent.md"
DEFAULT_TASK_PATH = PROJECT_ROOT / "prompts" / "task.md"
DEFAULT_PARSE_CACHE_DIR = PROJECT_ROOT / ".parse_cache"
DEFAULT_WORKSPACE_DIR = PROJECT_ROOT / "workspace"
DEFAULT_SESSIONS_DB = PROJECT_ROOT / ".sessions" / "harness.db"
DEFAULT_DOCUMENTS_PATH = PROJECT_ROOT / "documents.txt"
ALLOWED_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def load_settings(
    *,
    env_file: Path | None = None,
    instructions_path: Path | None = None,
    task_path: Path | None = None,
) -> dict:
    load_dotenv(env_file or PROJECT_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()
    llama_parse_api_key = os.getenv("LLAMA_PARSE_API_KEY", "").strip()
    missing = [
        name
        for name, value in (
            ("OPENAI_API_KEY", api_key),
            ("OPENAI_MODEL", model),
            ("LLAMA_PARSE_API_KEY", llama_parse_api_key),
        )
        if not value
    ]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variable(s): {joined}. "
            "Copy .env.example to .env and fill in the values."
        )

    return {
        "api_key": api_key,
        "model": model,
        "llama_parse_api_key": llama_parse_api_key,
        "instructions_path": instructions_path or DEFAULT_INSTRUCTIONS_PATH,
        "runtime_path": DEFAULT_RUNTIME_PATH,
        "chat_runtime_path": DEFAULT_CHAT_RUNTIME_PATH,
        "sub_agent_path": DEFAULT_SUB_AGENT_PATH,
        "task_path": task_path or DEFAULT_TASK_PATH,
        "parse_cache_dir": Path(os.getenv("PARSE_CACHE_DIR", DEFAULT_PARSE_CACHE_DIR)),
        "workspace_dir": Path(os.getenv("WORKSPACE_DIR", DEFAULT_WORKSPACE_DIR)),
        "sessions_db": Path(os.getenv("SESSIONS_DB", DEFAULT_SESSIONS_DB)),
        "documents_path": DEFAULT_DOCUMENTS_PATH,
        "document_paths": load_document_paths(DEFAULT_DOCUMENTS_PATH),
        "max_steps": int(os.getenv("MAX_STEPS", "32")),
        "sub_agent_max_steps": int(os.getenv("SUB_AGENT_MAX_STEPS", "16")),
        "reasoning_effort": load_reasoning_effort(),
    }


def load_reasoning_effort() -> str | None:
    value = os.getenv("OPENAI_REASONING_EFFORT", "").strip().lower()
    if not value:
        return None
    if value not in ALLOWED_REASONING_EFFORTS:
        allowed = ", ".join(ALLOWED_REASONING_EFFORTS)
        raise RuntimeError(
            f"Invalid OPENAI_REASONING_EFFORT={value!r}. Use one of: {allowed}."
        )
    return value


def load_document_paths(path: Path) -> list[Path]:
    if not path.is_file():
        return []
    documents: list[Path] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip().strip('"')
        if item:
            documents.append(Path(item))
    return documents

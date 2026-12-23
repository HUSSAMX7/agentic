"""Generic workspace tools. Independent of any specific task."""

from __future__ import annotations

import json
from pathlib import Path

from harness.parse import read_document
from harness.plan import format_plan, update_plan
from harness.workspace import is_within, resolve_workspace_path

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "update_plan",
        "description": (
            "Create or replace the current task plan and track progress. "
            "Use this tool for complex or multi-stage work before and during execution. "
            "Skip it for simple, direct tasks. "
            "Send the full plan on every call, including unchanged tasks. "
            "You may add tasks, rewrite them, or reorder them when new information appears. "
            "Each task needs a short step description and a status: pending, in_progress, or completed. "
            "Keep exactly one task in_progress while work is underway. "
            "Mark a task completed only after it is actually done, then set the next task to in_progress. "
            "Do not create a one-step plan such as a single 'do the task' item. "
            "Split complex work into meaningful stages and dependencies. "
            "This tool stores the latest plan in run state; it does not write files by itself."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "explanation": {
                    "type": "string",
                    "description": "Why the plan was created or changed.",
                },
                "plan": {
                    "type": "array",
                    "description": "The full ordered plan after this update.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {
                                "type": "string",
                                "description": "Short description of the task.",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                            },
                        },
                        "required": ["step", "status"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["plan"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_files",
        "description": "List files in workspace inputs/, work/, and outputs/.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": (
            "Read a workspace file from inputs/, work/, or outputs/. "
            "Text files are read directly. Other supported documents are returned "
            "from the saved LlamaParse markdown."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Workspace-relative path, such as inputs/rfp.pdf, "
                        "work/notes.md, or outputs/result.md."
                    ),
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "write_file",
        "description": (
            "Write or update a UTF-8 text file inside work/ or outputs/. "
            "Use work/ for plans, notes, drafts, and intermediate results. "
            "Use outputs/ for final deliverables. inputs/ is read-only. "
            "You may create any files or folders you need inside work/."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative path under work/ or outputs/.",
                },
                "content": {
                    "type": "string",
                    "description": "Full file contents to write.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
]


def execute_tool(
    name: str,
    arguments: str | dict,
    workspace: dict,
    settings: dict,
    run_state: dict | None = None,
) -> str:
    payload = _parse_arguments(arguments)
    state = run_state if run_state is not None else {}
    state["last_tool"] = {"name": name}
    try:
        if name == "update_plan":
            result = update_plan(state, payload.get("plan") or [])
            explanation = str(payload.get("explanation") or "").strip()
            state["last_tool"] = {"name": "update_plan", "tasks": len(state.get("plan") or [])}
            if explanation:
                return f"{result}\nreason: {explanation}"
            return result
        if name == "list_files":
            return _list_files(workspace)
        if name == "read_file":
            return _read_file(payload.get("path", ""), workspace, settings, state)
        if name == "write_file":
            return _write_file(
                payload.get("path", ""),
                payload.get("content", ""),
                workspace,
                state,
            )
        return f"Unknown tool: {name}"
    except Exception as exc:
        state["last_tool"] = {"name": name, "error": str(exc)}
        return f"Tool error: {exc}"


def current_plan_text(run_state: dict | None) -> str:
    if not run_state:
        return format_plan(None)
    return format_plan(run_state.get("plan"))


def _parse_arguments(arguments: str | dict) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    data = json.loads(arguments)
    if not isinstance(data, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return data


def _list_files(workspace: dict) -> str:
    lines = []
    for folder_name in ("inputs", "work", "outputs"):
        folder = workspace[folder_name]
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        lines.append(f"{folder_name}/")
        if not files:
            lines.append("  (empty)")
            continue
        for path in files:
            relative = path.relative_to(workspace["root"]).as_posix()
            lines.append(f"  {relative}")
    return "\n".join(lines)


def _read_file(relative_path: str, workspace: dict, settings: dict, run_state: dict) -> str:
    path = resolve_workspace_path(workspace, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {relative_path}")
    text, cache_file, from_cache = read_document(path, settings)
    relative = path.relative_to(workspace["root"]).as_posix()
    source = "cache" if from_cache else "reader"
    run_state["last_tool"] = {
        "name": "read_file",
        "path": relative,
        "chars": len(text),
        "source": source,
    }
    return f"[{source}] {relative}\ncache: {cache_file}\nchars: {len(text)}\n\n{text}"


def _write_file(relative_path: str, content: str, workspace: dict, run_state: dict) -> str:
    path = resolve_workspace_path(workspace, relative_path)
    if is_within(path, workspace["inputs"]):
        raise ValueError("inputs/ is read-only.")
    if not (is_within(path, workspace["work"]) or is_within(path, workspace["outputs"])):
        raise ValueError("write_file can only write inside work/ or outputs/.")
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content, encoding="utf-8")
    relative = path.relative_to(workspace["root"]).as_posix()
    run_state["last_tool"] = {
        "name": "write_file",
        "path": relative,
        "chars": len(content),
    }
    return f"Wrote {relative} ({len(content)} characters)."

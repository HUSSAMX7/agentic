"""Generic workspace tools. Independent of any specific task."""

from __future__ import annotations

import json
from pathlib import Path

from harness.parse import read_document
from harness.plan import format_plan, update_plan
from harness.tracing import traceable
from harness.workspace import (
    is_within,
    require_write_access,
    resolve_mutable_path,
    resolve_workspace_path,
)

PARENT_TOOL_NAMES = (
    "update_plan",
    "list_files",
    "read_file",
    "search_files",
    "write_file",
    "spawn_agent",
    "wait_agent",
)
CHILD_TOOL_NAMES = (
    "update_plan",
    "list_files",
    "read_file",
    "search_files",
    "write_file",
)
APPLY_PATCH_TOOL = {"type": "apply_patch"}
DEFAULT_SEARCH_RESULTS = 20
MAX_SEARCH_RESULTS = 50
DEFAULT_CONTEXT_LINES = 2
MAX_CONTEXT_LINES = 8
MAX_SEARCH_QUERY_CHARS = 200
MAX_PARTIAL_READ_LINES = 400

UPDATE_PLAN_TOOL = {
    "type": "function",
    "name": "update_plan",
    "description": (
        "Create or replace the current task plan. "
        "Send the full plan on every call. "
        "Each step needs step and status: pending, in_progress, or completed. "
        "Keep at most one step in_progress. "
        "Use explanation only when the plan structure or strategy changes."
    ),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "explanation": {
                "type": ["string", "null"],
                "description": "Optional explanation for this plan update.",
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
        "required": ["explanation", "plan"],
        "additionalProperties": False,
    },
}
LIST_FILES_TOOL = {
    "type": "function",
    "name": "list_files",
    "description": "List files in workspace inputs/, work/, and outputs/.",
    "parameters": {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
}
READ_FILE_TOOL = {
    "type": "function",
    "name": "read_file",
    "description": (
        "Read a workspace file from inputs/, work/, or outputs/. "
        "Text files are read directly. Other supported documents are returned "
        "from the saved LlamaParse markdown. "
        "Omit offset and limit to read the full file. "
        "For a partial read, offset is the 1-based starting line and limit is "
        "the maximum number of lines to return."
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
            },
            "offset": {
                "type": "integer",
                "description": "1-based starting line for a partial read.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of lines to return in a partial read.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}
SEARCH_FILES_TOOL = {
    "type": "function",
    "name": "search_files",
    "description": (
        "Search workspace files for a query in Arabic or English. "
        "path may be a file or folder under inputs/, work/, or outputs/. "
        "Folder search is recursive. Parsed PDF and DOCX text is searched from "
        "the existing cache when it is still valid. "
        "Returns file path, line number, matching text, and surrounding context."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Text to search for.",
            },
            "path": {
                "type": "string",
                "description": (
                    "Optional workspace-relative file or folder. "
                    "Defaults to inputs/, work/, and outputs/."
                ),
            },
            "context_lines": {
                "type": "integer",
                "description": "Number of surrounding lines to include. Default: 2.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of matches to return. Default: 20.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}
WRITE_FILE_TOOL = {
    "type": "function",
    "name": "write_file",
    "description": (
        "Create a UTF-8 text file or replace its full contents. "
        "work/ is shared by all agents and is writable by the main agent and sub-agents. "
        "outputs/ is writable only by the main agent. inputs/ is read-only. "
        "You may create any files or folders you need inside work/."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Workspace-relative path under work/, or under outputs/ "
                    "when the caller is the main agent."
                ),
            },
            "content": {
                "type": "string",
                "description": "Full file contents to write.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
}
SPAWN_AGENT_TOOL = {
    "type": "function",
    "name": "spawn_agent",
    "description": (
        "Start a sub-agent on an independent task and return immediately. "
        "Use this when the work can run in parallel or needs focused analysis. "
        "Do not spawn a sub-agent for every task. "
        "The parent remains responsible for reviewing and integrating the result. "
        "task_name is a short label. message must include the specialty, scope, "
        "needed details, and expected output. "
        "fork_turns='all' copies the parent history up to the last completed cycle. "
        "fork_turns='none' starts the child with an empty history. "
        "The child cannot change its base instructions or permissions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_name": {
                "type": "string",
                "description": "Short name for the delegated task.",
            },
            "message": {
                "type": "string",
                "description": "Full task, specialty, constraints, and expected output.",
            },
            "fork_turns": {
                "type": "string",
                "enum": ["all", "none"],
                "description": "Whether to copy the parent completed history. Default: all.",
            },
        },
        "required": ["task_name", "message"],
        "additionalProperties": False,
    },
}
WAIT_AGENT_TOOL = {
    "type": "function",
    "name": "wait_agent",
    "description": (
        "Wait for a direct child sub-agent to finish and return its result. "
        "If the child already finished, return the stored result immediately. "
        "If it failed or was cancelled, return a clear status and error details."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "agent_id": {
                "type": "string",
                "description": "The child agent_id returned by spawn_agent.",
            }
        },
        "required": ["agent_id"],
        "additionalProperties": False,
    },
}

TOOL_DEFINITIONS = [
    UPDATE_PLAN_TOOL,
    LIST_FILES_TOOL,
    READ_FILE_TOOL,
    SEARCH_FILES_TOOL,
    WRITE_FILE_TOOL,
    SPAWN_AGENT_TOOL,
    WAIT_AGENT_TOOL,
]


def tools_for_role(role: str) -> list[dict]:
    allowed = allowed_tools_for_role(role)
    tools = [tool for tool in TOOL_DEFINITIONS if tool["name"] in allowed]
    if role in {"main", "sub"}:
        tools.append(APPLY_PATCH_TOOL)
    return tools


def allowed_tools_for_role(role: str) -> tuple[str, ...]:
    if role == "main":
        return PARENT_TOOL_NAMES
    if role == "sub":
        return CHILD_TOOL_NAMES
    return ()


@traceable(name="tool", run_type="tool")
async def dispatch_tool(
    name: str,
    arguments: str | dict,
    runtime: dict,
) -> str:
    role = caller_role(runtime)
    allowed = allowed_tools_for_role(role)
    thread = get_runtime_thread(runtime)
    if name not in allowed:
        thread["last_tool"] = {"name": name, "error": f"Tool not allowed: {name}"}
        return f"Tool error: Tool not allowed: {name}"

    payload = _parse_arguments(arguments)
    try:
        if name == "spawn_agent":
            from harness.spawn import spawn_agent

            return spawn_agent(runtime, payload)
        if name == "wait_agent":
            from harness.spawn import wait_agent

            return await wait_agent(runtime, payload)
        return execute_tool(
            name,
            payload,
            runtime["workspace"],
            runtime["settings"],
            thread,
            allowed_tools=allowed,
            role=role,
        )
    except Exception as exc:
        thread["last_tool"] = {"name": name, "error": str(exc)}
        return f"Tool error: {exc}"


def execute_tool(
    name: str,
    arguments: str | dict,
    workspace: dict,
    settings: dict,
    run_state: dict | None = None,
    allowed_tools: tuple[str, ...] | None = None,
    role: str | None = None,
) -> str:
    payload = _parse_arguments(arguments)
    state = run_state if run_state is not None else {}
    state["last_tool"] = {"name": name}
    if allowed_tools is not None and name not in allowed_tools:
        state["last_tool"] = {"name": name, "error": f"Tool not allowed: {name}"}
        return f"Tool error: Tool not allowed: {name}"
    try:
        if name == "update_plan":
            result = update_plan(
                state,
                payload.get("plan") or [],
                payload.get("explanation"),
            )
            state["last_tool"] = {
                "name": "update_plan",
                "tasks": len(state.get("plan") or []),
                "explanation": state.get("plan_explanation"),
            }
            return result
        if name == "list_files":
            return _list_files(workspace)
        if name == "read_file":
            return _read_file(payload, workspace, settings, state)
        if name == "search_files":
            return _search_files(payload, workspace, settings, state)
        if name == "write_file":
            return _write_file(
                payload.get("path", ""),
                payload.get("content", ""),
                workspace,
                state,
                role=role,
            )
        return f"Unknown tool: {name}"
    except Exception as exc:
        state["last_tool"] = {"name": name, "error": str(exc)}
        return f"Tool error: {exc}"


def current_plan_text(run_state: dict | None) -> str:
    if not run_state:
        return format_plan(None)
    return format_plan(run_state.get("plan"))


def get_runtime_thread(runtime: dict) -> dict:
    agent = runtime["registry"][runtime["agent_id"]]
    return agent["thread"]


def caller_role(runtime: dict) -> str:
    agent = runtime["registry"][runtime["agent_id"]]
    role = str(agent.get("role") or "")
    declared = str(runtime.get("role") or "")
    if declared and declared != role:
        raise ValueError("Caller role does not match the registry.")
    return role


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
        files = _iter_searchable_files(folder)
        lines.append(f"{folder_name}/")
        if not files:
            lines.append("  (empty)")
            continue
        for path in files:
            relative = path.relative_to(workspace["root"]).as_posix()
            lines.append(f"  {relative}")
    return "\n".join(lines)


@traceable(name="apply_patch", run_type="tool")
def dispatch_apply_patch(call: dict, runtime: dict) -> dict:
    role = caller_role(runtime)
    thread = get_runtime_thread(runtime)
    operation = call.get("operation") if isinstance(call.get("operation"), dict) else {}
    if role not in {"main", "sub"}:
        result = {
            "status": "failed",
            "output": "Apply patch requires a known agent role.",
            "operation": str(operation.get("type") or "unknown"),
            "path": str(operation.get("path") or ""),
            "added": 0,
            "deleted": 0,
            "error": "Apply patch requires a known agent role.",
        }
        thread["last_tool"] = {"name": "apply_patch", **result}
        return result

    from harness.patch import apply_patch_operation

    result = apply_patch_operation(operation, runtime["workspace"], role=role)
    thread["last_tool"] = {"name": "apply_patch", **result}
    return result


def _read_file(payload: dict, workspace: dict, settings: dict, run_state: dict) -> str:
    relative_path = str(payload.get("path") or "")
    path = resolve_workspace_path(workspace, relative_path)
    _require_readable_path(workspace, path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"File not found: {relative_path}")
    text, cache_file, from_cache = read_document(path, settings)
    relative = path.relative_to(workspace["root"]).as_posix()
    source = "cache" if from_cache else "reader"
    lines = text.splitlines()
    total_lines = len(lines)
    offset = payload.get("offset")
    limit = payload.get("limit")
    partial = offset is not None or limit is not None

    if not partial:
        run_state["last_tool"] = {
            "name": "read_file",
            "path": relative,
            "chars": len(text),
            "source": source,
            "partial": False,
            "total_lines": total_lines,
        }
        return f"[{source}] {relative}\ncache: {cache_file}\nchars: {len(text)}\n\n{text}"

    start = 1 if offset is None else int(offset)
    if start < 1:
        raise ValueError("offset must be a 1-based line number.")
    if start > total_lines and total_lines > 0:
        raise ValueError(f"offset {start} is beyond the end of the file ({total_lines} lines).")
    if start > 1 and total_lines == 0:
        raise ValueError("offset is beyond the end of the empty file.")

    max_lines = MAX_PARTIAL_READ_LINES if limit is None else int(limit)
    if max_lines < 1:
        raise ValueError("limit must be a positive integer.")
    max_lines = min(max_lines, MAX_PARTIAL_READ_LINES)

    start_index = 0 if total_lines == 0 else start - 1
    selected = lines[start_index : start_index + max_lines]
    end = start_index + len(selected)
    numbered = "\n".join(f"{start_index + index + 1} | {line}" for index, line in enumerate(selected))
    range_label = "0-0" if not selected else f"{start}-{end}"
    run_state["last_tool"] = {
        "name": "read_file",
        "path": relative,
        "chars": len(text),
        "source": source,
        "partial": True,
        "offset": start,
        "limit": max_lines,
        "start_line": start if selected else 0,
        "end_line": end,
        "total_lines": total_lines,
    }
    header = (
        f"[{source}] {relative}\n"
        f"cache: {cache_file}\n"
        f"chars: {len(text)}\n"
        f"lines: {range_label} of {total_lines}\n"
    )
    return f"{header}\n{numbered}" if numbered else header


def _search_files(payload: dict, workspace: dict, settings: dict, run_state: dict) -> str:
    query = str(payload.get("query") or "").strip()
    if not query:
        raise ValueError("query is required.")
    if len(query) > MAX_SEARCH_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_SEARCH_QUERY_CHARS} characters.")

    context_lines = payload.get("context_lines")
    max_results = payload.get("max_results")
    context_lines = DEFAULT_CONTEXT_LINES if context_lines is None else int(context_lines)
    max_results = DEFAULT_SEARCH_RESULTS if max_results is None else int(max_results)
    if context_lines < 0:
        raise ValueError("context_lines must be zero or greater.")
    if max_results < 1:
        raise ValueError("max_results must be a positive integer.")
    context_lines = min(context_lines, MAX_CONTEXT_LINES)
    max_results = min(max_results, MAX_SEARCH_RESULTS)

    targets = _search_targets(workspace, payload.get("path"))
    needle = query.casefold()
    matches: list[str] = []
    truncated = False

    for path in targets:
        relative = path.relative_to(workspace["root"]).as_posix()
        try:
            text, _cache_file, _from_cache = read_document(path, settings)
        except Exception as exc:
            matches.append(f"{relative}: skipped ({exc})")
            continue
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if needle not in line.casefold():
                continue
            start = max(0, index - context_lines)
            end = min(len(lines), index + context_lines + 1)
            block = [f"{relative}:{index + 1}: {line}"]
            for context_index in range(start, end):
                marker = ">" if context_index == index else " "
                block.append(f"  {marker} {context_index + 1} | {lines[context_index]}")
            matches.append("\n".join(block))
            if len(matches) >= max_results:
                truncated = True
                break
        if truncated:
            break

    run_state["last_tool"] = {
        "name": "search_files",
        "query": query,
        "path": str(payload.get("path") or "."),
        "matches": min(len(matches), max_results),
        "truncated": truncated,
        "context_lines": context_lines,
        "max_results": max_results,
    }
    if not matches:
        return f"No matches for {query!r}."
    suffix = "\n\nResults truncated." if truncated else ""
    return "\n\n".join(matches) + suffix


def _search_targets(workspace: dict, relative_path: str | None) -> list[Path]:
    raw = (relative_path or "").strip()
    if not raw:
        files: list[Path] = []
        for folder_name in ("inputs", "work", "outputs"):
            files.extend(_iter_searchable_files(workspace[folder_name]))
        return files

    path = resolve_workspace_path(workspace, raw)
    if path.is_symlink():
        raise ValueError("Symbolic links are not allowed.")
    if path.is_file():
        _require_readable_path(workspace, path)
        return [path]
    if path.is_dir():
        if not (
            is_within(path, workspace["inputs"])
            or is_within(path, workspace["work"])
            or is_within(path, workspace["outputs"])
            or path.resolve() == Path(workspace["root"]).resolve()
        ):
            raise ValueError("search_files can only search inputs/, work/, or outputs/.")
        return _iter_searchable_files(path)
    raise FileNotFoundError(f"Path not found: {raw}")


def _require_readable_path(workspace: dict, path: Path) -> None:
    if not (
        is_within(path, workspace["inputs"])
        or is_within(path, workspace["work"])
        or is_within(path, workspace["outputs"])
    ):
        raise ValueError("Path must be inside inputs/, work/, or outputs/.")


def _iter_searchable_files(folder: Path) -> list[Path]:
    files: list[Path] = []
    for path in folder.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        try:
            resolved.relative_to(folder.resolve())
        except ValueError:
            continue
        files.append(path)
    return sorted(files)


def _write_file(
    relative_path: str,
    content: str,
    workspace: dict,
    run_state: dict,
    role: str,
) -> str:
    path = resolve_mutable_path(workspace, relative_path)
    require_write_access(workspace, path, role)
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content, encoding="utf-8")
    relative = path.relative_to(workspace["root"]).as_posix()
    run_state["last_tool"] = {
        "name": "write_file",
        "path": relative,
        "chars": len(content),
    }
    return f"Wrote {relative} ({len(content)} characters)."

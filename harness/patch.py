"""Apply native Responses API patch operations inside the workspace."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from harness.apply_diff import apply_diff
from harness.parse import TEXT_SUFFIXES
from harness.workspace import require_write_access, resolve_mutable_path

PATCHABLE_SUFFIXES = set(TEXT_SUFFIXES)


def apply_patch_operation(
    operation: dict[str, Any],
    workspace: dict,
    role: str,
) -> dict[str, Any]:
    op_type = str(operation.get("type") or "").strip()
    relative_path = str(operation.get("path") or "").strip()
    diff = operation.get("diff")
    added = 0
    deleted = 0

    try:
        if not op_type:
            raise ValueError("Patch operation type is missing.")
        if not relative_path:
            raise ValueError("Patch path is missing.")
        if op_type not in {"create_file", "update_file", "delete_file"}:
            raise ValueError(f"Unsupported patch operation: {op_type}")

        path = _resolve_writable_text_path(workspace, relative_path, role, op_type)

        if op_type == "delete_file":
            deleted = _delete_file(path, relative_path)
            output = f"Deleted {relative_path}"
        else:
            if not isinstance(diff, str) or not diff.strip():
                raise ValueError(f"{op_type} requires a non-empty V4A diff.")
            added, deleted = _count_diff_lines(diff, op_type)
            if op_type == "create_file":
                if path.exists():
                    raise ValueError(f"File already exists: {relative_path}")
                content = apply_diff("", diff, mode="create")
                _atomic_write(path, content)
                output = f"Created {relative_path} (+{added}/-{deleted})"
            else:
                if not path.is_file():
                    raise FileNotFoundError(f"File not found: {relative_path}")
                original = _read_text(path)
                content = apply_diff(original, diff)
                _atomic_write(path, content)
                output = f"Updated {relative_path} (+{added}/-{deleted})"

        return {
            "status": "completed",
            "output": output,
            "operation": op_type,
            "path": relative_path,
            "added": added,
            "deleted": deleted,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "output": f"Patch failed for {relative_path or '(missing path)'}: {exc}",
            "operation": op_type or "unknown",
            "path": relative_path,
            "added": added,
            "deleted": deleted,
            "error": str(exc),
        }


def _resolve_writable_text_path(
    workspace: dict,
    relative_path: str,
    role: str,
    op_type: str,
) -> Path:
    path = resolve_mutable_path(workspace, relative_path)
    require_write_access(workspace, path, role, delete=op_type == "delete_file")
    if op_type == "delete_file":
        if path.exists() and path.is_dir():
            raise ValueError("delete_file can only delete files, not directories.")
        return path
    suffix = path.suffix.lower()
    if suffix not in PATCHABLE_SUFFIXES:
        supported = ", ".join(sorted(PATCHABLE_SUFFIXES))
        raise ValueError(
            f"Apply patch can only edit supported text files ({supported}). Got '{suffix or '(none)'}'."
        )
    return path


def _delete_file(path: Path, relative_path: str) -> int:
    if path.is_dir():
        raise ValueError("delete_file can only delete files, not directories.")
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {relative_path}")
    deleted = len(_read_text(path).splitlines())
    path.unlink()
    return deleted


def _read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _count_diff_lines(diff: str, op_type: str) -> tuple[int, int]:
    added = 0
    deleted = 0
    for line in diff.splitlines():
        if op_type == "create_file":
            if line.startswith("+"):
                added += 1
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            deleted += 1
    return added, deleted

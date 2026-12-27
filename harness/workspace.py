"""Prepare the task workspace and keep file access inside it."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def prepare_workspace(settings: dict) -> dict:
    root = Path(settings["workspace_dir"]).resolve()
    inputs = root / "inputs"
    work = root / "work"
    outputs = root / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    input_files: list[Path] = []
    for source in settings.get("document_paths") or []:
        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Input document not found: {source}")
        destination = inputs / source.name
        if _needs_copy(source, destination):
            shutil.copy2(source, destination)
        input_files.append(destination)

    if not input_files:
        input_files = sorted(path for path in inputs.iterdir() if path.is_file())

    return {
        "root": root,
        "inputs": inputs,
        "work": work,
        "outputs": outputs,
        "input_files": input_files,
    }


def resolve_workspace_path(workspace: dict, relative_path: str) -> Path:
    raw = (relative_path or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("Path is empty.")
    candidate = (workspace["root"] / raw).resolve()
    try:
        candidate.relative_to(workspace["root"])
    except ValueError as exc:
        raise ValueError(f"Path is outside the workspace: {relative_path}") from exc
    return candidate


def is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def reject_unsafe_relative_path(root: Path, relative_path: str) -> None:
    raw = (relative_path or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("Path is empty.")
    current = Path(root)
    for part in Path(raw).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            raise ValueError("Paths must stay inside the workspace.")
        current = current / part
        if is_link_or_junction(current):
            raise ValueError("Symbolic links are not allowed in file paths.")


def resolve_mutable_path(workspace: dict, relative_path: str) -> Path:
    reject_unsafe_relative_path(workspace["root"], relative_path)
    raw = (relative_path or "").strip().replace("\\", "/")
    unresolved = Path(workspace["root"]) / raw
    if is_link_or_junction(unresolved):
        raise ValueError("Symbolic links are not allowed in file paths.")
    return resolve_workspace_path(workspace, relative_path)


def require_known_role(role: str) -> str:
    if role not in {"main", "sub"}:
        raise ValueError("File writes require a known agent role.")
    return role


def require_write_access(
    workspace: dict,
    path: Path,
    role: str,
    *,
    delete: bool = False,
) -> None:
    require_known_role(role)
    if is_within(path, workspace["inputs"]):
        raise ValueError("inputs/ is read-only.")
    in_work = is_within(path, workspace["work"])
    in_outputs = is_within(path, workspace["outputs"])
    if not (in_work or in_outputs):
        raise ValueError("Writes are only allowed inside work/ or outputs/.")
    if role == "sub" and in_outputs:
        raise ValueError("Sub-agents can only write inside work/.")
    if delete and in_outputs:
        raise ValueError("Deleting files in outputs/ is not allowed.")
    if delete and not in_work:
        raise ValueError("delete_file is only allowed inside work/.")


def is_within(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _needs_copy(source: Path, destination: Path) -> bool:
    if not destination.is_file():
        return True
    source_stat = source.stat()
    destination_stat = destination.stat()
    return (
        source_stat.st_size != destination_stat.st_size
        or source_stat.st_mtime_ns > destination_stat.st_mtime_ns
    )

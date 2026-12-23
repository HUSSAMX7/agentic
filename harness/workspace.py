"""Prepare the task workspace and keep file access inside it."""

from __future__ import annotations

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

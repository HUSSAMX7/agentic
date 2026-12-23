"""Read documents with LlamaParse and cache the markdown."""

from __future__ import annotations

import hashlib
from pathlib import Path

TEXT_SUFFIXES = {".md", ".txt"}
PARSE_SUFFIXES = {
    ".pdf",
    ".docx",
    ".doc",
    ".pptx",
    ".ppt",
    ".xlsx",
    ".xls",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
    ".html",
    ".htm",
}


def read_document(path: str | Path, settings: dict) -> tuple[str, Path, bool]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"File not found: {source}")

    cache_file = cache_path(source, Path(settings["parse_cache_dir"]))
    if cache_file.is_file():
        return cache_file.read_text(encoding="utf-8"), cache_file, True

    suffix = source.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = source.read_text(encoding="utf-8")
    elif suffix in PARSE_SUFFIXES:
        text = parse_with_llamaparse(source, settings)
    else:
        supported = ", ".join(sorted(TEXT_SUFFIXES | PARSE_SUFFIXES))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {supported}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(text, encoding="utf-8")
    return text, cache_file, False


def cache_path(source: Path, cache_dir: Path) -> Path:
    stat = source.stat()
    key = f"{source}|{stat.st_mtime_ns}|{stat.st_size}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{source.stem}-{digest}.md"


def parse_with_llamaparse(path: Path, settings: dict) -> str:
    api_key = (settings.get("llama_parse_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("Missing LLAMA_PARSE_API_KEY.")

    from llama_cloud import LlamaCloud

    client = LlamaCloud(api_key=api_key)
    result = client.parsing.parse(
        upload_file=str(path),
        tier="agentic",
        version="latest",
        expand=["markdown_full"],
        timeout=900.0,
        verbose=True,
    )

    text = (result.markdown_full or "").strip()
    if not text and result.markdown and result.markdown.pages:
        pages = []
        for page in result.markdown.pages:
            page_text = getattr(page, "markdown", None) or ""
            if page_text.strip():
                pages.append(page_text.strip())
        text = "\n\n".join(pages).strip()
    if not text:
        status = getattr(getattr(result, "job", None), "status", "unknown")
        raise RuntimeError(f"LlamaParse returned empty text for {path.name} (status={status}).")
    return text + "\n"

from pathlib import Path

from harness.parse import cache_path, read_document


def test_read_document_uses_cached_markdown(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("first version", encoding="utf-8")
    settings = {"parse_cache_dir": tmp_path / "cache"}

    text, cache_file, from_cache = read_document(source, settings)
    assert text == "first version"
    assert from_cache is False
    assert cache_file.is_file()

    cache_file.write_text("cached text", encoding="utf-8")
    text, cached_again, from_cache = read_document(source, settings)
    assert from_cache is True
    assert text == "cached text"
    assert cached_again == cache_file


def test_read_document_refreshes_cache_when_source_changes(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("old", encoding="utf-8")
    settings = {"parse_cache_dir": tmp_path / "cache"}

    read_document(source, settings)
    source.write_text("new content", encoding="utf-8")

    text, _cache_file, from_cache = read_document(source, settings)
    assert from_cache is False
    assert text == "new content"


def test_cache_path_changes_when_source_changes(tmp_path: Path) -> None:
    source = tmp_path / "rfp.txt"
    source.write_text("one", encoding="utf-8")
    first = cache_path(source, tmp_path / "cache")
    source.write_text("two-changed", encoding="utf-8")
    second = cache_path(source, tmp_path / "cache")
    assert first != second
    assert first.suffix == ".md"


def test_read_document_parses_binary_files_once(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rfp.pdf"
    source.write_bytes(b"%PDF-fake")
    calls: list[Path] = []

    def fake_parse(path: Path, _settings: dict) -> str:
        calls.append(path)
        return "# parsed\n"

    monkeypatch.setattr("harness.parse.parse_with_llamaparse", fake_parse)
    settings = {"parse_cache_dir": tmp_path / "cache", "llama_parse_api_key": "llx-test"}

    text, cache_file, from_cache = read_document(source, settings)
    cached_text, _cached_file, cached = read_document(source, settings)

    assert text == "# parsed\n"
    assert from_cache is False
    assert cached is True
    assert cached_text == "# parsed\n"
    assert cache_file.is_file()
    assert calls == [source.resolve()]

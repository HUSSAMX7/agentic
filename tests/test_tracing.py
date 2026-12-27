from harness.tracing import tracing_enabled, tracing_status, wrap_client


def test_tracing_disabled_without_required_env(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_AGENT_ID", raising=False)
    monkeypatch.delenv("LANGSMITH_AGENT_ENVIRONMENT", raising=False)

    client = object()
    assert tracing_enabled() is False
    assert wrap_client(client) is client
    assert tracing_status().startswith("off")


def test_tracing_enabled_when_agent_destination_is_set(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test")
    monkeypatch.setenv("LANGSMITH_AGENT_ID", "agentic-harness")
    monkeypatch.setenv("LANGSMITH_AGENT_ENVIRONMENT", "local")

    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    assert tracing_enabled() is True
    assert "agentic-harness" in tracing_status()
    assert "https://api.smith.langchain.com" in tracing_status()

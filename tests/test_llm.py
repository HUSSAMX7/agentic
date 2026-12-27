import pytest

from harness.llm import create_response, stream_response


class FakeResponses:
    def __init__(self) -> None:
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs

        async def events():
            yield type("E", (), {"type": "response.output_text.delta", "delta": "Hi"})()
            usage = type(
                "U",
                (),
                {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
            )()
            response = type("R", (), {"usage": usage})()
            yield type("E", (), {"type": "response.completed", "response": response})()

        return events()


class FakeClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()


@pytest.mark.asyncio
async def test_stream_response_uses_responses_api_contract() -> None:
    client = FakeClient()
    history = [{"role": "user", "content": "hello"}]

    text, usage = await stream_response(
        client,  # type: ignore[arg-type]
        model="gpt-test",
        instructions="be helpful",
        history=history,
    )

    assert client.responses.kwargs == {
        "model": "gpt-test",
        "instructions": "be helpful",
        "input": history,
        "stream": True,
    }
    assert text == "Hi"
    assert usage == {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}


class FakePatchCall:
    type = "apply_patch_call"
    call_id = "call_patch"
    status = "completed"
    operation = {
        "type": "update_file",
        "path": "work/draft.md",
        "diff": "@@\n-قديم\n+جديد\n",
    }

    def model_dump(self, exclude_none: bool = True) -> dict:
        return {
            "type": self.type,
            "call_id": self.call_id,
            "status": self.status,
            "operation": self.operation,
        }


class FakeCreateResponses:
    def __init__(self) -> None:
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        usage = type("U", (), {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7})()
        return type(
            "R",
            (),
            {
                "output": [FakePatchCall()],
                "output_text": "",
                "usage": usage,
            },
        )()


@pytest.mark.asyncio
async def test_create_response_extracts_apply_patch_calls() -> None:
    client = type("C", (), {"responses": FakeCreateResponses()})()
    result = await create_response(
        client,  # type: ignore[arg-type]
        model="gpt-test",
        instructions="edit",
        history=[{"role": "user", "content": "update"}],
        tools=[{"type": "apply_patch"}],
    )

    assert client.responses.kwargs["tools"] == [{"type": "apply_patch"}]
    assert "reasoning" not in client.responses.kwargs
    assert result["function_calls"] == []
    assert result["apply_patch_calls"][0]["call_id"] == "call_patch"
    assert result["apply_patch_calls"][0]["operation"]["path"] == "work/draft.md"


@pytest.mark.asyncio
async def test_create_response_sends_reasoning_effort_when_set() -> None:
    client = type("C", (), {"responses": FakeCreateResponses()})()
    await create_response(
        client,  # type: ignore[arg-type]
        model="gpt-test",
        instructions="edit",
        history=[{"role": "user", "content": "update"}],
        reasoning_effort="high",
    )

    assert client.responses.kwargs["reasoning"] == {"effort": "high"}


@pytest.mark.asyncio
async def test_stream_response_sends_reasoning_effort_when_set() -> None:
    client = FakeClient()
    history = [{"role": "user", "content": "hello"}]

    await stream_response(
        client,  # type: ignore[arg-type]
        model="gpt-test",
        instructions="be helpful",
        history=history,
        reasoning_effort="high",
    )

    assert client.responses.kwargs["reasoning"] == {"effort": "high"}

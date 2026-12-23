import pytest

from harness.llm import stream_response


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

import pytest

from corecoder.runtime import (
    RuntimeHarness,
    RuntimeStatus,
)


class MockAgent:

    def chat(
        self,
        user_input,
        on_token=None,
        on_tool=None,
    ):
        if on_token:
            on_token("Hello")

        return "Hello World"


class FailedAgent:

    def chat(
        self,
        user_input,
        on_token=None,
        on_tool=None,
    ):
        raise RuntimeError("LLM failed")


def test_runtime_success():
    harness = RuntimeHarness(MockAgent())

    tokens = []

    result = harness.run(
        user_input="Hello",
        session_id="test-session",
        on_token=tokens.append,
    )

    assert result == "Hello World"
    assert tokens == ["Hello"]


def test_runtime_failure():
    harness = RuntimeHarness(FailedAgent())

    with pytest.raises(RuntimeError):
        harness.run(
            user_input="Hello",
            session_id="test-session",
        )
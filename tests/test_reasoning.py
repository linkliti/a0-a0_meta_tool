from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, override

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SIBLING_MODULE = "usr.plugins.a0_meta_tool.tests.test_meta_tool"


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if SIBLING_MODULE not in sys.modules:
    sys.modules[SIBLING_MODULE] = _load(
        PLUGIN_ROOT / "tests" / "test_meta_tool.py", "test_meta_tool"
    )

import models
from agent import Agent
from helpers import history, litellm_transport
from helpers.llm_result import LLMResult
from usr.plugins.a0_meta_tool.helpers import meta_tool
from usr.plugins.a0_meta_tool.tests.test_meta_tool import (
    ENVELOPE,
    LS_OUTPUT,
    FakeProvider,
    FakeStream,
    Sink,
    a0_chunks,
    bare,
    chat_model,
    native_pair,
    prepared_turn,
    provider,
    responses_events,
    scratch,
    seed_call,
    tool_result_text,
    turn,
    user,
)

__all__ = ["bare", "provider", "scratch"]

SEALED = "Readable\n__ENCRYPTED_REASONING__id=rs_1\nopaque"


def chunks(*deltas: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"choices": [{"delta": delta}]} for delta in deltas]


class FailingStream(FakeStream):
    @override
    async def __anext__(self) -> Any:
        if self.reads == len(self.chunks):
            raise RuntimeError("stream broke")
        return await super().__anext__()


class StoppingSink(Sink):
    @override
    async def __call__(self, delta: str, full: str) -> str:
        await super().__call__(delta, full)
        return full


async def answered(
    provider: FakeProvider,
    scratch: Agent,
    chunks: list[Any],
    model: models.LiteLLMChatWrapper | None = None,
) -> LLMResult:
    result, _ = await turn(
        scratch,
        provider,
        chunks,
        model=model or chat_model(a0_reuse_reasoning=True),
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)
    return result


async def broken(provider: FakeProvider, scratch: Agent, chunks: list[Any]) -> None:
    provider.streams.append(FailingStream(chunks))
    with pytest.raises(RuntimeError):
        await turn(scratch, provider, [], model=chat_model(a0_reuse_reasoning=True))


async def stored(
    provider: FakeProvider, scratch: Agent, *answers: tuple[str, str]
) -> None:
    for index, (text, reasoning) in enumerate(answers):
        user(scratch, f"q{index}")
        await answered(
            provider, scratch, chunks({"reasoning_content": reasoning, "content": text})
        )


async def requested(
    provider: FakeProvider, scratch: Agent, *turns: tuple[bool, str]
) -> list[Any]:
    scratch.history = history.History(scratch)
    for ai, text in turns:
        if ai:
            scratch.hist_add_ai_response(text)
        else:
            user(scratch, text)
    await answered(provider, scratch, chunks({"content": "ok"}))
    return provider.requests[-1]["messages"]


async def tap_call(messages: list[dict[str, Any]], stream: bool = True) -> Any:
    return await getattr(litellm_transport, "acompletion")(
        model="test", messages=messages, stream=stream, a0_reuse_reasoning=True
    )


@pytest.mark.asyncio
async def test_reasoning_comes_back_on_the_next_request(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await answered(
        provider,
        scratch,
        chunks(
            {"reasoning_content": "think ", "encrypted_reasoning": {"id": "rs_1"}},
            {"content": "42"},
        ),
    )
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assistant = provider.requests[1]["messages"][2]
    assert assistant["reasoning_content"] == "think "
    assert assistant["encrypted_reasoning"] == {"id": "rs_1"}
    assert "a0_reuse_reasoning" not in provider.requests[1]


@pytest.mark.asyncio
async def test_sealed_payload_is_replayed_verbatim(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    first = await answered(
        provider,
        scratch,
        chunks(
            {"reasoning_content": SEALED[:12]},
            {"reasoning_content": SEALED[12:]},
            {"content": "42"},
        ),
    )
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assert first.reasoning == "Readable\n"
    assert provider.requests[1]["messages"][2]["reasoning_content"] == SEALED


@pytest.mark.asyncio
async def test_a_tool_call_turn_is_keyed_by_its_replayed_text(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    first = await answered(
        provider,
        scratch,
        [
            {
                "choices": [
                    {
                        "delta": {
                            "reasoning_content": "think",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "response",
                                        "arguments": '{"tool_args": {}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ],
    )
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assert first.function_calls
    assert provider.requests[1]["messages"][2]["reasoning_content"] == "think"


@pytest.mark.asyncio
async def test_a_native_a0_pair_gets_its_reasoning_back(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await turn(
        scratch,
        provider,
        [*chunks({"reasoning_content": "think"}), *a0_chunks("call_1")],
        model=chat_model(a0_reuse_reasoning=True),
    )
    seed_call(scratch, "call_1", ENVELOPE, LS_OUTPUT)
    user(scratch, "add 3")
    await answered(provider, scratch, a0_chunks("call_2"))

    call, result = native_pair(
        "call_1", ENVELOPE, tool_result_text("code_execution_tool", LS_OUTPUT)
    )
    sent = provider.requests[1]["messages"]
    assert sent[2] == {**call, "reasoning_content": "think"}
    assert sent[3] == result


@pytest.mark.asyncio
async def test_a_stream_the_framework_stops_early_keeps_its_reasoning(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await turn(
        scratch,
        provider,
        chunks({"reasoning_content": "think"}, {"content": "42"}),
        model=chat_model(a0_reuse_reasoning=True),
        sink=StoppingSink(),
    )
    scratch.hist_add_ai_response("42")
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assert provider.requests[1]["messages"][2]["reasoning_content"] == "think"


@pytest.mark.asyncio
async def test_edited_history_gets_no_reasoning(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await turn(
        scratch,
        provider,
        chunks({"reasoning_content": "think", "content": "42"}),
        model=chat_model(a0_reuse_reasoning=True),
    )
    scratch.hist_add_ai_response("43")
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assert "reasoning_content" not in provider.requests[1]["messages"][2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (None, False),
        (False, False),
        ("false", False),
        (True, True),
        ("true", True),
        (1, True),
    ],
)
async def test_the_flag_gates_replay(
    provider: FakeProvider, scratch: Agent, flag: Any, expected: bool
) -> None:
    model = chat_model(**({} if flag is None else {"a0_reuse_reasoning": flag}))
    user(scratch, "17+25?")
    await answered(
        provider,
        scratch,
        chunks({"reasoning_content": "think", "content": "42"}),
        model,
    )
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}), model)

    assistant = provider.requests[1]["messages"][2]
    assert ("reasoning_content" in assistant) is expected
    assert "a0_reuse_reasoning" not in provider.requests[1]


@pytest.mark.asyncio
async def test_without_a_turn_nothing_is_stored(provider: FakeProvider) -> None:
    provider.answer(chunks({"reasoning_content": "think", "content": "42"}))
    await tap_call([{"role": "user", "content": "17+25?"}])
    provider.answer(chunks({"content": "45"}))
    await tap_call(
        [
            {"role": "user", "content": "17+25?"},
            {"role": "assistant", "content": "42"},
            {"role": "user", "content": "add 3"},
        ]
    )

    assert "reasoning_content" not in provider.requests[1]["messages"][1]
    assert "a0_reuse_reasoning" not in provider.requests[1]


@pytest.mark.asyncio
async def test_another_model_gets_nothing(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await answered(
        provider, scratch, chunks({"reasoning_content": "think", "content": "42"})
    )
    user(scratch, "add 3")
    await answered(
        provider,
        scratch,
        chunks({"content": "45"}),
        models.LiteLLMChatWrapper(
            model="other",
            provider="openai",
            model_config=None,
            a0_reuse_reasoning=True,
        ),
    )

    assert "reasoning_content" not in provider.requests[1]["messages"][2]


@pytest.mark.asyncio
async def test_a_broken_stream_stores_nothing(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await broken(
        provider, scratch, chunks({"reasoning_content": "think", "content": "42"})
    )
    scratch.hist_add_ai_response("42")
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}))

    assert "reasoning_content" not in provider.requests[1]["messages"][2]


@pytest.mark.asyncio
async def test_marked_content_blocks_match(
    provider: FakeProvider, scratch: Agent
) -> None:
    model = chat_model("anthropic", a0_reuse_reasoning=True)
    user(scratch, "17+25?")
    await answered(
        provider,
        scratch,
        chunks({"reasoning_content": "think", "content": "42"}),
        model,
    )
    user(scratch, "add 3")
    await turn(
        scratch, provider, chunks({"content": "45"}), model=model, explicit_caching=True
    )

    assistant = provider.requests[1]["messages"][2]
    assert assistant["content"] == [
        {"type": "text", "text": "42", "cache_control": {"type": "ephemeral"}}
    ]
    assert assistant["reasoning_content"] == "think"


@pytest.mark.asyncio
async def test_the_flag_never_reaches_a_responses_request(
    provider: FakeProvider, scratch: Agent
) -> None:
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE),
        model=chat_model(a0_api_mode="responses", a0_reuse_reasoning=True),
    )

    assert "a0_reuse_reasoning" not in provider.requests[0]


@pytest.mark.asyncio
async def test_a_long_chat_keeps_its_oldest_turn(
    provider: FakeProvider, scratch: Agent
) -> None:
    for index in range(100):
        user(scratch, f"q{index}")
        await answered(
            provider,
            scratch,
            chunks(
                {"reasoning_content": f"think {index}", "content": f"answer {index}"}
            ),
        )
    sent = await requested(
        provider,
        scratch,
        (False, "q0"),
        (True, "answer 0"),
        (False, "q1"),
        (True, "answer 1"),
        (False, "more"),
    )

    assert sent[2]["reasoning_content"] == "think 0"
    assert sent[4]["reasoning_content"] == "think 1"


@pytest.mark.asyncio
async def test_replay_resumes_after_a_trimmed_history(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "q")
    await answered(
        provider, scratch, chunks({"reasoning_content": "old", "content": "42"})
    )
    for index in range(20):
        user(scratch, f"f{index}")
        await answered(provider, scratch, chunks({"content": f"filler {index}"}))
    scratch.history = history.History(scratch)
    user(scratch, "q")
    await answered(
        provider, scratch, chunks({"reasoning_content": "fresh", "content": "later"})
    )
    user(scratch, "more")
    await answered(provider, scratch, chunks({"content": "done"}))

    assert provider.requests[-1]["messages"][2]["reasoning_content"] == "fresh"


@pytest.mark.asyncio
async def test_the_extras_tail_is_passed_through(
    provider: FakeProvider, scratch: Agent
) -> None:
    user(scratch, "17+25?")
    await answered(
        provider, scratch, chunks({"reasoning_content": "think", "content": "42"})
    )
    user(scratch, "add 3")
    await prepared_turn(
        scratch,
        provider,
        chunks({"content": "45"}),
        model=chat_model(a0_reuse_reasoning=True),
    )

    sent = provider.requests[1]["messages"]
    assert sent[1] == {"role": "user", "content": "17+25?"}
    assert set(sent[-1]) == {"role", "content"}
    assert sent[-1]["role"] == "user"
    assert "[EXTRAS]" in sent[-1]["content"]
    assert sent[2]["reasoning_content"] == "think"


@pytest.mark.asyncio
async def test_a_replaced_turn_cannot_claim_a_later_message(
    provider: FakeProvider, scratch: Agent
) -> None:
    await stored(provider, scratch, ("Done.", "old"), ("Done.", "new"))
    sent = await requested(
        provider, scratch, (False, "q"), (True, "Done."), (False, "more")
    )

    assert sent[2]["reasoning_content"] == "new"


@pytest.mark.asyncio
async def test_a_summary_quoting_the_turn_gets_no_reasoning(
    provider: FakeProvider, scratch: Agent
) -> None:
    await stored(provider, scratch, ("OK", "think"))
    sent = await requested(
        provider,
        scratch,
        (False, "q"),
        (True, "The assistant replied: OK."),
        (False, "more"),
    )

    assert "reasoning_content" not in sent[2]


@pytest.mark.asyncio
async def test_an_unmatched_turn_does_not_stop_older_ones(
    provider: FakeProvider, scratch: Agent
) -> None:
    await stored(provider, scratch, ("first", "r1"), ("second", "r2"), ("third", "r3"))
    sent = await requested(
        provider,
        scratch,
        (False, "q0"),
        (True, "first"),
        (False, "q1"),
        (True, "second"),
        (False, "q2"),
        (True, "<masked third>"),
        (False, "q3"),
    )

    assert sent[2]["reasoning_content"] == "r1"
    assert sent[4]["reasoning_content"] == "r2"
    assert "reasoning_content" not in sent[6]


@pytest.mark.asyncio
async def test_a_complete_response_is_stored_and_replayed(
    provider: FakeProvider, scratch: Agent
) -> None:
    provider.streams.append(
        SimpleNamespace(
            choices=[
                SimpleNamespace(message={"reasoning_content": "think", "content": "42"})
            ]
        )
    )
    token = meta_tool.activate(meta_tool.MetaTurn(sink=Sink(), agent=scratch))
    try:
        await tap_call([{"role": "user", "content": "17+25?"}], stream=False)
        provider.answer(chunks({"content": "45"}))
        await tap_call(
            [
                {"role": "user", "content": "17+25?"},
                {"role": "assistant", "content": "42"},
                {"role": "user", "content": "add 3"},
            ]
        )
    finally:
        meta_tool.deactivate(token)

    assert provider.requests[1]["messages"][1]["reasoning_content"] == "think"


@pytest.mark.asyncio
async def test_the_switched_off_meta_tool_still_stores_and_replays(
    provider: FakeProvider, scratch: Agent
) -> None:
    model = chat_model(a0_meta_tool=False, a0_reuse_reasoning=True)
    user(scratch, "17+25?")
    await answered(
        provider,
        scratch,
        chunks({"reasoning_content": "think", "content": "42"}),
        model,
    )
    user(scratch, "add 3")
    await answered(provider, scratch, chunks({"content": "45"}), model)

    request = provider.requests[1]
    assert request["messages"][2]["reasoning_content"] == "think"
    assert "tools" not in request
    assert "tool_choice" not in request
    assert "a0_reuse_reasoning" not in request

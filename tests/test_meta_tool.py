from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast, override

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
HELPER_MODULE = "usr.plugins.a0_meta_tool.helpers.meta_tool"
DISPATCH_MODULE = "usr.plugins.a0_meta_tool.helpers.dispatch"
REASONING_MODULE = "usr.plugins.a0_meta_tool.helpers.reasoning"
HOOK_PATH = (
    PLUGIN_ROOT
    / "extensions"
    / "python"
    / "chat_model_call_before"
    / "_10_a0_meta_tool.py"
)
INIT_PATH = PLUGIN_ROOT / "extensions" / "python" / "agent_init" / "_20_a0_meta_tool.py"
GREETING_PATH = (
    PLUGIN_ROOT / "extensions" / "python" / "agent_init" / "_10_initial_message.py"
)
LOG_PATH = (
    PLUGIN_ROOT
    / "extensions"
    / "python"
    / "message_loop_result"
    / "_45_a0_meta_tool.py"
)
GREETING_HOOK_PATH = (
    PLUGIN_ROOT
    / "extensions"
    / "python"
    / "message_loop_prompts_after"
    / "_95_a0_meta_tool.py"
)
PROMPT_HOOK_PATH = (
    PLUGIN_ROOT
    / "extensions"
    / "python"
    / "_functions"
    / "agent"
    / "Agent"
    / "read_prompt"
    / "end"
    / "_30_a0_meta_tool.py"
)
TOOL_NAMES = ["code_execution_tool", "response"]
SYSTEM = {"role": "system", "content": "SYSTEM"}


def _agent_zero_root() -> Path | None:
    from_env = os.environ.get("A0_ROOT")
    if from_env:
        return Path(from_env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "agent.py").is_file():
            return parent
    return None


ROOT = _agent_zero_root()
if ROOT is None:
    pytest.skip("no Agent Zero root; set A0_ROOT", allow_module_level=True)
sys.path.insert(0, str(ROOT))

import agent as agent_module
import models
from agent import Agent, AgentConfig, AgentContextType, LoopData
from helpers import (
    cache,
    extension,
    extract_tools,
    files,
    history,
    litellm_transport,
    mcp_handler,
    subagents,
    tool_policy,
)
from helpers.errors import HandledException
from helpers.llm_result import (
    LLMResult,
    function_call_output_item,
    result_from_metadata,
)
from helpers.log import Log
from helpers.tool import Response, Tool
from langchain_core.messages import SystemMessage


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.modules[REASONING_MODULE] = _load(
    PLUGIN_ROOT / "helpers" / "reasoning.py", "a0_meta_tool_reasoning"
)
meta_tool = _load(PLUGIN_ROOT / "helpers" / "meta_tool.py", "a0_meta_tool_helpers")
sys.modules[HELPER_MODULE] = meta_tool
sys.modules[DISPATCH_MODULE] = _load(
    PLUGIN_ROOT / "helpers" / "dispatch.py", "a0_meta_tool_dispatch"
)
hook = _load(HOOK_PATH, "a0_meta_tool_hook")
init = _load(INIT_PATH, "a0_meta_tool_init")
log_view = _load(LOG_PATH, "a0_meta_tool_log")
view = _load(GREETING_HOOK_PATH, "a0_meta_tool_greeting_hook")
prompt_view = _load(PROMPT_HOOK_PATH, "a0_meta_tool_prompt_hook")
main_prompt = _load(
    ROOT / "extensions" / "python" / "system_prompt" / "_10_main_prompt.py",
    "a0_main_prompt",
)
sys.modules.setdefault(
    "usr.plugins.a0_meta_tool.tests.test_meta_tool", sys.modules[__name__]
)
FRAMEWORK_PARALLEL_PROMPT = ROOT / "prompts" / "agent.system.tool.parallel.md"

INNER_CALLS: list[dict[str, Any]] = []
LS_ARGS = {"runtime": "terminal", "code": "ls"}
LS_OUTPUT = "ran " + json.dumps(LS_ARGS, sort_keys=True)


def envelope(headline: str, code: str) -> str:
    return json.dumps(
        {
            "thoughts": [f"{headline}."],
            "headline": headline,
            "tool_name": "code_execution_tool",
            "tool_args": {"runtime": "terminal", "code": code},
        }
    )


def pieces(text: str) -> list[str]:
    return [text[start : start + 24] for start in range(0, len(text), 24)]


def streamed(parts: list[str], first_read: int) -> list[tuple[int, str, str]]:
    seen: list[tuple[int, str, str]] = []
    accumulated = ""
    for offset, piece in enumerate(parts):
        accumulated += piece
        seen.append((first_read + offset, piece, accumulated))
    return seen


ENVELOPE = envelope("Listing files", "ls")
PIECES = pieces(ENVELOPE)


def tool_call_chunk(
    piece: str = "", *, name: str = "", call_id: str = "call_1"
) -> dict[str, Any]:
    call: dict[str, Any] = {
        "index": 0,
        "type": "function",
        "function": {"arguments": piece},
    }
    if name:
        call["function"]["name"] = name
        call["id"] = call_id
    return {
        "choices": [
            {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}
        ]
    }


def content_chunk(
    text: str = "", *, finish_reason: str | None = None
) -> dict[str, Any]:
    return {
        "choices": [
            {"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}
        ]
    }


def a0_chunks(
    call_id: str = "call_1", arguments: str = ENVELOPE
) -> list[dict[str, Any]]:
    return [
        tool_call_chunk(name="a0", call_id=call_id),
        *[tool_call_chunk(piece) for piece in pieces(arguments)],
        content_chunk(finish_reason="tool_calls"),
    ]


class Event(str, Enum):
    OUTPUT_ITEM_ADDED = "response.output_item.added"
    OUTPUT_ITEM_DONE = "response.output_item.done"
    ARGUMENTS_DELTA = "response.function_call_arguments.delta"
    ARGUMENTS_DONE = "response.function_call_arguments.done"
    OUTPUT_TEXT_DELTA = "response.output_text.delta"
    COMPLETED = "response.completed"


def call_item(call_id: str, arguments: str, name: str = "a0") -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


REASONING_ITEM = {
    "type": "reasoning",
    "id": "rs_1",
    "status": "completed",
    "summary": [{"type": "summary_text", "text": "Listing the files."}],
}


def responses_events(
    arguments: str,
    call_id: str = "call_r1",
    response_id: str = "resp_1",
    *,
    deltas: bool = True,
    reasoning: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    item = call_item(call_id, arguments)
    index = 1 if reasoning else 0
    events: list[dict[str, Any]] = []
    if reasoning:
        events += [
            {"type": Event.OUTPUT_ITEM_ADDED, "output_index": 0, "item": reasoning},
            {"type": Event.OUTPUT_ITEM_DONE, "output_index": 0, "item": reasoning},
        ]
    events.append(
        {
            "type": Event.OUTPUT_ITEM_ADDED,
            "output_index": index,
            "item": {**item, "arguments": ""},
        }
    )
    if deltas:
        events += [
            {
                "type": Event.ARGUMENTS_DELTA,
                "item_id": item["id"],
                "output_index": index,
                "delta": piece,
            }
            for piece in pieces(arguments)
        ]
        events.append(
            {
                "type": Event.ARGUMENTS_DONE,
                "item_id": item["id"],
                "output_index": index,
                "name": item["name"],
                "arguments": arguments,
            }
        )
    events += [
        {"type": Event.OUTPUT_ITEM_DONE, "output_index": index, "item": item},
        {
            "type": Event.COMPLETED,
            "response": {
                "id": response_id,
                "output": ([reasoning] if reasoning else []) + [item],
            },
        },
    ]
    return events


def text_events(text: str, response_id: str = "resp_text") -> list[dict[str, Any]]:
    return [
        {
            "type": Event.OUTPUT_TEXT_DELTA,
            "item_id": "msg_1",
            "output_index": 0,
            "delta": piece,
        }
        for piece in (text[:5], text[5:])
    ] + [
        {
            "type": Event.COMPLETED,
            "response": {
                "id": response_id,
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ],
            },
        }
    ]


class FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self.chunks: list[Any] = chunks
        self.reads: int = 0

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> Any:
        if self.reads == len(self.chunks):
            raise StopAsyncIteration
        chunk = self.chunks[self.reads]
        self.reads += 1
        return chunk


class ResponsesNotFound(Exception):
    status_code: int = 404

    def __init__(self) -> None:
        super().__init__("POST /v1/responses is not supported by this gateway")


class ChoiceRejected(Exception):
    status_code: int = 400

    def __init__(self) -> None:
        super().__init__(
            'tool_choice: type "tool" and "any" are not supported for this model.'
        )


class OtherRejection(Exception):
    status_code: int = 400

    def __init__(self) -> None:
        super().__init__("context length exceeded")


class FakeProvider:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.streams: list[Any] = []
        self.responses_error: Exception | None = None
        self.choice_rejection: Exception | None = None

    def answer(self, chunks: list[Any]) -> FakeStream:
        stream = FakeStream(chunks)
        self.streams.append(stream)
        return stream

    async def acompletion(self, **kwargs: Any) -> FakeStream:
        return self._next(kwargs)

    async def aresponses(self, **kwargs: Any) -> FakeStream:
        self.requests.append(dict(kwargs))
        if self.responses_error is not None:
            raise self.responses_error
        if self.choice_rejection is not None and "tool_choice" in kwargs:
            raise self.choice_rejection
        return self.streams.pop(0)

    def _next(self, kwargs: dict[str, Any]) -> FakeStream:
        self.requests.append(dict(kwargs))
        if self.choice_rejection is not None and "tool_choice" in kwargs:
            raise self.choice_rejection
        return self.streams.pop(0)


class ScratchContext:
    def __init__(self) -> None:
        self.id: str = "a0-meta-tool-test"
        self.data: dict[str, Any] = {}
        self.paused: bool = False
        self.log: Log = Log()
        self.type: AgentContextType = AgentContextType.USER

    def get_data(self, key: str) -> Any:
        return self.data.get(key)


class RecordingTool(Tool):
    @override
    async def execute(self, **kwargs: Any) -> Response:
        INNER_CALLS.append(kwargs)
        return Response(
            message="ran " + json.dumps(kwargs, sort_keys=True), break_loop=False
        )


class FinishingTool(Tool):
    @override
    async def before_execution(self, **kwargs: Any) -> None:
        pass

    @override
    async def execute(self, **kwargs: Any) -> Response:
        return Response(message="done", break_loop=True)

    @override
    async def after_execution(self, response: Response, **kwargs: Any) -> None:
        pass


def serve_tools(agent: Agent, tools: dict[str, type[Tool]]) -> None:
    def get_tool(
        name: str,
        method: str | None,
        args: dict[str, Any],
        message: str,
        loop_data: LoopData | None,
        **kwargs: Any,
    ) -> Tool | None:
        cls = tools.get(name)
        if cls is None:
            return None
        return cls(
            agent=agent,
            name=name,
            method=method,
            args=args,
            message=message,
            loop_data=loop_data,
            **kwargs,
        )

    agent.get_tool = cast(Any, get_tool)


def make_agent() -> Agent:
    agent = object.__new__(Agent)
    agent.agent_name = "A0"
    agent.number = 0
    agent.data = {Agent.DATA_NAME_RESPONSES_TOOL_NAME_MAP: {}}
    agent.context = cast(Any, ScratchContext())
    agent.config = AgentConfig(mcp_servers="")
    agent.loop_data = LoopData()
    agent.history = history.History(agent)
    agent.intervention = None
    serve_tools(
        agent, {"code_execution_tool": RecordingTool, "response": FinishingTool}
    )
    return agent


def a0_call(call_id: str, arguments: str | dict[str, Any]) -> LLMResult:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return LLMResult.from_chat(
        response="",
        output_items=[
            {
                "type": "function_call",
                "id": call_id,
                "call_id": call_id,
                "name": "a0",
                "arguments": raw,
            }
        ],
    )


def responses_result(call_id: str, arguments: str) -> LLMResult:
    return LLMResult.from_response(
        {"id": f"resp_{call_id}", "output": [call_item(call_id, arguments)]}
    )


def user(agent: Agent, text: str) -> None:
    agent.hist_add_message(False, content=text)


def seed_call(agent: Agent, call_id: str, arguments: str, output: str | None = None):
    result = a0_call(call_id, arguments)
    agent.hist_add_ai_response(result.response, llm_result=result)
    if output is not None:
        agent.hist_add_tool_result(
            "code_execution_tool",
            output,
            _responses_output_item=function_call_output_item(call_id, output),
        )


def tool_result_text(tool: str, output: str) -> str:
    return json.dumps(
        {"tool_name": tool, "tool_result": output},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def prompt_text(name: str, **values: str) -> str:
    text = (
        (PLUGIN_ROOT / "prompts" / f"a0_meta_tool.{name}.md")
        .read_text(encoding="utf-8")
        .strip()
    )
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def result_records(agent: Agent) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    records = []
    for message in agent.history.all_messages():
        if message.ai or not isinstance(message.content, dict):
            continue
        result = result_from_metadata(message.metadata)
        records.append((message.content, result.input_items if result else []))
    return records


@pytest.fixture
def bare(monkeypatch: pytest.MonkeyPatch) -> Agent:
    async def dispatch(point: str, agent: Agent | None = None, **kwargs: Any) -> None:
        if point == "chat_model_call_before":
            hook.A0MetaTool(agent=agent).execute(**kwargs)

    INNER_CALLS.clear()
    monkeypatch.setattr(extension, "call_extensions_async", dispatch)
    monkeypatch.setattr(extension, "call_extensions_sync", lambda *a, **k: None)
    monkeypatch.setattr(extension, "_get_extension_classes", lambda *a, **k: [])
    monkeypatch.setattr(
        agent_module, "build_responses_function_tools", lambda agent: ([], {})
    )
    monkeypatch.setattr(hook, "available_tool_names", lambda agent: TOOL_NAMES)
    monkeypatch.setattr(meta_tool, "available_tool_names", lambda agent: TOOL_NAMES)
    monkeypatch.setattr(
        mcp_handler.MCPConfig,
        "get_instance",
        lambda: SimpleNamespace(get_tool=lambda *a, **k: None),
    )
    return make_agent()


@pytest.fixture
def scratch(bare: Agent) -> Agent:
    init.A0MetaToolInit(agent=bare).execute()
    return bare


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    search = subagents.get_paths

    def get_paths(agent: Any, *subpaths: str, **kwargs: Any) -> list[str]:
        return [str(PLUGIN_ROOT / "prompts"), *search(agent, *subpaths, **kwargs)]

    monkeypatch.setattr(subagents, "get_paths", get_paths)


@pytest.fixture
def prompted(monkeypatch: pytest.MonkeyPatch, scratch: Agent) -> Agent:
    async def dispatch(point: str, agent: Agent | None = None, **kwargs: Any) -> None:
        if point == "chat_model_call_before":
            hook.A0MetaTool(agent=agent).execute(**kwargs)
        elif point == "message_loop_prompts_after":
            view.A0MetaToolGreeting(agent=agent).execute(**kwargs)
        elif point == "system_prompt" and agent is not None:
            await main_prompt.MainPrompt(agent=agent).execute(**kwargs)

    def dispatch_sync(point: str, agent: Agent | None = None, **kwargs: Any) -> None:
        if point.endswith("Agent/read_prompt/end"):
            prompt_view.A0MetaToolSystemPrompt(agent=agent).execute(**kwargs)

    monkeypatch.setattr(extension, "call_extensions_async", dispatch)
    monkeypatch.setattr(extension, "call_extensions_sync", dispatch_sync)
    return scratch


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeProvider]:
    fake = FakeProvider()
    meta_tool.uninstall_stream_tap()
    litellm_transport.clear_transport_capability_cache()
    meta_tool.forget_choice_rejections()
    monkeypatch.setattr(litellm_transport, "acompletion", fake.acompletion)
    monkeypatch.setattr(litellm_transport, "aresponses", fake.aresponses)
    meta_tool.install_stream_tap()
    yield fake
    meta_tool.uninstall_stream_tap()


def chat_model(provider: str = "openai", **kwargs: Any) -> models.LiteLLMChatWrapper:
    return models.LiteLLMChatWrapper(
        model="test", provider=provider, model_config=None, **kwargs
    )


class Sink:
    def __init__(self) -> None:
        self.seen: list[tuple[int, str, str]] = []
        self.stream: FakeStream = FakeStream([])

    async def __call__(self, delta: str, full: str) -> Any:
        reads = self.stream.reads
        self.seen.append((reads, delta, full))


class StoppingSink(Sink):
    @override
    async def __call__(self, delta: str, full: str) -> str | None:
        await super().__call__(delta, full)
        return (
            full.strip()
            if extract_tools.extract_tool_request(full) is not None
            else None
        )


async def reasoning(_delta: str, _full: str) -> None:
    pass


async def context_text(
    agent: Agent, model: models.LiteLLMChatWrapper, monkeypatch: pytest.MonkeyPatch
) -> str:
    monkeypatch.setattr(agent, "get_chat_model", lambda: model)
    agent.loop_data = LoopData()
    await Agent.prepare_prompt(agent, agent.loop_data)
    window = agent.get_data(Agent.DATA_NAME_CTX_WINDOW)
    return str(window["text"]) if isinstance(window, dict) else ""


async def prompted_turn(
    agent: Agent,
    provider: FakeProvider,
    chunks: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: models.LiteLLMChatWrapper | None = None,
    protocol: str = "",
) -> tuple[LLMResult, Sink]:
    monkeypatch.setattr(agent, "get_chat_model", lambda: model or chat_model())
    agent.loop_data = LoopData()
    if protocol:
        agent.loop_data.protocol_temporary["rules"] = protocol
    messages = await Agent.prepare_prompt(agent, agent.loop_data)
    sink = Sink()
    sink.stream = provider.answer(chunks)
    result = await Agent.call_chat_model_turn(
        agent,
        messages=messages,
        response_callback=sink,
        reasoning_callback=reasoning,
        explicit_caching=False,
    )
    return result, sink


async def turn(
    agent: Agent,
    provider: FakeProvider,
    chunks: list[Any],
    *,
    model: models.LiteLLMChatWrapper | None = None,
    sink: Sink | None = None,
    system: str = "SYSTEM",
    explicit_caching: bool = False,
    protocol: str = "",
) -> tuple[LLMResult, Sink]:
    agent.get_chat_model = cast(Any, lambda: model or chat_model())
    agent.loop_data.history_output = agent.history.output()
    view.A0MetaToolGreeting(agent=agent).execute(loop_data=agent.loop_data)
    records: Any = agent.loop_data.history_output
    if protocol:
        records = [{"ai": False, "content": protocol}, *records]
    sink = sink or Sink()
    sink.stream = provider.answer(chunks)
    result = await Agent.call_chat_model_turn(
        agent,
        messages=[
            SystemMessage(content=system),
            *history.output_langchain(records),
        ],
        response_callback=sink,
        reasoning_callback=reasoning,
        explicit_caching=explicit_caching,
    )
    return result, sink


async def prepared_turn(
    agent: Agent,
    provider: FakeProvider,
    chunks: list[Any],
    *,
    model: models.LiteLLMChatWrapper,
) -> tuple[LLMResult, Sink]:
    agent.get_chat_model = cast(Any, lambda: model)
    prompt = await Agent.prepare_prompt(agent, agent.loop_data)
    sink = Sink()
    sink.stream = provider.answer(chunks)
    result = await Agent.call_chat_model_turn(
        agent,
        messages=prompt,
        response_callback=sink,
        reasoning_callback=reasoning,
        explicit_caching=False,
    )
    return result, sink


async def answered_turn(
    agent: Agent,
    provider: FakeProvider,
    *,
    model: models.LiteLLMChatWrapper | None = None,
    explicit_caching: bool = False,
) -> list[dict[str, Any]]:
    await turn(
        agent,
        provider,
        a0_chunks(call_id="call_2"),
        model=model,
        explicit_caching=explicit_caching,
    )
    return provider.requests[0]["messages"]


def native_pair(
    call_id: str, arguments: str, result: str, marked: bool = False
) -> list[dict[str, Any]]:
    tool_message: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": call_id,
        "content": result,
    }
    if marked:
        tool_message["cache_control"] = {"type": "ephemeral"}
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "a0", "arguments": arguments},
                }
            ],
        },
        tool_message,
    ]


REQUIRED = ["headline", "thoughts", "tool_args", "tool_name"]


@pytest.mark.asyncio
async def test_chat_request_carries_one_required_a0_tool(
    provider: FakeProvider, scratch: Agent
):
    await turn(scratch, provider, a0_chunks())

    request = provider.requests[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["a0"]
    assert request["tool_choice"] == "required"
    assert request["parallel_tool_calls"] is False
    parameters = request["tools"][0]["function"]["parameters"]
    assert sorted(parameters["required"]) == REQUIRED
    assert parameters["additionalProperties"] is False
    assert parameters["properties"]["tool_name"]["enum"] == TOOL_NAMES


@pytest.mark.asyncio
async def test_chat_argument_deltas_reach_the_sink_as_they_stream(
    provider: FakeProvider, scratch: Agent
):
    chunks = a0_chunks()
    _, sink = await turn(scratch, provider, chunks)

    assert sink.seen == streamed(PIECES, first_read=2)
    assert sink.stream.reads == len(chunks)


@pytest.mark.asyncio
async def test_chat_turn_reads_the_whole_stream_even_when_the_sink_stops(
    provider: FakeProvider, scratch: Agent
):
    chunks = a0_chunks()
    result, sink = await turn(scratch, provider, chunks, sink=StoppingSink())

    assert sink.stream.reads == len(chunks)
    assert [
        (call.name, call.call_id, call.arguments) for call in result.function_calls
    ] == [("a0", "call_1", json.loads(ENVELOPE))]


@pytest.mark.asyncio
async def test_chat_text_only_stream_reaches_the_sink_unchanged(
    provider: FakeProvider, scratch: Agent
):
    result, sink = await turn(
        scratch,
        provider,
        [
            content_chunk("Hello"),
            content_chunk(" world"),
            content_chunk(finish_reason="stop"),
        ],
    )

    assert [(delta, full) for _, delta, full in sink.seen] == [
        ("Hello", "Hello"),
        (" world", "Hello world"),
    ]
    assert result.response == "Hello world"
    assert result.function_calls == []


@pytest.mark.asyncio
async def test_chat_deltas_of_another_tool_are_not_forwarded(
    provider: FakeProvider, scratch: Agent
):
    result, sink = await turn(
        scratch,
        provider,
        [
            tool_call_chunk(name="response", call_id="call_9"),
            tool_call_chunk('{"text": "hi"}'),
            content_chunk(finish_reason="tool_calls"),
        ],
    )

    assert [call.name for call in result.function_calls] == ["response"]
    assert [delta for _, delta, _ in sink.seen] == [
        '{"tool_name": "response", "tool_args": {"text": "hi"}}'
    ]


@pytest.mark.asyncio
async def test_chat_arguments_before_the_name_are_held_until_the_name_is_a0(
    provider: FakeProvider, scratch: Agent
):
    held = PIECES[0] + PIECES[1]
    result, sink = await turn(
        scratch,
        provider,
        [
            tool_call_chunk(PIECES[0]),
            tool_call_chunk(PIECES[1], name="a0"),
            content_chunk(finish_reason="tool_calls"),
        ],
    )

    assert sink.seen == [(2, held, held)]
    assert result.function_calls[0].raw["arguments"] == held


@pytest.mark.asyncio
async def test_tap_returns_the_provider_stream_without_a_turn(provider: FakeProvider):
    chat_stream = provider.answer(a0_chunks())
    responses_stream = provider.answer(responses_events(ENVELOPE))

    chat = await getattr(litellm_transport, "acompletion")(
        model="test", messages=[], stream=True
    )
    responses = await getattr(litellm_transport, "aresponses")(
        model="test", input=[], stream=True
    )

    assert chat is chat_stream
    assert responses is responses_stream


@pytest.mark.asyncio
async def test_answered_call_reaches_the_provider_as_its_own_call_and_result(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    result = a0_call("call_1", ENVELOPE)
    scratch.hist_add_ai_response(result.response, llm_result=result)
    await scratch.process_llm_result_tools(result)

    assert await answered_turn(scratch, provider) == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_1",
            ENVELOPE,
            tool_result_text("code_execution_tool", LS_OUTPUT),
        ),
    ]


@pytest.mark.asyncio
async def test_prompt_cache_marker_moves_to_the_turn_result(
    provider: FakeProvider, scratch: Agent
):
    first = envelope("Listing files", "ls")
    second = envelope("Reading the file", "cat a.txt")
    user(scratch, "hi")
    seed_call(scratch, "call_1", first, "listed 18 files")
    seed_call(scratch, "call_2", second, "the file is empty")
    marker = {"type": "ephemeral"}

    messages = await answered_turn(
        scratch, provider, model=chat_model("anthropic"), explicit_caching=True
    )

    assert messages == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "SYSTEM", "cache_control": marker}],
        },
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_1",
            first,
            tool_result_text("code_execution_tool", "listed 18 files"),
            marked=True,
        ),
        *native_pair(
            "call_2",
            second,
            tool_result_text("code_execution_tool", "the file is empty"),
            marked=True,
        ),
    ]


def without_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: without_cache_control(item)
            for key, item in value.items()
            if key != "cache_control"
        }
    if isinstance(value, list):
        return [without_cache_control(item) for item in value]
    return value


@pytest.mark.asyncio
async def test_consecutive_requests_share_one_prefix(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")

    for step in range(4):
        result, _ = await turn(
            scratch,
            provider,
            a0_chunks(
                call_id=f"call_{step + 1}",
                arguments=envelope(f"Step {step + 1}", f"ls {step}"),
            ),
            model=chat_model("anthropic"),
            explicit_caching=True,
        )
        scratch.hist_add_ai_response(result.response, llm_result=result)
        await scratch.process_llm_result_tools(result)

    assert len(provider.requests) >= 4
    for prev, curr in zip(provider.requests, provider.requests[1:]):
        assert prev["tools"] == curr["tools"]
        earlier = without_cache_control(prev["messages"][:-1])
        later = without_cache_control(curr["messages"][: len(prev["messages"]) - 1])
        assert earlier == later


@pytest.mark.asyncio
async def test_unanswered_call_stays_text(provider: FakeProvider, scratch: Agent):
    user(scratch, "hi")
    seed_call(scratch, "call_1", ENVELOPE)
    scratch.hist_add_message(False, content="blocked")

    assert await answered_turn(scratch, provider) == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": a0_call("call_1", ENVELOPE).function_calls_text(),
        },
        {"role": "user", "content": "blocked"},
    ]


@pytest.mark.asyncio
async def test_summarized_call_stays_text(provider: FakeProvider, scratch: Agent):
    user(scratch, "hi")
    seed_call(scratch, "call_1", ENVELOPE, "listed 18 files")
    scratch.history.all_messages()[-2].summary = "the agent listed files"

    assert await answered_turn(scratch, provider) == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "the agent listed files"},
        {
            "role": "user",
            "content": tool_result_text("code_execution_tool", "listed 18 files"),
        },
    ]


@pytest.mark.asyncio
async def test_summarized_result_becomes_the_tool_result(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    seed_call(scratch, "call_1", ENVELOPE, "listed 18 files")
    scratch.history.all_messages()[-1].summary = "the tool listed files"

    assert await answered_turn(scratch, provider) == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_1",
            ENVELOPE,
            "the tool listed files",
        ),
    ]


@pytest.mark.asyncio
async def test_text_after_the_result_stays_after_the_tool_result(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    seed_call(scratch, "call_1", ENVELOPE, "listed 18 files")
    scratch.hist_add_message(False, content="continue")

    assert await answered_turn(scratch, provider) == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_1",
            ENVELOPE,
            tool_result_text("code_execution_tool", "listed 18 files"),
        ),
        {"role": "user", "content": "continue"},
    ]


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_user_tool_choice_wins(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    kwargs: dict[str, Any] = {"tool_choice": "auto"}
    if responses:
        kwargs["a0_api_mode"] = "responses"
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE) if responses else a0_chunks(),
        model=chat_model(**kwargs),
    )

    request = provider.requests[0]
    if responses:
        assert [tool["name"] for tool in request["tools"]] == ["a0"]
    else:
        assert [tool["function"]["name"] for tool in request["tools"]] == ["a0"]
    assert request["tool_choice"] == "auto"
    assert request["parallel_tool_calls"] is False


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_user_named_tool_choice_wins(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    choice = {"type": "function", "function": {"name": "a0"}}
    kwargs: dict[str, Any] = {"tool_choice": choice}
    if responses:
        kwargs["a0_api_mode"] = "responses"
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE) if responses else a0_chunks(),
        model=chat_model(**kwargs),
    )

    expected = {"type": "function", "name": "a0"} if responses else choice
    assert provider.requests[0]["tool_choice"] == expected


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_user_parallel_tool_calls_wins(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    kwargs: dict[str, Any] = {"parallel_tool_calls": True}
    if responses:
        kwargs["a0_api_mode"] = "responses"
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE) if responses else a0_chunks(),
        model=chat_model(**kwargs),
    )

    assert provider.requests[0]["parallel_tool_calls"] is True
    assert provider.requests[0]["tool_choice"] == "required"


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_user_tools_are_kept_next_to_a0(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    own = {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}},
    }
    kwargs: dict[str, Any] = {"tools": [own]}
    if responses:
        kwargs["a0_api_mode"] = "responses"
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE) if responses else a0_chunks(),
        model=chat_model(**kwargs),
    )

    tools = provider.requests[0]["tools"]
    assert [tool.get("name") or tool["function"]["name"] for tool in tools] == [
        "lookup",
        "a0",
    ]


@pytest.mark.asyncio
async def test_user_function_call_wins(provider: FakeProvider, scratch: Agent):
    await turn(scratch, provider, a0_chunks(), model=chat_model(function_call="auto"))

    request = provider.requests[0]
    assert request["function_call"] == "auto"
    assert "tool_choice" not in request


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_forced_choice_is_demoted_and_remembered(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    provider.choice_rejection = ChoiceRejected()
    model = chat_model(**({"a0_api_mode": "responses"} if responses else {}))
    chunks = responses_events(ENVELOPE) if responses else a0_chunks()

    result, _ = await turn(scratch, provider, chunks, model=model)
    await turn(scratch, provider, chunks, model=model)

    assert [request.get("tool_choice") for request in provider.requests] == [
        "required",
        None,
        None,
    ]
    assert all(request["parallel_tool_calls"] is False for request in provider.requests)
    assert [(call.name, call.call_id) for call in result.function_calls] == [
        ("a0", "call_r1" if responses else "call_1")
    ]

    cache.clear_all()
    await turn(scratch, provider, chunks, model=model)

    assert [request.get("tool_choice") for request in provider.requests[3:]] == [
        "required",
        None,
    ]


@pytest.mark.asyncio
async def test_a_rejection_is_remembered_per_endpoint(
    provider: FakeProvider, scratch: Agent
):
    provider.choice_rejection = ChoiceRejected()
    chunks = a0_chunks()

    await turn(scratch, provider, chunks, model=chat_model(api_base_url="https://one"))
    await turn(scratch, provider, chunks, model=chat_model(api_base_url="https://two"))

    assert [request.get("tool_choice") for request in provider.requests] == [
        "required",
        None,
        "required",
        None,
    ]


@pytest.mark.asyncio
async def test_other_rejections_are_not_retried(provider: FakeProvider, scratch: Agent):
    provider.choice_rejection = OtherRejection()

    with pytest.raises(OtherRejection):
        await turn(scratch, provider, a0_chunks())

    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_user_tool_choice_is_not_demoted(provider: FakeProvider, scratch: Agent):
    provider.choice_rejection = ChoiceRejected()

    with pytest.raises(ChoiceRejected):
        await turn(
            scratch, provider, a0_chunks(), model=chat_model(tool_choice="required")
        )

    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_responses_request_carries_one_required_a0_tool(
    provider: FakeProvider, scratch: Agent
):
    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE),
        model=chat_model(a0_api_mode="responses"),
    )

    request = provider.requests[0]
    assert [tool["name"] for tool in request["tools"]] == ["a0"]
    assert request["tool_choice"] == "required"
    assert request["parallel_tool_calls"] is False
    parameters = request["tools"][0]["parameters"]
    assert sorted(parameters["required"]) == REQUIRED
    assert parameters["additionalProperties"] is False
    assert parameters["properties"]["tool_name"]["enum"] == TOOL_NAMES


@pytest.mark.asyncio
async def test_responses_request_keeps_the_text_system_prompt(
    provider: FakeProvider, scratch: Agent
):
    scratch.loop_data.params_temporary["responses_prompt_replacements"] = {
        "TOOLS SECTION": ""
    }

    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE),
        model=chat_model(a0_api_mode="responses", a0_tool_prompt="default"),
        system="SYSTEM\nTOOLS SECTION",
    )

    assert provider.requests[0]["input"][0] == {
        "role": "system",
        "content": "SYSTEM\nTOOLS SECTION",
    }


@pytest.mark.asyncio
async def test_responses_argument_deltas_reach_the_sink_as_they_stream(
    provider: FakeProvider, scratch: Agent
):
    events = responses_events(ENVELOPE)
    result, sink = await turn(
        scratch, provider, events, model=chat_model(a0_api_mode="responses")
    )

    assert sink.seen == streamed(PIECES, first_read=2)
    assert sink.stream.reads == len(events)
    assert result.mode == "responses"
    assert [
        (call.name, call.call_id, call.arguments) for call in result.function_calls
    ] == [("a0", "call_r1", json.loads(ENVELOPE))]
    assert result.output_items[0].to_dict() == call_item("call_r1", ENVELOPE)


@pytest.mark.asyncio
async def test_responses_call_without_deltas_reaches_the_sink_once(
    provider: FakeProvider, scratch: Agent
):
    result, sink = await turn(
        scratch,
        provider,
        responses_events(ENVELOPE, deltas=False),
        model=chat_model(a0_api_mode="responses"),
    )

    assert [(delta, full) for _, delta, full in sink.seen] == [(ENVELOPE, ENVELOPE)]
    assert [call.call_id for call in result.function_calls] == ["call_r1"]


@pytest.mark.asyncio
async def test_responses_text_only_stream_reaches_the_sink_unchanged(
    provider: FakeProvider, scratch: Agent
):
    result, sink = await turn(
        scratch,
        provider,
        text_events("Hello world"),
        model=chat_model(a0_api_mode="responses"),
    )

    assert [(delta, full) for _, delta, full in sink.seen] == [
        ("Hello", "Hello"),
        (" world", "Hello world"),
    ]
    assert result.response == "Hello world"
    assert result.function_calls == []


@pytest.mark.asyncio
async def test_responses_follow_up_answers_the_providers_own_call(
    provider: FakeProvider, scratch: Agent
):
    model = chat_model(a0_api_mode="responses")
    user(scratch, "hi")
    first, _ = await turn(
        scratch, provider, responses_events(ENVELOPE, "call_r1", "resp_1"), model=model
    )
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)

    second, _ = await turn(
        scratch,
        provider,
        responses_events(
            envelope("Reading the file", "cat a.txt"), "call_r2", "resp_2"
        ),
        model=model,
    )

    assert provider.requests[1]["previous_response_id"] == "resp_1"
    assert provider.requests[1]["input"] == [
        {"type": "function_call_output", "call_id": "call_r1", "output": LS_OUTPUT}
    ]
    assert [call.call_id for call in second.function_calls] == ["call_r2"]


@pytest.mark.asyncio
async def test_responses_local_state_replays_the_providers_own_call(
    provider: FakeProvider, scratch: Agent
):
    model = chat_model(a0_api_mode="responses", responses_state="local")
    user(scratch, "hi")
    first, _ = await prepared_turn(
        scratch, provider, responses_events(ENVELOPE, "call_r1", "resp_1"), model=model
    )
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)

    await prepared_turn(
        scratch,
        provider,
        responses_events(
            envelope("Reading the file", "cat a.txt"), "call_r2", "resp_2"
        ),
        model=model,
    )

    request = provider.requests[1]
    assert [
        item for item in request["input"] if item.get("type") == "function_call"
    ] == [call_item("call_r1", ENVELOPE)]
    assert [
        item for item in request["input"] if item.get("type") == "function_call_output"
    ] == [
        {
            "type": "function_call_output",
            "call_id": "call_r1",
            "output": tool_result_text("code_execution_tool", LS_OUTPUT),
        }
    ]
    assert "previous_response_id" not in request


@pytest.mark.asyncio
async def test_responses_reasoning_turn_is_answered_with_the_providers_call(
    provider: FakeProvider, scratch: Agent
):
    model = chat_model(a0_api_mode="responses", responses_state="local")
    user(scratch, "hi")
    first, _ = await prepared_turn(
        scratch,
        provider,
        responses_events(ENVELOPE, "call_r1", "resp_1", reasoning=REASONING_ITEM),
        model=model,
    )
    assert [item.type for item in first.output_items] == ["reasoning", "function_call"]
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)

    await prepared_turn(
        scratch,
        provider,
        responses_events(
            envelope("Reading the file", "cat a.txt"), "call_r2", "resp_2"
        ),
        model=model,
    )

    request = provider.requests[1]
    assert [
        item for item in request["input"] if item.get("type") == "function_call"
    ] == [call_item("call_r1", ENVELOPE)]
    assert [
        item for item in request["input"] if item.get("type") == "function_call_output"
    ] == [
        {
            "type": "function_call_output",
            "call_id": "call_r1",
            "output": tool_result_text("code_execution_tool", LS_OUTPUT),
        }
    ]
    assert not [item for item in request["input"] if item.get("role") == "assistant"]


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_warning_between_call_and_result_keeps_the_native_pair(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    model = (
        chat_model(a0_api_mode="responses", responses_state="local")
        if responses
        else chat_model()
    )
    call_id = "call_r1" if responses else "call_1"
    arguments = json.dumps(
        {
            "thoughts": ["Reading the file."],
            "headline": "Reading the file",
            "tool_name": "text_editor",
            "tool_args": {"path": "a.txt"},
        }
    )
    not_found = prompt_text("tool_not_found", tool="text_editor")
    assert "was not found" in not_found
    result = tool_result_text("a0", not_found)
    chunks = (
        responses_events(arguments, call_id, "resp_1")
        if responses
        else a0_chunks(call_id, arguments)
    )
    user(scratch, "hi")
    first, _ = await prepared_turn(scratch, provider, chunks, model=model)
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)
    (warning,) = [
        record["content"]["system_warning"]
        for record in cast(list[dict[str, Any]], scratch.history.output())
        if isinstance(record["content"], dict) and "system_warning" in record["content"]
    ]

    await prepared_turn(scratch, provider, chunks, model=model)

    items = provider.requests[1]["input" if responses else "messages"]
    if responses:
        calls = [
            (item["call_id"], item["name"], item["arguments"])
            for item in items
            if item.get("type") == "function_call"
        ]
        results = [
            (item["call_id"], item["output"])
            for item in items
            if item.get("type") == "function_call_output"
        ]
    else:
        calls = [
            (call["id"], call["function"]["name"], call["function"]["arguments"])
            for item in items
            if item.get("role") == "assistant"
            for call in item.get("tool_calls") or []
        ]
        results = [
            (item["tool_call_id"], item["content"])
            for item in items
            if item.get("role") == "tool"
        ]
    assert calls == [(call_id, "a0", arguments)], items
    assert results == [(call_id, result)]
    assert [
        item
        for item in items
        if item.get("role") == "user" and warning in str(item.get("content"))
    ]
    assert not [
        item
        for item in items
        if item.get("role") == "assistant" and item.get("content")
    ]


@pytest.mark.asyncio
async def test_rejected_responses_endpoint_falls_back_to_chat_in_the_same_turn(
    provider: FakeProvider, scratch: Agent
):
    provider.responses_error = ResponsesNotFound()

    result, sink = await turn(
        scratch, provider, a0_chunks(), model=chat_model(a0_api_mode="responses")
    )

    assert "input" in provider.requests[0]
    assert [tool["function"]["name"] for tool in provider.requests[1]["tools"]] == [
        "a0"
    ]
    assert result.mode == "chat_completions"
    assert [(call.name, call.call_id) for call in result.function_calls] == [
        ("a0", "call_1")
    ]
    assert [delta for _, delta, _ in sink.seen] == PIECES


@pytest.mark.asyncio
async def test_a_continued_turn_that_falls_back_to_chat_carries_the_greeting(
    provider: FakeProvider, scratch: Agent
):
    seed_greeting(scratch)
    user(scratch, "hi")
    model = chat_model(a0_api_mode="responses", a0_greeting="text")
    first, _ = await turn(
        scratch,
        provider,
        responses_events(ENVELOPE, "call_r1", "resp_1"),
        model=model,
    )
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)
    provider.responses_error = ResponsesNotFound()

    await turn(scratch, provider, a0_chunks(), model=model)

    assert provider.requests[1]["previous_response_id"] == "resp_1"
    assert [text_of(item) for item in provider.requests[2]["messages"]][1:3] == [
        SEED,
        GREETING,
    ]


@pytest.mark.asyncio
async def test_responses_model_on_a_marker_provider_is_sent_as_chat(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    seed_call(scratch, "call_1", ENVELOPE, "listed 18 files")

    result, _ = await turn(
        scratch,
        provider,
        a0_chunks(call_id="call_2"),
        model=chat_model("anthropic", a0_api_mode="responses"),
        explicit_caching=True,
    )

    assert result.mode == "chat_completions"
    assert provider.requests[0]["messages"][2:] == native_pair(
        "call_1",
        ENVELOPE,
        tool_result_text("code_execution_tool", "listed 18 files"),
        marked=True,
    )


@pytest.mark.parametrize(
    ("make_result", "call_id"), [(a0_call, "call_x"), (responses_result, "call_r1")]
)
@pytest.mark.asyncio
async def test_inner_tool_runs_once_with_the_inner_arguments(
    scratch: Agent, make_result: Callable[[str, str], LLMResult], call_id: str
):
    result = make_result(call_id, ENVELOPE)
    scratch.hist_add_ai_response(result.response, llm_result=result)

    assert await scratch.process_llm_result_tools(result) is None

    assert INNER_CALLS == [LS_ARGS]
    assert result_records(scratch) == [
        (
            {"tool_name": "code_execution_tool", "tool_result": LS_OUTPUT},
            [
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": LS_OUTPUT,
                }
            ],
        )
    ]


@pytest.mark.asyncio
async def test_inner_response_tool_ends_the_loop_with_one_record(scratch: Agent):
    result = a0_call(
        "call_x",
        {
            "thoughts": ["Answering."],
            "headline": "Answering",
            "tool_name": "response",
            "tool_args": {"text": "done"},
        },
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)

    assert await scratch.process_llm_result_tools(result) == "done"

    assert result_records(scratch) == [
        (
            {"tool_name": "a0", "tool_result": "done"},
            [{"type": "function_call_output", "call_id": "call_x", "output": "done"}],
        )
    ]


@pytest.mark.asyncio
async def test_each_call_gets_its_own_result(scratch: Agent):
    first = a0_call("call_a", envelope("Listing files", "ls"))
    second = a0_call("call_b", envelope("Reading the file", "cat a.txt"))
    result = LLMResult.from_chat(
        response="",
        output_items=[
            first.output_items[0].to_dict(),
            second.output_items[0].to_dict(),
        ],
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)

    await scratch.process_llm_result_tools(result)

    assert INNER_CALLS == [LS_ARGS, {"runtime": "terminal", "code": "cat a.txt"}]
    assert [items[0]["call_id"] for _, items in result_records(scratch)] == [
        "call_a",
        "call_b",
    ]


@pytest.mark.asyncio
async def test_a0_refuses_to_run_itself(scratch: Agent):
    result = a0_call(
        "call_x",
        {
            "thoughts": ["Looping."],
            "headline": "Looping",
            "tool_name": "a0",
            "tool_args": {},
        },
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)

    await scratch.process_llm_result_tools(result)

    assert INNER_CALLS == []
    refusal = prompt_text("self_call")
    assert "cannot run itself" in refusal
    assert result_records(scratch) == [
        (
            {"tool_name": "a0", "tool_result": refusal},
            [
                {
                    "type": "function_call_output",
                    "call_id": "call_x",
                    "output": refusal,
                }
            ],
        )
    ]


@pytest.mark.asyncio
async def test_malformed_envelope_warns_and_answers_the_call(scratch: Agent):
    result = a0_call(
        "call_x",
        {
            "thoughts": ["Listing files."],
            "headline": "Listing files",
            "tool_name": "code_execution_tool",
        },
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)

    await scratch.process_llm_result_tools(result)

    assert INNER_CALLS == []
    guidance = prompt_text("misformat_guidance")
    notice = prompt_text("misformat_notice")
    assert "malformed" in guidance and "tool_args" in guidance
    assert "Retrying" in notice
    ((content, items),) = [
        record
        for record in result_records(scratch)
        if record[0].get("tool_name") == "a0"
    ]
    assert content["tool_result"] == guidance
    assert items == [
        {
            "type": "function_call_output",
            "call_id": "call_x",
            "output": content["tool_result"],
        }
    ]
    assert [(item.type, item.content) for item in scratch.context.log.logs] == [
        ("warning", notice)
    ]
    history_text = [str(message.content) for message in scratch.history.all_messages()]
    assert any(guidance in text for text in history_text)
    assert not any(
        scratch.read_prompt("fw.msg_misformat.md") in text for text in history_text
    )


@pytest.mark.asyncio
async def test_two_malformed_envelopes_stop_the_loop_at_the_unusable_limit(
    monkeypatch: pytest.MonkeyPatch, scratch: Agent
):
    monkeypatch.setattr(
        sys.modules[DISPATCH_MODULE],
        "get_settings",
        lambda: {"max_consecutive_unusable_responses": 2},
    )
    scratch.loop_data = LoopData()
    for iteration in (0, 1):
        scratch.loop_data.iteration = iteration
        result = a0_call(f"call_{iteration}", {"tool_name": "code_execution_tool"})
        scratch.hist_add_ai_response(result.response, llm_result=result)
        if iteration == 0:
            await scratch.process_llm_result_tools(result)
            continue
        with pytest.raises(HandledException):
            await scratch.process_llm_result_tools(result)


@pytest.mark.asyncio
async def test_direct_tool_call_is_left_to_the_framework(scratch: Agent):
    result = LLMResult.from_chat(
        response="",
        output_items=[
            {
                "type": "function_call",
                "id": "call_d",
                "call_id": "call_d",
                "name": "code_execution_tool",
                "arguments": json.dumps(LS_ARGS),
            }
        ],
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)

    assert await scratch.process_llm_result_tools(result) is None

    assert INNER_CALLS == [LS_ARGS]
    assert result_records(scratch) == [
        (
            {"tool_name": "code_execution_tool", "tool_result": LS_OUTPUT},
            [
                {
                    "type": "function_call_output",
                    "call_id": "call_d",
                    "output": LS_OUTPUT,
                }
            ],
        )
    ]


@pytest.mark.asyncio
async def test_agent_init_extension_installs_the_dispatch(bare: Agent):
    result = a0_call("call_x", ENVELOPE)
    bare.hist_add_ai_response(result.response, llm_result=result)

    init.A0MetaToolInit(agent=bare).execute()
    await bare.process_llm_result_tools(result)

    assert INNER_CALLS == [LS_ARGS]


@pytest.mark.parametrize("value", ["off", "on", "0", "yes", 1])
def test_switch_rejects_a_value_that_is_not_a_boolean(scratch: Agent, value: Any):
    model = chat_model(a0_meta_tool=value)
    call_data: dict[str, Any] = {"model": model, "response_callback": Sink()}

    with pytest.raises(ValueError, match="a0_meta_tool must be true or false"):
        hook.A0MetaTool(agent=scratch).execute(call_data=call_data)


@pytest.mark.parametrize("value", [False, "false"])
def test_switch_off_wraps_the_model_for_the_greeting_alone(scratch: Agent, value: Any):
    model = chat_model(a0_meta_tool=value)
    call_data: dict[str, Any] = {"model": model, "response_callback": Sink()}

    hook.A0MetaTool(agent=scratch).execute(call_data=call_data)

    assert isinstance(call_data["model"], hook.GreetingTextModel)
    assert "a0_responses_function_tools" not in call_data


@pytest.mark.asyncio
async def test_switch_off_sends_a_stock_request(provider: FakeProvider, scratch: Agent):
    seed_greeting(scratch)
    user(scratch, "hi")
    model = chat_model(a0_meta_tool=False)

    result, _ = await turn(
        scratch,
        provider,
        [content_chunk("Hello"), content_chunk(finish_reason="stop")],
        model=model,
    )

    request = provider.requests[0]
    assert request["messages"] == [
        SYSTEM,
        {"role": "user", "content": SEED},
        {"role": "assistant", "content": GREETING},
        {"role": "user", "content": "hi"},
    ]
    assert "tools" not in request
    assert "tool_choice" not in request
    assert "parallel_tool_calls" not in request
    assert not [
        key
        for key in request
        if key
        in (meta_tool.ENABLED_KWARG, meta_tool.PROMPT_KWARG, meta_tool.GREETING_KWARG)
    ]
    assert result.response == "Hello"


@pytest.mark.asyncio
async def test_switch_off_ignores_the_prompt_and_sends_a_native_greeting_as_text(
    provider: FakeProvider, scratch: Agent
):
    seed_greeting(scratch)
    user(scratch, "hi")

    await turn(
        scratch,
        provider,
        [content_chunk("Hello"), content_chunk(finish_reason="stop")],
        model=chat_model(
            a0_meta_tool=False, a0_tool_prompt="own", a0_greeting="native"
        ),
    )

    request = provider.requests[0]
    assert request["messages"][0] == SYSTEM
    assert [text_of(item) for item in request["messages"][1:3]] == [SEED, GREETING]
    assert "tools" not in request


@pytest.mark.asyncio
async def test_switch_off_honors_greeting_off(provider: FakeProvider, scratch: Agent):
    seed_greeting(scratch)
    user(scratch, "hi")

    result, _ = await turn(
        scratch,
        provider,
        [content_chunk("Hello"), content_chunk(finish_reason="stop")],
        model=chat_model(a0_meta_tool=False, a0_greeting="off"),
    )

    request = provider.requests[0]
    assert [text_of(item) for item in request["messages"]] == ["SYSTEM", "hi"]
    assert "tools" not in request
    assert result.response == "Hello"
    assert [item.content for item in scratch.context.log.logs] == [BUBBLE]


@pytest.mark.asyncio
async def test_switch_off_leaves_an_a0_call_to_the_framework(scratch: Agent):
    result = a0_call("call_1", ENVELOPE)
    scratch.hist_add_ai_response(result.response, llm_result=result)
    scratch.get_chat_model = cast(Any, lambda: chat_model(a0_meta_tool=False))

    assert await scratch.process_llm_result_tools(result) is None

    assert INNER_CALLS == []
    assert [item.content for item in scratch.context.log.logs] == [
        "Tool 'a0' not found or could not be initialized."
    ]


def test_hook_gives_a_responses_model_the_a0_tool(scratch: Agent):
    call_data: dict[str, Any] = {
        "model": chat_model(a0_api_mode="responses"),
        "response_callback": Sink(),
        "a0_responses_function_tools": [
            {"type": "function", "name": "code_execution_tool"}
        ],
    }

    hook.A0MetaTool(agent=scratch).execute(call_data=call_data)

    assert [tool["name"] for tool in call_data["a0_responses_function_tools"]] == ["a0"]
    assert call_data["responses_prompt_replacements"] == {}
    assert isinstance(call_data["model"], hook.MetaToolModel)


def test_hook_wraps_a_chat_model_without_responses_fields(scratch: Agent):
    call_data: dict[str, Any] = {"model": chat_model(), "response_callback": Sink()}

    hook.A0MetaTool(agent=scratch).execute(call_data=call_data)

    assert isinstance(call_data["model"], hook.MetaToolModel)
    assert "a0_responses_function_tools" not in call_data
    assert "responses_prompt_replacements" not in call_data


def test_hook_leaves_a_model_without_tools_alone(
    scratch: Agent, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(hook, "available_tool_names", lambda agent: [])
    model = chat_model(a0_api_mode="responses")
    call_data: dict[str, Any] = {"model": model, "response_callback": Sink()}

    hook.A0MetaTool(agent=scratch).execute(call_data=call_data)

    assert call_data["model"] is model
    assert "a0_responses_function_tools" not in call_data


def test_generation_log_shows_the_inner_tool():
    log = Log()
    agent = SimpleNamespace(agent_name="A0", context=SimpleNamespace(log=log))
    loop_data = LoopData()
    item = log.log(
        type="agent",
        heading="A0: Using a0",
        kvps={
            "reasoning": "kept",
            "tool_name": "a0",
            "tool_args": json.loads(ENVELOPE),
        },
    )
    loop_data.params_temporary["log_item_generating"] = item

    log_view.A0MetaToolLog(agent=agent).execute(
        result_data={"llm_result": a0_call("call_x", ENVELOPE)}, loop_data=loop_data
    )

    assert item.heading == "A0: Listing files"
    assert json.loads(item.content) == json.loads(ENVELOPE)
    assert item.kvps == {"reasoning": "kept", **json.loads(ENVELOPE)}


def test_generation_log_keeps_a_direct_tool_call():
    log = Log()
    agent = SimpleNamespace(agent_name="A0", context=SimpleNamespace(log=log))
    loop_data = LoopData()
    item = log.log(
        type="agent",
        heading="A0: Using response",
        content='{"tool_name": "response"}',
        kvps={"tool_name": "response", "tool_args": {"text": "hi"}},
    )
    loop_data.params_temporary["log_item_generating"] = item
    result = LLMResult.from_chat(
        response="",
        output_items=[
            {
                "type": "function_call",
                "id": "call_x",
                "call_id": "call_x",
                "name": "response",
                "arguments": '{"text": "hi"}',
            }
        ],
    )

    log_view.A0MetaToolLog(agent=agent).execute(
        result_data={"llm_result": result}, loop_data=loop_data
    )

    assert item.heading == "A0: Using response"
    assert item.content == '{"tool_name": "response"}'
    assert item.kvps == {"tool_name": "response", "tool_args": {"text": "hi"}}


def test_a0_is_not_a_framework_tool(scratch: Agent):
    tool = Agent.get_tool(
        scratch,
        name="a0",
        method=None,
        args={},
        message="",
        loop_data=scratch.loop_data,
    )

    assert type(tool).__module__ == "tools.unknown"
    assert "a0" not in {
        entry["name"] for entry in tool_policy.get_tool_catalog(scratch)
    }


GREETING = json.dumps(
    {
        "thoughts": ["Greeting the user."],
        "headline": "Greeting",
        "tool_name": "response",
        "tool_args": {"text": "Hello! I'm Agent Zero. How can I help?"},
    },
    separators=(",", ":"),
)
GREETING_CALL = json.dumps(
    {"tool_name": "a0", "tool_args": json.loads(GREETING)}, ensure_ascii=False
)
GREETING_ANSWER = tool_result_text("response", prompt_text("greeting_result"))


class FailingTool(Tool):
    @override
    async def execute(self, **kwargs: Any) -> Response:
        raise RuntimeError("boom")


def text_section(agent: Agent) -> str:
    return files.remove_code_fences(
        agent.read_prompt("agent.system.main.communication.md"), language="json"
    )


SEED = '{"user_message":"Hello!"}'
BUBBLE = "Hello! I'm Agent Zero. How can I help?"


def seed_greeting(agent: Agent) -> None:
    override = _load(GREETING_PATH, "a0_meta_tool_initial_message")
    override.InitialMessage(agent=agent).execute()


def seed_old_greeting(agent: Agent) -> None:
    seed = agent.hist_add_message(False, content={"user_message": "Hello!"})
    seed.metadata["initial_seed"] = True
    agent.hist_add_ai_response(GREETING)


def text_of(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return ""


def greeting_pair() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "a0_greeting",
                    "type": "function",
                    "function": {"name": "a0", "arguments": GREETING},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "a0_greeting",
            "content": GREETING_ANSWER,
        },
    ]


@pytest.mark.parametrize(
    ("variant", "marker"),
    [
        ("native", "Use the provided native functions"),
        ("own", "Act only through the native function"),
    ],
)
@pytest.mark.asyncio
async def test_prompt_variant_replaces_the_text_section_in_the_request(
    provider: FakeProvider, scratch: Agent, variant: str, marker: str
):
    system = "HEAD\n\n" + text_section(scratch)

    await turn(
        scratch,
        provider,
        a0_chunks(),
        model=chat_model(**{meta_tool.PROMPT_KWARG: variant}),
        system=system,
    )

    sent = provider.requests[0]["messages"][0]["content"]
    assert sent.startswith("HEAD\n\n")
    assert text_section(scratch) not in sent
    assert marker in sent
    assert "Follow `[PROTOCOL]` instructions." in sent


@pytest.mark.asyncio
async def test_default_variant_keeps_the_text_section(
    provider: FakeProvider, scratch: Agent
):
    system = "HEAD\n\n" + text_section(scratch)

    await turn(
        scratch,
        provider,
        a0_chunks(),
        model=chat_model(a0_tool_prompt="default"),
        system=system,
    )

    assert provider.requests[0]["messages"][0]["content"] == system


@pytest.mark.asyncio
async def test_unset_variants_use_the_own_prompt_and_the_native_greeting(
    provider: FakeProvider, scratch: Agent
):
    seed_greeting(scratch)
    user(scratch, "hi")
    system = "HEAD\n\n" + text_section(scratch)

    await turn(scratch, provider, a0_chunks(), system=system)

    sent = provider.requests[0]["messages"]
    assert text_section(scratch) not in sent[0]["content"]
    assert "Act only through the native function" in sent[0]["content"]
    assert sent[1:] == [
        {"role": "user", "content": SEED},
        *greeting_pair(),
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.parametrize("value", ["unknown", ""])
@pytest.mark.asyncio
async def test_a_value_that_names_no_variant_counts_as_unset(
    provider: FakeProvider, scratch: Agent, value: str
):
    seed_greeting(scratch)
    user(scratch, "hi")
    system = "HEAD\n\n" + text_section(scratch)

    await turn(
        scratch,
        provider,
        a0_chunks(),
        model=chat_model(a0_tool_prompt=value, a0_greeting=value),
        system=system,
    )

    sent = provider.requests[0]["messages"]
    assert "Act only through the native function" in sent[0]["content"]
    assert sent[1:] == [
        {"role": "user", "content": SEED},
        *greeting_pair(),
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_plugin_kwargs_do_not_reach_the_provider(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    model = chat_model(
        a0_meta_tool=True,
        a0_tool_prompt="own",
        a0_greeting="native",
        **({"a0_api_mode": "responses"} if responses else {}),
    )
    chunks = responses_events(ENVELOPE) if responses else a0_chunks()

    await turn(scratch, provider, chunks, model=model)

    assert not [
        key
        for key in provider.requests[0]
        if key
        in (meta_tool.ENABLED_KWARG, meta_tool.PROMPT_KWARG, meta_tool.GREETING_KWARG)
    ]


def test_greeting_is_a_bubble_and_not_history(scratch: Agent):
    seed_greeting(scratch)

    assert scratch.history.all_messages() == []
    assert [item.content for item in scratch.context.log.logs] == [BUBBLE]


def test_greeting_override_keeps_the_framework_file_name():
    assert ROOT is not None
    framework = ROOT / "extensions" / "python" / "agent_init" / "_10_initial_message.py"

    assert framework.is_file()
    assert GREETING_PATH.name == framework.name


@pytest.mark.asyncio
async def test_native_greeting_reaches_the_provider_as_an_a0_call(
    provider: FakeProvider, scratch: Agent
):
    seed_greeting(scratch)
    user(scratch, "hi")

    await turn(scratch, provider, a0_chunks(), model=chat_model(a0_greeting="native"))

    assert provider.requests[0]["messages"] == [
        SYSTEM,
        {"role": "user", "content": SEED},
        *greeting_pair(),
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.asyncio
async def test_text_greeting_stays_text(provider: FakeProvider, scratch: Agent):
    seed_greeting(scratch)
    user(scratch, "hi")

    await turn(scratch, provider, a0_chunks(), model=chat_model(a0_greeting="text"))

    assert provider.requests[0]["messages"] == [
        SYSTEM,
        {"role": "user", "content": SEED},
        {"role": "assistant", "content": GREETING},
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_off_greeting_keeps_the_bubble_and_sends_nothing(
    provider: FakeProvider, scratch: Agent, responses: bool
):
    seed_greeting(scratch)
    user(scratch, "hi")

    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE) if responses else a0_chunks(),
        model=chat_model(
            a0_greeting="off", **({"a0_api_mode": "responses"} if responses else {})
        ),
    )

    sent = provider.requests[0]["input" if responses else "messages"]
    assert [text_of(item) for item in sent] == ["SYSTEM", "hi"]
    assert [item.content for item in scratch.context.log.logs] == [BUBBLE]


@pytest.mark.parametrize("mode", ["text", "native", "off"])
@pytest.mark.asyncio
async def test_every_greeting_mode_keeps_the_bubble_and_the_history(
    provider: FakeProvider, scratch: Agent, mode: str
):
    seed_greeting(scratch)
    user(scratch, "hi")
    stored = [
        (message.ai, message.content) for message in scratch.history.all_messages()
    ]

    await turn(scratch, provider, a0_chunks(), model=chat_model(a0_greeting=mode))

    assert [
        (message.ai, message.content) for message in scratch.history.all_messages()
    ] == stored
    assert [item.content for item in scratch.context.log.logs] == [BUBBLE]


@pytest.mark.parametrize("mode", ["text", "native"])
@pytest.mark.asyncio
async def test_the_greeting_leads_every_full_request(
    provider: FakeProvider, scratch: Agent, mode: str
):
    seed_greeting(scratch)
    user(scratch, "hi")
    model = chat_model(a0_greeting=mode)

    first, _ = await turn(scratch, provider, a0_chunks(), model=model)
    scratch.hist_add_ai_response(first.response, llm_result=first)
    await scratch.process_llm_result_tools(first)
    await turn(scratch, provider, a0_chunks(), model=model)

    shown = (
        [{"role": "assistant", "content": GREETING}]
        if mode == "text"
        else greeting_pair()
    )
    assert len(provider.requests) == 2
    for request in provider.requests:
        assert request["messages"][1 : 2 + len(shown)] == [
            {"role": "user", "content": SEED},
            *shown,
        ]


@pytest.mark.parametrize("mode", ["text", "native", "off"])
@pytest.mark.asyncio
async def test_an_older_chat_greeting_is_projected_from_its_history(
    provider: FakeProvider, scratch: Agent, mode: str
):
    seed_old_greeting(scratch)
    user(scratch, "hi")
    stored = [
        (message.ai, message.content) for message in scratch.history.all_messages()
    ]

    await turn(scratch, provider, a0_chunks(), model=chat_model(a0_greeting=mode))

    sent = provider.requests[0]["messages"]
    if mode == "text":
        assert sent == [
            SYSTEM,
            {"role": "user", "content": SEED},
            {"role": "assistant", "content": GREETING},
            {"role": "user", "content": "hi"},
        ]
    elif mode == "native":
        assert sent == [
            SYSTEM,
            {"role": "user", "content": SEED},
            *greeting_pair(),
            {"role": "user", "content": "hi"},
        ]
    else:
        assert [text_of(item) for item in sent] == ["SYSTEM", "hi"]
    assert [
        (message.ai, message.content) for message in scratch.history.all_messages()
    ] == stored


@pytest.mark.asyncio
async def test_an_older_chat_greeting_is_dropped_next_to_a_protocol_message(
    provider: FakeProvider, scratch: Agent
):
    seed_old_greeting(scratch)
    user(scratch, "hi")

    await turn(
        scratch,
        provider,
        a0_chunks(),
        model=chat_model(a0_greeting="off"),
        protocol="PROTOCOL",
    )

    assert [text_of(item) for item in provider.requests[0]["messages"]] == [
        "SYSTEM",
        "PROTOCOL\nhi",
    ]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "name",
    [
        "fw.msg_reasoning_only.md",
        "fw.msg_misformat.md",
        "fw.msg_thoughts_fallback.md",
        "fw.msg_output_limit.md",
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("installed")
async def test_the_corrective_prompt_asks_for_an_a0_call(
    provider: FakeProvider, scratch: Agent, name: str, enabled: bool
):
    text = scratch.read_prompt(name)
    scratch.hist_add_warning(text)

    chunks = (
        a0_chunks()
        if enabled
        else [content_chunk("Hello"), content_chunk(finish_reason="stop")]
    )
    await turn(scratch, provider, chunks, model=chat_model(a0_meta_tool=enabled))

    assert "Call a0" in text
    assert text in provider.requests[0]["messages"][1]["content"]
    assert text in str(scratch.history.all_messages()[-1].content)


@pytest.mark.asyncio
async def test_two_calls_in_one_turn_reach_the_provider_as_two_pairs(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    first = a0_call("call_a", envelope("Listing files", "ls"))
    second = a0_call("call_b", envelope("Reading the file", "cat a.txt"))
    result = LLMResult.from_chat(
        response="",
        output_items=[
            first.output_items[0].to_dict(),
            second.output_items[0].to_dict(),
        ],
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)
    await scratch.process_llm_result_tools(result)

    messages = await answered_turn(scratch, provider)

    assert messages == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_a",
            envelope("Listing files", "ls"),
            tool_result_text("code_execution_tool", LS_OUTPUT),
        ),
        *native_pair(
            "call_b",
            envelope("Reading the file", "cat a.txt"),
            tool_result_text(
                "code_execution_tool",
                "ran "
                + json.dumps(
                    {"runtime": "terminal", "code": "cat a.txt"}, sort_keys=True
                ),
            ),
        ),
    ]


@pytest.mark.asyncio
async def test_one_unanswered_call_keeps_the_whole_turn_text(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    first = a0_call("call_a", envelope("Listing files", "ls"))
    second = a0_call("call_b", envelope("Reading the file", "cat a.txt"))
    result = LLMResult.from_chat(
        response="",
        output_items=[
            first.output_items[0].to_dict(),
            second.output_items[0].to_dict(),
        ],
    )
    scratch.hist_add_ai_response(result.response, llm_result=result)
    scratch.hist_add_tool_result(
        "code_execution_tool",
        LS_OUTPUT,
        _responses_output_item=function_call_output_item("call_a", LS_OUTPUT),
    )

    messages = await answered_turn(scratch, provider)

    assert messages[2] == {"role": "assistant", "content": result.function_calls_text()}


@pytest.mark.asyncio
async def test_failed_tool_still_answers_the_call(scratch: Agent):
    serve_tools(scratch, {"code_execution_tool": FailingTool})
    result = a0_call("call_x", ENVELOPE)
    scratch.hist_add_ai_response(result.response, llm_result=result)

    with pytest.raises(RuntimeError, match="boom"):
        await scratch.process_llm_result_tools(result)

    failure = prompt_text(
        "tool_failed", tool="code_execution_tool", detail="RuntimeError: boom"
    )
    assert "failed" in failure
    ((content, items),) = result_records(scratch)
    assert content == {
        "tool_name": "a0",
        "tool_result": failure,
    }
    assert items == [
        {
            "type": "function_call_output",
            "call_id": "call_x",
            "output": content["tool_result"],
        }
    ]


@pytest.mark.asyncio
async def test_native_greeting_reaches_the_responses_provider_as_an_a0_call(
    provider: FakeProvider, scratch: Agent
):
    seed_greeting(scratch)
    user(scratch, "hi")

    await turn(
        scratch,
        provider,
        responses_events(ENVELOPE),
        model=chat_model(a0_api_mode="responses", a0_greeting="native"),
    )

    items = provider.requests[0]["input"]
    assert [
        item
        for item in items
        if item.get("type") in {"function_call", "function_call_output"}
    ] == [
        {
            "type": "function_call",
            "id": "fc_a0_greeting",
            "call_id": "a0_greeting",
            "name": "a0",
            "arguments": GREETING,
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "a0_greeting",
            "output": GREETING_ANSWER,
        },
    ]
    assert GREETING not in json.dumps(items)


@pytest.mark.asyncio
async def test_a_reused_call_id_does_not_answer_a_later_a0_call(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    direct = LLMResult.from_chat(
        response="",
        output_items=[
            {
                "type": "function_call",
                "id": "call_0",
                "call_id": "call_0",
                "name": "code_execution_tool",
                "arguments": json.dumps({"runtime": "terminal", "code": "ls"}),
            }
        ],
    )
    scratch.hist_add_ai_response(direct.response, llm_result=direct)
    await scratch.process_llm_result_tools(direct)
    assert [
        item["call_id"] for _, items in result_records(scratch) for item in items
    ] == ["call_0"]

    serve_tools(scratch, {"code_execution_tool": FailingTool})
    second = a0_call("call_0", ENVELOPE)
    scratch.hist_add_ai_response(second.response, llm_result=second)
    with pytest.raises(RuntimeError, match="boom"):
        await scratch.process_llm_result_tools(second)

    failure = prompt_text(
        "tool_failed", tool="code_execution_tool", detail="RuntimeError: boom"
    )
    assert result_records(scratch)[-1] == (
        {"tool_name": "a0", "tool_result": failure},
        [{"type": "function_call_output", "call_id": "call_0", "output": failure}],
    )
    messages = await answered_turn(scratch, provider)
    assert [message.get("role") for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "tool",
    ]
    assert not messages[2].get("tool_calls")
    assert messages[4:6] == native_pair(
        "call_0", ENVELOPE, tool_result_text("a0", failure)
    )


@pytest.mark.asyncio
async def test_an_unanswered_call_does_not_take_a_later_result_with_the_same_id(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    first = a0_call("call_0", envelope("Listing files", "ls"))
    scratch.hist_add_ai_response(first.response, llm_result=first)
    scratch.hist_add_message(
        False, content=tool_result_text("code_execution_tool", LS_OUTPUT)
    )
    second = a0_call("call_0", envelope("Reading the file", "cat a.txt"))
    scratch.hist_add_ai_response(second.response, llm_result=second)
    scratch.hist_add_tool_result(
        "code_execution_tool",
        LS_OUTPUT,
        _responses_output_item=function_call_output_item("call_0", LS_OUTPUT),
    )

    messages = await answered_turn(scratch, provider)

    assert messages[2] == {"role": "assistant", "content": first.function_calls_text()}
    assert messages[3] == {
        "role": "user",
        "content": tool_result_text("code_execution_tool", LS_OUTPUT),
    }
    assert messages[4:6] == native_pair(
        "call_0",
        envelope("Reading the file", "cat a.txt"),
        tool_result_text("code_execution_tool", LS_OUTPUT),
    )


def two_calls_with_one_id() -> LLMResult:
    """One turn with two a0 calls that carry the same call id, as Aion sends them."""
    first = a0_call("call_0", envelope("Listing files", "ls"))
    second = a0_call("call_0", envelope("Reading the file", "cat a.txt"))
    return LLMResult.from_chat(
        response="",
        output_items=[
            first.output_items[0].to_dict(),
            second.output_items[0].to_dict(),
        ],
    )


CAT_OUTPUT = "ran " + json.dumps(
    {"runtime": "terminal", "code": "cat a.txt"}, sort_keys=True
)


@pytest.mark.asyncio
async def test_two_calls_with_one_id_each_get_their_own_result(scratch: Agent):
    user(scratch, "hi")
    result = two_calls_with_one_id()
    scratch.hist_add_ai_response(result.response, llm_result=result)

    await scratch.process_llm_result_tools(result)

    assert result_records(scratch) == [
        (
            {"tool_name": "code_execution_tool", "tool_result": LS_OUTPUT},
            [
                {
                    "type": "function_call_output",
                    "call_id": "call_0",
                    "output": LS_OUTPUT,
                }
            ],
        ),
        (
            {"tool_name": "code_execution_tool", "tool_result": CAT_OUTPUT},
            [
                {
                    "type": "function_call_output",
                    "call_id": "call_0",
                    "output": CAT_OUTPUT,
                }
            ],
        ),
    ]


@pytest.mark.asyncio
async def test_a_failed_second_call_with_a_reused_id_gets_its_own_result(
    scratch: Agent,
):
    runs: list[int] = []

    class FlakyTool(Tool):
        @override
        async def execute(self, **kwargs: Any) -> Response:
            runs.append(1)
            if len(runs) == 2:
                raise RuntimeError("boom")
            return Response(message=LS_OUTPUT, break_loop=False)

    serve_tools(scratch, {"code_execution_tool": FlakyTool})
    user(scratch, "hi")
    result = two_calls_with_one_id()
    scratch.hist_add_ai_response(result.response, llm_result=result)

    with pytest.raises(RuntimeError, match="boom"):
        await scratch.process_llm_result_tools(result)

    failure = prompt_text(
        "tool_failed", tool="code_execution_tool", detail="RuntimeError: boom"
    )
    assert result_records(scratch) == [
        (
            {"tool_name": "code_execution_tool", "tool_result": LS_OUTPUT},
            [
                {
                    "type": "function_call_output",
                    "call_id": "call_0",
                    "output": LS_OUTPUT,
                }
            ],
        ),
        (
            {"tool_name": "a0", "tool_result": failure},
            [{"type": "function_call_output", "call_id": "call_0", "output": failure}],
        ),
    ]


@pytest.mark.asyncio
async def test_two_calls_with_one_id_replay_as_two_pairs(
    provider: FakeProvider, scratch: Agent
):
    user(scratch, "hi")
    result = two_calls_with_one_id()
    scratch.hist_add_ai_response(result.response, llm_result=result)
    await scratch.process_llm_result_tools(result)

    messages = await answered_turn(scratch, provider)

    assert messages == [
        SYSTEM,
        {"role": "user", "content": "hi"},
        *native_pair(
            "call_0",
            envelope("Listing files", "ls"),
            tool_result_text("code_execution_tool", LS_OUTPUT),
        ),
        *native_pair(
            "call_0",
            envelope("Reading the file", "cat a.txt"),
            tool_result_text("code_execution_tool", CAT_OUTPUT),
        ),
    ]


@pytest.mark.asyncio
async def test_parallel_jobs_reach_the_parallel_tool_as_tool_calls(scratch: Agent):
    serve_tools(scratch, {"parallel": RecordingTool})
    jobs = [
        {"tool": "code_execution_tool", "args": LS_ARGS},
        {"tool": "response", "args": {"text": "hi"}},
    ]
    result = a0_call("call_0", {"tool_name": "parallel", "tool_args": {"jobs": jobs}})

    await scratch.process_llm_result_tools(result)

    assert INNER_CALLS == [{"tool_calls": jobs}]
    assert result.function_calls[0].arguments["tool_args"] == {"jobs": jobs}


@pytest.mark.asyncio
async def test_a_parallel_call_with_tool_calls_is_left_alone(scratch: Agent):
    serve_tools(scratch, {"parallel": RecordingTool})
    calls = [{"tool_name": "code_execution_tool", "tool_args": LS_ARGS}]
    result = a0_call(
        "call_0", {"tool_name": "parallel", "tool_args": {"tool_calls": calls}}
    )

    await scratch.process_llm_result_tools(result)

    assert INNER_CALLS == [{"tool_calls": calls}]


def test_read_prompt_hook_swaps_the_parallel_description(
    scratch: Agent, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(scratch, "get_chat_model", lambda: chat_model())
    name = "agent.system.tool.parallel.md"
    prompt = scratch.read_prompt(name)
    data: dict[str, Any] = {"args": (scratch, name), "kwargs": {}, "result": prompt}

    prompt_view.A0MetaToolSystemPrompt(agent=scratch).execute(data=data)

    assert "`jobs`" in data["result"]
    assert "tool_calls" not in data["result"]


def test_the_parallel_description_keeps_the_framework_rules():
    framework = FRAMEWORK_PARALLEL_PROMPT.read_text(encoding="utf-8")
    plugin = (PLUGIN_ROOT / "prompts" / "a0_meta_tool.parallel.md").read_text(
        encoding="utf-8"
    )

    rules = [line for line in framework.splitlines() if line.startswith("- ")]
    missing = [line for line in rules if line not in plugin]

    assert rules and not missing, (
        f"copy these lines from agent.system.tool.parallel.md into prompts/a0_meta_tool.parallel.md: {' | '.join(missing)}"
    )
    assert "`jobs`" in plugin and "tool_calls" not in plugin


def test_read_prompt_hook_swaps_the_section_in_the_main_prompt(
    scratch: Agent, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(scratch, "get_chat_model", lambda: chat_model())
    main = scratch.read_prompt("agent.system.main.md")
    data: dict[str, Any] = {
        "args": (scratch, "agent.system.main.md"),
        "kwargs": {},
        "result": main,
    }

    prompt_view.A0MetaToolSystemPrompt(agent=scratch).execute(data=data)

    assert data["result"] != main
    assert "Act only through the native function" in data["result"]


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"a0_tool_prompt": "default"}, "agent.system.main.md"),
        ({"a0_meta_tool": False}, "agent.system.main.md"),
        ({"a0_meta_tool": False}, "agent.system.tool.parallel.md"),
        ({}, "agent.system.main.communication.md"),
    ],
)
def test_read_prompt_hook_leaves_other_reads_alone(
    scratch: Agent,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    name: str,
):
    monkeypatch.setattr(scratch, "get_chat_model", lambda: chat_model(**kwargs))
    prompt = scratch.read_prompt(name)
    data: dict[str, Any] = {"args": (scratch, name), "kwargs": {}, "result": prompt}

    prompt_view.A0MetaToolSystemPrompt(agent=scratch).execute(data=data)

    assert data["result"] == prompt


@pytest.mark.asyncio
async def test_context_window_shows_the_own_prompt_and_the_greeting_as_an_a0_call(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    seed_greeting(prompted)
    user(prompted, "hi")

    text = await context_text(prompted, chat_model(), monkeypatch)

    assert text_section(prompted) not in text
    assert "Act only through the native function" in text
    assert f"Human: {SEED}\nAI: {GREETING_CALL}\nHuman: {GREETING_ANSWER}\n" in text


@pytest.mark.asyncio
async def test_context_window_shows_a_text_greeting_with_the_default_prompt(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    seed_greeting(prompted)
    user(prompted, "hi")
    model = chat_model(a0_tool_prompt="default", a0_greeting="text")

    text = await context_text(prompted, model, monkeypatch)

    assert text_section(prompted) in text
    assert f"Human: {SEED}\nAI: {GREETING}\nHuman: hi" in text


@pytest.mark.asyncio
async def test_context_window_with_the_switch_off_shows_the_text_prompt_and_greeting(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    seed_greeting(prompted)
    user(prompted, "hi")

    text = await context_text(prompted, chat_model(a0_meta_tool=False), monkeypatch)

    assert text_section(prompted) in text
    assert f"Human: {SEED}\nAI: {GREETING}\nHuman: hi" in text


@pytest.mark.asyncio
async def test_context_window_drops_the_greeting_when_it_is_off(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    seed_greeting(prompted)
    user(prompted, "hi")

    text = await context_text(prompted, chat_model(a0_greeting="off"), monkeypatch)

    assert "Act only through the native function" in text
    assert SEED not in text
    assert GREETING not in text
    assert "Human: hi\n" in text


@pytest.mark.asyncio
async def test_context_window_drops_an_older_greeting_when_it_is_off(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    seed_old_greeting(prompted)
    user(prompted, "hi")

    text = await context_text(prompted, chat_model(a0_greeting="off"), monkeypatch)

    assert SEED not in text
    assert GREETING not in text
    assert "Human: hi\n" in text


@pytest.mark.asyncio
async def test_context_window_leaves_a_model_without_tools_alone(
    prompted: Agent, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(meta_tool, "available_tool_names", lambda agent: [])
    seed_greeting(prompted)
    user(prompted, "hi")

    text = await context_text(prompted, chat_model(), monkeypatch)

    assert text_section(prompted) in text
    assert SEED not in text
    assert GREETING not in text


@pytest.mark.parametrize("responses", [False, True], ids=["chat", "responses"])
@pytest.mark.asyncio
async def test_the_prompt_hooks_send_the_greeting_after_the_protocol_block(
    provider: FakeProvider,
    prompted: Agent,
    monkeypatch: pytest.MonkeyPatch,
    responses: bool,
):
    seed_greeting(prompted)
    user(prompted, "hi")
    model = chat_model(**({"a0_api_mode": "responses"} if responses else {}))
    chunks = responses_events(ENVELOPE) if responses else a0_chunks()

    await prompted_turn(
        prompted,
        provider,
        chunks,
        monkeypatch,
        model=model,
        protocol="Follow them.",
    )

    protocol = prompted.read_prompt(
        "agent.context.protocol.md",
        protocol=json.dumps({"rules": "Follow them."}, separators=(",", ":")),
    )
    extras = prompted.read_prompt("agent.context.extras.md", extras="{}")
    first = {"role": "user", "content": f"{protocol}\n{SEED}"}
    last = {"role": "user", "content": f"hi\n{extras}"}
    request = provider.requests[0]
    if responses:
        items = request["input"]
        assert items[0]["role"] == "system"
        assert items[1] == first
        assert items[2:4] == [
            {
                "type": "function_call",
                "id": "fc_a0_greeting",
                "call_id": "a0_greeting",
                "name": "a0",
                "arguments": GREETING,
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": "a0_greeting",
                "output": GREETING_ANSWER,
            },
        ]
        assert items[4:] == [last]
    else:
        messages = request["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1] == first
        assert messages[2:4] == greeting_pair()
        assert messages[4:] == [last]
    system = (request["input"] if responses else request["messages"])[0]["content"]
    assert "Act only through the native function" in system
    assert text_section(prompted) not in system


def test_the_a0_function_states_no_descriptions():
    function = meta_tool.build_meta_tool(["code_execution_tool"])["function"]
    properties = function["parameters"]["properties"]

    assert "description" not in function
    assert all("description" not in value for value in properties.values())
    assert properties["tool_name"]["enum"] == ["code_execution_tool"]
    assert sorted(function["parameters"]["required"]) == REQUIRED


@pytest.mark.parametrize(
    ("variant", "marker"),
    [
        ("default", "tool_args: key value pairs tool arguments"),
        ("native", "tool_args: that tool's arguments as key value pairs"),
        ("own", "tool_args: that tool's arguments as key value pairs"),
    ],
)
def test_every_prompt_variant_lists_the_envelope_fields(
    scratch: Agent, monkeypatch: pytest.MonkeyPatch, variant: str, marker: str
):
    monkeypatch.setattr(
        scratch, "get_chat_model", lambda: chat_model(a0_tool_prompt=variant)
    )
    main = scratch.read_prompt("agent.system.main.md")
    data: dict[str, Any] = {
        "args": (scratch, "agent.system.main.md"),
        "kwargs": {},
        "result": main,
    }

    prompt_view.A0MetaToolSystemPrompt(agent=scratch).execute(data=data)

    assert marker in data["result"]


@pytest.mark.asyncio
async def test_a_reloaded_plugin_still_sends_the_a0_tool(
    monkeypatch: pytest.MonkeyPatch, provider: FakeProvider, scratch: Agent
):
    reloaded = _load(
        PLUGIN_ROOT / "helpers" / "meta_tool.py", "a0_meta_tool_helpers_reloaded"
    )
    setattr(reloaded, "available_tool_names", lambda agent: TOOL_NAMES)
    monkeypatch.setitem(sys.modules, HELPER_MODULE, reloaded)
    reloaded_hook = _load(HOOK_PATH, "a0_meta_tool_hook_reloaded")
    setattr(reloaded_hook, "available_tool_names", lambda agent: TOOL_NAMES)

    async def dispatch(point: str, agent: Agent | None = None, **kwargs: Any) -> None:
        if point == "chat_model_call_before":
            reloaded_hook.A0MetaTool(agent=agent).execute(**kwargs)

    monkeypatch.setattr(extension, "call_extensions_async", dispatch)

    await turn(scratch, provider, a0_chunks(call_id="call_1"))

    request = provider.requests[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["a0"]
    assert request["tool_choice"] == "required"

from __future__ import annotations

import inspect
import json
import os
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from helpers import cache, files, history, litellm_transport, subagents
from helpers.llm_result import (
    RESPONSE_METADATA_KEY,
    LLMResult,
    function_call_output_item,
    metadata_from_llm_result,
    result_from_metadata,
)
from helpers.responses_tools import (
    build_responses_function_tools,
    project_system_prompt,
)
from helpers.tool import coerce_bool
from models import get_litellm_global_kwargs
from usr.plugins.a0_meta_tool.helpers.reasoning import ObservedStream as ReasoningStream
from usr.plugins.a0_meta_tool.helpers.reasoning import (
    complete_turn,
    pop_flag,
    remember,
    replay,
    turns_for,
)

META_TOOL_NAME = "a0"

ENABLED_KWARG = "a0_meta_tool"
PROMPT_KWARG = "a0_tool_prompt"
GREETING_KWARG = "a0_greeting"
PROMPT_VARIANTS = ("default", "native", "own")
GREETING_OFF = "off"
GREETING_VARIANTS = ("text", "native", GREETING_OFF)
USER_TOOL_FIELDS = ("tools", "tool_choice", "parallel_tool_calls", "function_call")
CHOICE_CACHE_AREA = "a0_meta_tool_tool_choice"
GREETING_DATA_KEY = "a0_meta_tool_greeting"
_INSTRUCTION_ROLES = frozenset({"system", "developer"})

OWN_PROMPT_FILE = "a0_meta_tool.communication.md"
ENVELOPE_PROMPT_FILE = "a0_meta_tool.envelope.md"
GREETING_RESULT_FILE = "a0_meta_tool.greeting_result.md"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
GREETING_CALL_ID = "a0_greeting"
GREETING_RESULT = files.read_prompt_file(
    GREETING_RESULT_FILE, _directories=[str(PROMPTS_DIR)]
).strip()
GREETING_ANSWER = json.dumps(
    {"tool_name": "response", "tool_result": GREETING_RESULT},
    ensure_ascii=False,
    separators=(",", ":"),
)


def _a0_function(tool_names: Iterable[str]) -> dict[str, Any]:
    tool_name: dict[str, Any] = {"type": "string"}
    names = sorted(tool_names)
    if names:
        tool_name["enum"] = names
    return {
        "name": META_TOOL_NAME,
        "parameters": {
            "type": "object",
            "properties": {
                "thoughts": {"type": "array", "items": {"type": "string"}},
                "headline": {"type": "string"},
                "tool_name": tool_name,
                "tool_args": {"type": "object", "additionalProperties": True},
            },
            "required": ["thoughts", "headline", "tool_name", "tool_args"],
            "additionalProperties": False,
        },
    }


def build_meta_tool(tool_names: Iterable[str]) -> dict[str, Any]:
    return {"type": "function", "function": _a0_function(tool_names)}


def build_responses_tool(tool_names: Iterable[str]) -> dict[str, Any]:
    return {"type": "function", **_a0_function(tool_names)}


def available_tool_names(agent: Any) -> list[str]:
    _, name_map = build_responses_function_tools(agent)
    return sorted(set(name_map.values()))


def _model_kwargs(model: Any) -> dict[str, Any]:
    kwargs = getattr(model, "kwargs", None)
    return kwargs if isinstance(kwargs, dict) else {}


def meta_enabled(model: Any) -> bool:
    value = _model_kwargs(model).get(ENABLED_KWARG)
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    name = str(value).strip().lower()
    enabled = coerce_bool(name, False)
    if str(enabled).lower() != name:
        raise ValueError(f"{ENABLED_KWARG} must be true or false, not {value!r}")
    return enabled


def _variant(value: Any, variants: tuple[str, ...], fallback: str) -> str:
    name = str(value or "").strip().lower()
    return name if name in variants else fallback


def _user_tool_fields(*sources: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for source in sources:
        if not isinstance(source, dict):
            continue
        for field in USER_TOOL_FIELDS:
            if source.get(field) is not None:
                fields[field] = source[field]
    return fields


def meta_options(model: Any, call_kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = _model_kwargs(model)
    enabled = meta_enabled(model)
    prompt = _variant(kwargs.get(PROMPT_KWARG), PROMPT_VARIANTS, "own")
    greeting = _variant(kwargs.get(GREETING_KWARG), GREETING_VARIANTS, "native")
    if not enabled:
        prompt = "default"
        greeting = "text" if greeting == "native" else greeting
    return {
        "prompt": prompt,
        "greeting": greeting,
        "user_fields": _user_tool_fields(
            get_litellm_global_kwargs(), kwargs, call_kwargs
        ),
    }


def prompt_options(agent: Any) -> dict[str, Any] | None:
    model = agent.get_chat_model()
    if meta_enabled(model) and not available_tool_names(agent):
        return None
    return meta_options(model, {})


def drop_meta_kwargs(kwargs: dict[str, Any]) -> None:
    kwargs.pop(ENABLED_KWARG, None)
    kwargs.pop(PROMPT_KWARG, None)
    kwargs.pop(GREETING_KWARG, None)


def _with_meta_tool(tools: Any, tool: dict[str, Any]) -> list[Any]:
    if tools is None:
        return [tool]
    return [*(tools if isinstance(tools, list) else [tools]), tool]


def _model_key(kwargs: dict[str, Any]) -> str:
    api_base = (
        kwargs.get("api_base")
        or kwargs.get("base_url")
        or kwargs.get("api_base_url")
        or ""
    )
    parts = (
        kwargs.get("model") or "",
        kwargs.get("custom_llm_provider") or "",
        api_base,
    )
    return "|".join(str(part) for part in parts)


def choice_rejected(kwargs: dict[str, Any]) -> bool:
    return cache.has(CHOICE_CACHE_AREA, _model_key(kwargs))


def remember_choice_rejected(kwargs: dict[str, Any]) -> None:
    cache.add(CHOICE_CACHE_AREA, _model_key(kwargs), True)


def forget_choice_rejections() -> None:
    cache.clear(CHOICE_CACHE_AREA)


def prompt_replacements(agent: Any, prompt: str) -> dict[str, str]:
    if prompt == "default":
        return {}
    text_section = agent.read_prompt("agent.system.main.communication.md")
    directories = [str(PROMPTS_DIR), *subagents.get_paths(agent, "prompts")]
    if prompt == "native":
        native = agent.read_prompt("agent.system.main.communication.native.md")
        envelope = files.read_prompt_file(
            ENVELOPE_PROMPT_FILE, _directories=directories, _agent=agent
        )
        return {text_section: f"{native}\n\n{envelope.rstrip()}"}
    own = files.read_prompt_file(
        OWN_PROMPT_FILE, _directories=directories, _agent=agent
    )
    return {text_section: own.rstrip("\n")}


def project_prompt(items: list[Any], agent: Any, prompt: str) -> list[Any]:
    if prompt == "default" or agent is None:
        return items
    return project_system_prompt(items, prompt_replacements(agent, prompt))


def remember_greeting(agent: Any, seed: str, greeting: str) -> None:
    data = getattr(agent, "data", None)
    if isinstance(data, dict):
        data[GREETING_DATA_KEY] = {"seed": seed, "greeting": greeting}


def seeded_greeting(agent: Any, records: Iterable[Any]) -> tuple[str, str, bool]:
    data = getattr(agent, "data", None)
    kept = data.get(GREETING_DATA_KEY) if isinstance(data, dict) else None
    if isinstance(kept, dict):
        return str(kept.get("seed") or ""), str(kept.get("greeting") or ""), True
    previous: dict[str, Any] = {}
    for record in records:
        if record.get("ai"):
            metadata = previous.get("metadata")
            if not isinstance(metadata, dict) or not metadata.get("initial_seed"):
                return "", "", False
            return _rendered(previous) or "", _rendered(record) or "", False
        previous = record
    return "", "", False


def _is_message(item: Any, role: str, text: str) -> bool:
    return (
        isinstance(item, dict)
        and item.get("role") == role
        and _message_text(item.get("content")) == text
    )


def _message_position(items: list[Any], role: str, text: str) -> int:
    if not text:
        return -1
    for position, item in enumerate(items):
        if _is_message(item, role, text):
            return position
    return -1


def _first_turn_position(items: list[Any]) -> int:
    for position, item in enumerate(items):
        if not (isinstance(item, dict) and item.get("role") in _INSTRUCTION_ROLES):
            return position
    return len(items)


def _greeting_chat_pair(text: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": GREETING_CALL_ID,
                    "type": "function",
                    "function": {"name": META_TOOL_NAME, "arguments": text},
                }
            ],
        },
        {"role": "tool", "tool_call_id": GREETING_CALL_ID, "content": GREETING_ANSWER},
    ]


def _greeting_responses_pair(text: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function_call",
            "id": f"fc_{GREETING_CALL_ID}",
            "call_id": GREETING_CALL_ID,
            "name": META_TOOL_NAME,
            "arguments": text,
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": GREETING_CALL_ID,
            "output": GREETING_ANSWER,
        },
    ]


def project_greeting_records(
    records: list[Any], seed: str, greeting: str, mode: str, seeded: bool
) -> list[Any]:
    if not seed or not greeting:
        return records
    if mode == GREETING_OFF:
        return _without_greeting_record(records, seed, greeting)
    if not seeded:
        return records
    return [
        {"ai": False, "content": seed},
        *_greeting_turn(greeting, mode == "native"),
        *records,
    ]


def _greeting_turn(greeting: str, native: bool) -> list[dict[str, Any]]:
    if not native:
        return [{"ai": True, "content": greeting}]
    call = LLMResult.from_chat(
        response="",
        output_items=[
            {
                "type": "function_call",
                "id": f"fc_{GREETING_CALL_ID}",
                "call_id": GREETING_CALL_ID,
                "name": META_TOOL_NAME,
                "arguments": greeting,
                "status": "completed",
            }
        ],
    )
    return [
        {
            "ai": True,
            "content": call.function_calls_text(),
            "metadata": metadata_from_llm_result(call),
        },
        {
            "ai": False,
            "content": GREETING_ANSWER,
            "metadata": {
                RESPONSE_METADATA_KEY: {
                    "input_items": [
                        function_call_output_item(GREETING_CALL_ID, GREETING_RESULT)
                    ],
                    "output_items": [],
                    "mode": "responses",
                    "state": "provider",
                }
            },
        },
    ]


def _without_greeting_record(records: list[Any], seed: str, greeting: str) -> list[Any]:
    position = next(
        (
            index
            for index, record in enumerate(records)
            if record.get("ai") and _rendered(record) == greeting
        ),
        -1,
    )
    if position < 1:
        return records
    previous = records[position - 1]
    if (
        not isinstance(previous, dict)
        or previous.get("ai")
        or _rendered(previous) != seed
    ):
        return records
    return [*records[: position - 1], *records[position + 1 :]]


def project_greeting(
    items: list[Any],
    seed: str,
    greeting: str,
    mode: str,
    pair: Callable[[str], list[dict[str, Any]]],
) -> list[Any]:
    if not greeting or not seed:
        return items
    position = _message_position(items, "assistant", greeting)
    if position >= 0:
        if mode == "native":
            return [*items[:position], *pair(greeting), *items[position + 1 :]]
        if mode == GREETING_OFF:
            kept = [*items[:position], *items[position + 1 :]]
            previous = items[position - 1] if position else None
            if isinstance(previous, dict) and previous.get("role") == "user":
                rest = _remainder(previous.get("content"), seed)
                if rest is _NO_REMAINDER:
                    del kept[position - 1]
                elif rest is not _UNMATCHED:
                    kept[position - 1] = {**previous, "content": rest}
            return kept
        return items
    if mode == GREETING_OFF:
        return items
    at = _first_turn_position(items)
    shown = (
        pair(greeting)
        if mode == "native"
        else [{"role": "assistant", "content": greeting}]
    )
    return [*items[:at], {"role": "user", "content": seed}, *shown, *items[at:]]


def trace(event: str, **fields: Any) -> None:
    path = os.environ.get("A0_META_TOOL_TRACE")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, **fields}) + "\n")


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _recorded_output_ids(messages: list[Any]) -> Counter[str]:
    ids: Counter[str] = Counter()
    for message in messages:
        result = result_from_metadata(message.metadata)
        for item in result.input_items if result else []:
            if item.get("type") == "function_call_output":
                ids[str(item.get("call_id") or "")] += 1
    return ids


def outputs_recorded(agent: Any, call_id: str, since: int) -> int:
    return _recorded_output_ids(agent.history.all_messages()[since:])[call_id]


def _turn_answers(records: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    answers: dict[str, list[str]] = {}
    for record in records:
        if record.get("ai"):
            break
        result = _result(record)
        for item in result.input_items if result else []:
            if item.get("type") == "function_call_output":
                answers.setdefault(str(item.get("call_id") or ""), []).append(
                    _rendered(record) or ""
                )
    return answers


@dataclass(frozen=True)
class _ReplayEntry:
    call_id: str
    call_item: dict[str, Any]
    result_text: str = ""


def _result(record: dict[str, Any]) -> LLMResult | None:
    return result_from_metadata(record.get("metadata"))


def rendered_message(content: Any) -> str:
    if content is None:
        return ""
    messages = history.output_langchain([{"ai": False, "content": content}])
    rendered = messages[0].content if messages else None
    return rendered if isinstance(rendered, str) else ""


def _rendered(record: dict[str, Any]) -> str | None:
    content = record.get("content")
    return None if content is None else rendered_message(content)


def _json_object(text: Any) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


_TEXT_BLOCKS = {"text", "input_text", "output_text"}
_NO_REMAINDER: Any = object()
_UNMATCHED: Any = object()


def _message_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        block = content[0]
        if block.get("type") in _TEXT_BLOCKS and isinstance(block.get("text"), str):
            return block["text"]
    return None


def _cache_marker(content: Any) -> dict[str, Any] | None:
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        marker = content[0].get("cache_control")
        return marker if isinstance(marker, dict) else None
    return None


def _blocks_remainder(blocks: list[Any], result_text: str) -> Any:
    for index, block in enumerate(blocks):
        if (
            isinstance(block, dict)
            and block.get("type") in _TEXT_BLOCKS
            and block.get("text") == result_text
        ):
            return [*blocks[:index], *blocks[index + 1 :]] or _NO_REMAINDER
    return _UNMATCHED


def _remainder(content: Any, result_text: str) -> Any:
    if isinstance(content, list):
        return _blocks_remainder(content, result_text)
    if isinstance(content, str):
        if content == result_text:
            return _NO_REMAINDER
        if content.startswith(result_text + "\n"):
            return content[len(result_text) + 1 :] or _NO_REMAINDER
        if content.endswith("\n" + result_text):
            return content[: -(len(result_text) + 1)] or _NO_REMAINDER
        middle = "\n" + result_text + "\n"
        if middle in content:
            head, _, tail = content.partition(middle)
            return "\n".join(part for part in (head, tail) if part) or _NO_REMAINDER
    return _UNMATCHED


def _chat_pair(
    entry: _ReplayEntry, call_message: dict[str, Any]
) -> list[dict[str, Any]]:
    call = entry.call_item
    result: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": entry.call_id,
        "content": entry.result_text,
    }
    marker = _cache_marker(call_message.get("content"))
    if marker is not None:
        result["cache_control"] = marker
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": entry.call_id,
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
            ],
        },
        result,
    ]


def _responses_pair(
    entry: _ReplayEntry, _call_message: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        entry.call_item,
        {
            "type": "function_call_output",
            "call_id": entry.call_id,
            "output": entry.result_text,
        },
    ]


class Replay:
    def __init__(
        self, entries: dict[str, list[list[_ReplayEntry]]] | None = None
    ) -> None:
        self._entries: dict[str, list[list[_ReplayEntry]]] = entries or {}

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> Replay:
        records = list(records)
        entries: dict[str, list[list[_ReplayEntry]]] = {}
        for position, record in enumerate(records):
            if not record.get("ai"):
                continue
            result = _result(record)
            if result is None:
                continue
            calls = result.function_calls
            if not calls or any(call.name != META_TOOL_NAME for call in calls):
                continue
            call_text = _rendered(record)
            if call_text is None or _json_object(call_text) != _json_object(
                result.function_calls_text()
            ):
                continue
            if any(
                not call.call_id or not isinstance(call.raw.get("arguments"), str)
                for call in calls
            ):
                continue
            answers = _turn_answers(records[position + 1 :])
            turn: list[_ReplayEntry] = []
            for call in calls:
                texts = answers.get(call.call_id, [])
                turn.append(
                    _ReplayEntry(
                        call.call_id,
                        call.raw,
                        texts.pop(0) if texts else "",
                    )
                )
            entries.setdefault(call_text, []).append(turn)
        return cls(entries)

    def chat(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._project(messages, _chat_pair)

    def responses(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._project(items, _responses_pair)

    def _project(
        self,
        items: list[dict[str, Any]],
        pair: Callable[[_ReplayEntry, dict[str, Any]], list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        projected: list[dict[str, Any]] = []
        consumed: dict[str, int] = {}
        position = 0
        while position < len(items):
            following = items[position + 1] if position + 1 < len(items) else None
            match = self._match(items[position], following, consumed)
            if match is None:
                projected.append(items[position])
                position += 1
                continue
            entries, leftover = match
            for entry in entries:
                projected.extend(pair(entry, items[position]))
            if leftover is not None:
                projected.append(leftover)
            position += 2
        return projected

    def _match(
        self,
        item: Any,
        following: Any,
        consumed: dict[str, int],
    ) -> tuple[list[_ReplayEntry], dict[str, Any] | None] | None:
        if not isinstance(item, dict) or item.get("role") != "assistant":
            return None
        text = _message_text(item.get("content"))
        if text is None:
            return None
        turns = self._entries.get(text)
        if not turns:
            return None
        position = consumed.get(text, 0)
        consumed[text] = position + 1
        if position >= len(turns) or not isinstance(following, dict):
            return None
        entries = turns[position]
        if any(not entry.result_text for entry in entries):
            return None
        if following.get("role") != "user":
            return None
        remainder: Any = following.get("content")
        for entry in entries:
            remainder = _remainder(remainder, entry.result_text)
            if remainder is _UNMATCHED or remainder is _NO_REMAINDER:
                break
        if remainder is _UNMATCHED:
            return None
        leftover = (
            None if remainder is _NO_REMAINDER else {**following, "content": remainder}
        )
        return entries, leftover


@dataclass
class _ToolCall:
    name: str = ""
    held: str = ""


def _event_key(event: Any, item: Any = None) -> str:
    key = _get(event, "item_id") or _get(item, "id")
    if key:
        return str(key)
    index = _get(event, "output_index")
    return f"output:{index}" if index is not None else ""


_OUTPUT_ITEM_EVENTS = {"response.output_item.added", "response.output_item.done"}
_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
_ARGUMENTS_DONE = "response.function_call_arguments.done"


@dataclass
class MetaTurn:
    sink: Callable[[str, str], Awaitable[Any]]
    names: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    stream: _ObservedStream | None = None
    agent: Any = None
    enabled: bool = True
    prompt: str = "own"
    greeting: str = "native"
    user_fields: dict[str, Any] = field(default_factory=dict)
    forced: bool = False
    continued: bool = False

    async def passthrough(self, delta: str, full: str) -> Any:
        if self.stream is None or self.stream.chosen is None:
            return await self.sink(delta, full)
        return None

    def chat_request(self, kwargs: dict[str, Any]) -> None:
        self.continued = False
        messages = kwargs.get("messages")
        if isinstance(messages, list):
            replay = Replay.from_records(self.records).chat if self.enabled else None
            kwargs["messages"] = self._projected(messages, replay, _greeting_chat_pair)
        if not self.enabled:
            return
        kwargs.update(self.user_fields)
        kwargs["tools"] = _with_meta_tool(
            self.user_fields.get("tools"), build_meta_tool(self.names)
        )
        self.forced = self._tool_fields(kwargs)

    def responses_request(self, kwargs: dict[str, Any]) -> None:
        self.continued = bool(kwargs.get("previous_response_id"))
        items = kwargs.get("input")
        if isinstance(items, list):
            replay = (
                Replay.from_records(self.records).responses if self.enabled else None
            )
            kwargs["input"] = self._projected(items, replay, _greeting_responses_pair)
        if not self.enabled:
            return
        self.forced = self._tool_fields(kwargs)

    def _tool_fields(self, kwargs: dict[str, Any]) -> bool:
        if "parallel_tool_calls" not in kwargs:
            kwargs["parallel_tool_calls"] = False
        if "tool_choice" in self.user_fields or "function_call" in self.user_fields:
            return False
        if choice_rejected(kwargs):
            kwargs.pop("tool_choice", None)
            return False
        kwargs["tool_choice"] = "required"
        return True

    def _projected(
        self,
        items: list[Any],
        replay: Callable[[list[Any]], list[Any]] | None,
        pair: Callable[[str], list[dict[str, Any]]],
    ) -> list[Any]:
        projected = replay(items) if replay is not None else items
        seed, greeting, seeded = seeded_greeting(self.agent, self.records)
        if not self.continued and not seeded:
            projected = project_greeting(projected, seed, greeting, self.greeting, pair)
        return project_prompt(projected, self.agent, self.prompt)


class _ObservedStream:
    def __init__(self, stream: Any, turn: MetaTurn, responses: bool) -> None:
        self._stream: Any = stream
        self._turn: MetaTurn = turn
        self._responses: bool = responses
        self._iterator: Any = stream.__aiter__()
        self._calls: dict[str, _ToolCall] = {}
        self._chosen: str | None = None
        self.arguments: str = ""
        self.chunks: int = 0
        self._ended: bool = False
        turn.stream = self

    @property
    def chosen(self) -> str | None:
        return self._chosen

    def __aiter__(self) -> _ObservedStream:
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self._iterator.__anext__()
        except BaseException:
            self._end()
            raise
        if self._responses:
            await self._observe_event(chunk)
        else:
            await self._observe_chunk(chunk)
        return chunk

    async def aclose(self) -> None:
        self._end()
        close = getattr(self._stream, "aclose", None)
        if close is None:
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    def _end(self) -> None:
        if self._ended:
            return
        self._ended = True
        trace("stream_end", chunks=self.chunks, accumulated=len(self.arguments))

    async def _observe_chunk(self, chunk: Any) -> None:
        choices = _get(chunk, "choices") or []
        if not choices:
            return
        delta = _get(choices[0], "delta") or {}
        for position, call in enumerate(_get(delta, "tool_calls") or []):
            function = _get(call, "function") or {}
            index = _get(call, "index")
            key = str(index if index is not None else _get(call, "id") or position)
            await self._forward(
                key,
                str(_get(function, "name") or ""),
                str(_get(function, "arguments") or ""),
            )

    async def _observe_event(self, event: Any) -> None:
        kind = _get(event, "type") or ""
        if kind in _OUTPUT_ITEM_EVENTS:
            item = _get(event, "item") or {}
            if _get(item, "type") != "function_call":
                return
            key = _event_key(event, item)
            await self._forward(key, str(_get(item, "name") or ""), "")
            if key == self._chosen and kind.endswith(".done") and not self.arguments:
                await self._forward(key, "", str(_get(item, "arguments") or ""))
        elif kind == _ARGUMENTS_DELTA:
            await self._forward(_event_key(event), "", str(_get(event, "delta") or ""))
        elif kind == _ARGUMENTS_DONE:
            key = _event_key(event)
            await self._forward(key, str(_get(event, "name") or ""), "")
            if key == self._chosen and not self.arguments:
                await self._forward(key, "", str(_get(event, "arguments") or ""))

    async def _forward(self, key: str, name: str, piece: str) -> None:
        call = self._calls.setdefault(key, _ToolCall())
        if name and not call.name:
            call.name = name
        if call.name == META_TOOL_NAME and self._chosen is None:
            self._chosen = key
        if key != self._chosen:
            if not call.name:
                call.held += piece
            return
        piece = call.held + piece
        call.held = ""
        if not piece:
            return
        self.arguments += piece
        self.chunks += 1
        await self._turn.sink(piece, self.arguments)
        trace("delta", length=len(piece), accumulated=len(self.arguments))


_ACTIVE_TURN: ContextVar[MetaTurn | None] = ContextVar(
    "a0_meta_tool_turn", default=None
)


def activate(turn: MetaTurn) -> Token[MetaTurn | None]:
    return _ACTIVE_TURN.set(turn)


def deactivate(token: Token[MetaTurn | None]) -> None:
    _ACTIVE_TURN.reset(token)


_TAP = "_a0_meta_tool_original"
_TAPPED = ("acompletion", "aresponses")


def install_stream_tap() -> None:
    _tap("acompletion", responses=False)
    _tap("aresponses", responses=True)


def uninstall_stream_tap() -> None:
    for name in _TAPPED:
        original = getattr(getattr(litellm_transport, name), _TAP, None)
        if original is not None:
            setattr(litellm_transport, name, original)


def _rejects_tool_choice(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status not in (400, 422):
        return False
    parts = [str(error)]
    for name in ("message", "body"):
        parts.append(str(getattr(error, name, "") or ""))
    parts.append(str(getattr(getattr(error, "response", None), "text", "") or ""))
    text = "".join(parts).lower().replace("_", "").replace(" ", "")
    return "toolchoice" in text


def _tap(name: str, responses: bool) -> None:
    current = getattr(litellm_transport, name)
    earlier = getattr(current, _TAP, None)
    if earlier is not None:
        current = earlier

    @wraps(current)
    async def tapped(*args: Any, **kwargs: Any) -> Any:
        drop_meta_kwargs(kwargs)
        reuse = pop_flag(kwargs)
        turn = _ACTIVE_TURN.get()
        if turn is None:
            return await current(*args, **kwargs)
        if responses:
            turn.responses_request(kwargs)
        else:
            turn.chat_request(kwargs)
        if not reuse or responses:
            result = await _call(current, args, kwargs, turn)
            if not kwargs.get("stream") or result is None:
                return result
            return _ObservedStream(result, turn, responses)
        turns = turns_for(turn.agent)
        model = str(kwargs.get("model") or "")
        kwargs["messages"] = replay(kwargs["messages"], turns, model)
        result = await _call(current, args, kwargs, turn)
        if not kwargs.get("stream") or result is None:
            remember(turns, complete_turn(result, model))
            return result
        return _ObservedStream(ReasoningStream(result, turns, model), turn, responses)

    setattr(tapped, _TAP, current)
    setattr(litellm_transport, name, tapped)


async def _call(
    current: Any, args: tuple[Any, ...], kwargs: dict[str, Any], turn: MetaTurn
) -> Any:
    try:
        return await current(*args, **kwargs)
    except Exception as error:
        if not turn.forced or not _rejects_tool_choice(error):
            raise
        kwargs.pop("tool_choice", None)
        remember_choice_rejected(kwargs)
        trace("tool_choice_demoted", model=_model_key(kwargs))
        return await current(*args, **kwargs)

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from helpers.litellm_transport import (
    ChatCompletionsStreamParser,
    ChatCompletionsTransport,
)
from helpers.tool import coerce_bool

FLAG = "a0_reuse_reasoning"
DATA_KEY = "_a0_reuse_reasoning"


@dataclass(frozen=True)
class Turn:
    model: str
    replay_text: str
    reasoning_content: str = ""
    encrypted_reasoning: Any = None

    def fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if self.reasoning_content:
            fields["reasoning_content"] = self.reasoning_content
        if self.encrypted_reasoning is not None:
            fields["encrypted_reasoning"] = self.encrypted_reasoning
        return fields


class TurnReasoning:
    def __init__(self) -> None:
        self.text: str = ""
        self.sealed_text: str = ""
        self.sealed_objects: list[Any] = []

    def feed(self, source: Any) -> None:
        reasoning = _get(source, "reasoning_content")
        if isinstance(reasoning, str):
            self.text += reasoning
        sealed = _get(source, "encrypted_reasoning")
        if isinstance(sealed, str):
            self.sealed_text += sealed
        elif sealed is not None and sealed not in self.sealed_objects:
            self.sealed_objects.append(sealed)

    @property
    def encrypted(self) -> Any:
        if self.sealed_objects:
            return self.sealed_objects[-1]
        return self.sealed_text or None

    def turn(self, model: str, content: Any) -> Turn | None:
        text = _text(content)
        if not text.strip() or not (self.text or self.encrypted is not None):
            return None
        return Turn(model, text, self.text, self.encrypted)


def pop_flag(kwargs: dict[str, Any]) -> bool:
    return coerce_bool(kwargs.pop(FLAG, None), False)


def turns_for(agent: Any) -> list[Turn]:
    turns = agent.get_data(DATA_KEY)
    if not isinstance(turns, list):
        turns = []
        agent.set_data(DATA_KEY, turns)
    return turns


def remember(turns: list[Turn], turn: Turn | None) -> None:
    if turn is not None:
        turns.append(turn)


def replay(messages: Any, turns: list[Turn], model: str) -> Any:
    if not isinstance(messages, list) or not turns:
        return messages
    matched = _paired_from_end(messages, turns, model)
    return [
        {**message, **matched[index].fields()} if index in matched else message
        for index, message in enumerate(messages)
    ]


def complete_turn(response: Any, model: str) -> Turn | None:
    choices = _get(response, "choices") or []
    if not choices:
        return None
    message = _get(choices[0], "message") or {}
    reasoning = TurnReasoning()
    reasoning.feed(message)
    return reasoning.turn(model, _replay_text(message))


class ObservedStream:
    def __init__(self, stream: Any, turns: list[Turn], model: str) -> None:
        self._iterator: Any = stream.__aiter__()
        self._turns: list[Turn] = turns
        self._model: str = model
        self._reasoning: TurnReasoning = TurnReasoning()
        self._parser: ChatCompletionsStreamParser = ChatCompletionsStreamParser()
        self._content: str = ""
        self._stored: bool = False
        self._failed: bool = False

    def __aiter__(self) -> ObservedStream:
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._store()
            raise
        except BaseException:
            self._failed = True
            raise
        self._observe(chunk)
        return chunk

    async def aclose(self) -> None:
        self._store()
        close = getattr(self._iterator, "aclose", None)
        if close is not None:
            await close()

    def _observe(self, chunk: Any) -> None:
        choices = _get(chunk, "choices") or []
        if not choices:
            return
        delta = _get(choices[0], "delta") or {}
        self._reasoning.feed(delta)
        self._parser.parse(chunk)
        content = _get(delta, "content")
        if isinstance(content, str):
            self._content += content

    def _store(self) -> None:
        if self._stored or self._failed:
            return
        self._stored = True
        text = self._parser.function_calls_text() or self._content
        remember(self._turns, self._reasoning.turn(self._model, text))


def _paired_from_end(
    messages: list[Any], turns: list[Turn], model: str
) -> dict[int, Turn]:
    matched: dict[int, Turn] = {}
    position = len(turns) - 1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        text = _replay_text(message)
        for candidate in range(position, -1, -1):
            turn = turns[candidate]
            if turn.model == model and _same(turn.replay_text, text):
                matched[index] = turn
                position = candidate - 1
                break
    return matched


def _same(stored: str, text: str) -> bool:
    if stored == text:
        return True
    left = _canonical(stored)
    return left is not None and left == _canonical(text)


def _canonical(value: str) -> str | None:
    try:
        return json.dumps(json.loads(value), sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def _replay_text(message: Any) -> str:
    return ChatCompletionsTransport.tool_calls_text(
        _get(message, "tool_calls")
    ) or _text(_get(message, "content"))


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""

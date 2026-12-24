from typing import Any, override

from helpers import litellm_transport
from helpers.extension import Extension
from helpers.llm_result import LLMResult
from usr.plugins.a0_meta_tool.helpers.meta_tool import (
    MetaTurn,
    activate,
    available_tool_names,
    build_responses_tool,
    deactivate,
    install_stream_tap,
    meta_enabled,
    meta_options,
)

KEEP_TEXT_PROMPT: dict[str, str] = {}


async def _run_turn(
    agent: Any,
    model: Any,
    kwargs: dict[str, Any],
    *,
    tool_names: list[str],
    enabled: bool,
) -> LLMResult:
    options = meta_options(model, kwargs)
    turn = MetaTurn(
        sink=kwargs["response_callback"],
        names=tool_names,
        records=agent.loop_data.history_output,
        agent=agent,
        enabled=enabled,
        prompt=options["prompt"],
        greeting=options["greeting"],
        user_fields=options["user_fields"],
    )
    kwargs["response_callback"] = turn.passthrough
    token = activate(turn)
    try:
        return await model.unified_turn(**kwargs)
    finally:
        deactivate(token)


class MetaToolModel:
    def __init__(self, agent: Any, model: Any, tool_names: list[str]) -> None:
        self._agent: Any = agent
        self._model: Any = model
        self._tool_names: list[str] = tool_names

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    async def unified_turn(self, **kwargs: Any) -> LLMResult:
        return await _run_turn(
            self._agent, self._model, kwargs, tool_names=self._tool_names, enabled=True
        )


class GreetingTextModel:
    def __init__(self, agent: Any, model: Any) -> None:
        self._agent: Any = agent
        self._model: Any = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    async def unified_turn(self, **kwargs: Any) -> LLMResult:
        return await _run_turn(
            self._agent, self._model, kwargs, tool_names=[], enabled=False
        )


class A0MetaTool(Extension):
    @override
    def execute(self, **kwargs: Any) -> None:
        call_data = kwargs["call_data"]
        model = call_data.get("model")
        if (
            self.agent is None
            or model is None
            or call_data.get("response_callback") is None
        ):
            return
        if not meta_enabled(model):
            call_data["model"] = GreetingTextModel(self.agent, model)
            return
        names = available_tool_names(self.agent)
        if not names:
            return
        if (
            litellm_transport.TransportMode.from_value(
                getattr(model, "kwargs", {}).get("a0_api_mode")
            )
            is litellm_transport.TransportMode.RESPONSES
        ):
            call_data["a0_responses_function_tools"] = [build_responses_tool(names)]
            call_data["responses_prompt_replacements"] = KEEP_TEXT_PROMPT
        call_data["model"] = MetaToolModel(self.agent, model, names)


install_stream_tap()

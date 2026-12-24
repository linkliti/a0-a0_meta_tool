from __future__ import annotations

from pathlib import Path
from typing import Any

from helpers import extract_tools, files, response_recovery
from helpers.errors import InterventionException
from helpers.llm_result import function_call_output_item
from helpers.settings import get_settings
from helpers.strings import sanitize_string
from helpers.tool import Response
from usr.plugins.a0_meta_tool.helpers.meta_tool import (
    META_TOOL_NAME,
    meta_enabled,
    outputs_recorded,
)

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
MISFORMAT_NOTICE_FILE = "a0_meta_tool.misformat_notice.md"
MISFORMAT_GUIDANCE_FILE = "a0_meta_tool.misformat_guidance.md"
SELF_CALL_FILE = "a0_meta_tool.self_call.md"
TOOL_FAILED_FILE = "a0_meta_tool.tool_failed.md"
TOOL_NOT_FOUND_FILE = "a0_meta_tool.tool_not_found.md"
PARALLEL_TOOL_NAME = "parallel"
JOBS_KEY = "jobs"
CALLS_KEY = "tool_calls"


def _prompt(name: str, agent: Any, **values: Any) -> str:
    return files.read_prompt_file(
        name, _directories=[str(PROMPTS_DIR)], _agent=agent, **values
    ).strip()


def _record(agent: Any, message: str, **kwargs: Any) -> None:
    agent.hist_add_tool_result(
        META_TOOL_NAME, sanitize_string(message.strip()), **kwargs
    )


async def _answer(agent: Any, call: Any, message: str, since: int) -> Any:
    def record(text: str) -> None:
        _record(
            agent,
            text,
            _responses_output_item=function_call_output_item(call.call_id, text),
        )

    before = outputs_recorded(agent, call.call_id, since)
    try:
        inner, inner_args = extract_tools.normalize_tool_request(call.arguments)
    except ValueError:
        guidance = _prompt(MISFORMAT_GUIDANCE_FILE, agent)
        record(guidance)
        warning = agent.hist_add_warning(message=guidance)
        agent.context.log.log(
            type="warning",
            content=_prompt(MISFORMAT_NOTICE_FILE, agent),
            id=warning.id,
        )
        stop = response_recovery.record_unusable_response(
            agent, get_settings()["max_consecutive_unusable_responses"]
        )
        if stop is not None:
            raise stop
        return None
    if inner == META_TOOL_NAME:
        record(_prompt(SELF_CALL_FILE, agent))
        return None
    if (
        inner == PARALLEL_TOOL_NAME
        and isinstance(inner_args.get(JOBS_KEY), list)
        and CALLS_KEY not in inner_args
    ):
        inner_args = {
            **{key: value for key, value in inner_args.items() if key != JOBS_KEY},
            CALLS_KEY: inner_args[JOBS_KEY],
        }
    captured: list[Response] = []

    def factory(response: Response) -> dict[str, Any]:
        captured.append(response)
        return function_call_output_item(call.call_id, response.message)

    try:
        result = await agent._execute_tool_request(
            tool_name=inner,
            tool_args=inner_args,
            message=message,
            raw_tool_name=inner,
            responses_item_factory=factory,
        )
    except InterventionException:
        raise
    except Exception as error:
        detail = (
            f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        )
        if outputs_recorded(agent, call.call_id, since) == before:
            record(_prompt(TOOL_FAILED_FILE, agent, tool=inner, detail=detail))
        raise
    if not captured:
        record(_prompt(TOOL_NOT_FOUND_FILE, agent, tool=inner))
    elif outputs_recorded(agent, call.call_id, since) == before:
        response = captured[0]
        _record(agent, response.message, **(response.additional or {}))
    return result


def install(agent: Any) -> None:
    original = agent.process_llm_result_tools

    async def process_llm_result_tools(llm_result: Any) -> Any:
        calls = llm_result.function_calls
        if (
            not calls
            or any(call.name != META_TOOL_NAME for call in calls)
            or not meta_enabled(agent.get_chat_model())
        ):
            return await original(llm_result)
        since = len(agent.history.all_messages())
        await agent._log_response_builtin_items(llm_result)
        for call in calls:
            result = await _answer(agent, call, llm_result.response, since)
            if result is not None:
                return result
        return None

    agent.process_llm_result_tools = process_llm_result_tools

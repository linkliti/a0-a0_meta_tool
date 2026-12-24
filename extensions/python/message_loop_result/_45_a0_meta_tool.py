import json
from typing import Any, override

from extensions.python.before_main_llm_call._10_log_for_stream import build_heading
from helpers.extension import Extension
from helpers.llm_result import LLMResult
from usr.plugins.a0_meta_tool.helpers.meta_tool import META_TOOL_NAME

_ENVELOPE_KEYS = ("thoughts", "headline", "tool_name", "tool_args")


class A0MetaToolLog(Extension):
    @override
    def execute(
        self, *, result_data: dict[str, Any], loop_data: Any, **kwargs: Any
    ) -> None:
        if not self.agent or result_data.get("skip_default_processing"):
            return
        result: LLMResult = result_data["llm_result"]
        log_item = loop_data.params_temporary.get("log_item_generating")
        calls = result.function_calls
        if log_item is None or len(calls) != 1 or calls[0].name != META_TOOL_NAME:
            return
        envelope = calls[0].arguments
        if not isinstance(envelope.get("tool_name"), str) or not isinstance(
            envelope.get("tool_args"), dict
        ):
            return
        action = {key: envelope[key] for key in _ENVELOPE_KEYS if key in envelope}
        headline = action.get("headline")
        title = (
            headline.strip()
            if isinstance(headline, str) and headline.strip()
            else f"Using {action['tool_name']}"
        )
        log_item.update(
            heading=build_heading(self.agent, title),
            content=json.dumps(action, ensure_ascii=False),
            kvps={**(log_item.kvps or {}), **action},
        )

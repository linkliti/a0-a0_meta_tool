from pathlib import Path
from typing import Any, override

from helpers import files
from helpers.extension import Extension
from usr.plugins.a0_meta_tool.helpers.meta_tool import (
    meta_enabled,
    prompt_options,
    prompt_replacements,
)

MAIN_PROMPT = "agent.system.main.md"
PARALLEL_PROMPT = "agent.system.tool.parallel.md"
PARALLEL_JOBS_FILE = "a0_meta_tool.parallel.md"
PROMPTS_DIR = Path(__file__).resolve().parents[7] / "prompts"


class A0MetaToolSystemPrompt(Extension):
    @override
    def execute(self, **kwargs: Any) -> None:
        agent = self.agent
        data = kwargs["data"]
        result = data.get("result")
        if agent is None or not isinstance(result, str):
            return
        args = data["args"]
        name = (
            args[1]
            if isinstance(args, tuple) and len(args) > 1
            else data["kwargs"].get("file")
        )
        if name == PARALLEL_PROMPT:
            if meta_enabled(agent.get_chat_model()):
                data["result"] = files.read_prompt_file(
                    PARALLEL_JOBS_FILE, _directories=[str(PROMPTS_DIR)], _agent=agent
                ).rstrip("\n")
            return
        if name != MAIN_PROMPT:
            return
        options = prompt_options(agent)
        if options is None:
            return
        for source, target in prompt_replacements(agent, options["prompt"]).items():
            data["result"] = result.replace(source, target)
            result = data["result"]

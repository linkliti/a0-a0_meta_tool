import json
from pathlib import Path
from typing import Any, override

from helpers import files
from helpers.extension import Extension
from usr.plugins.a0_meta_tool.helpers.meta_tool import (
    remember_greeting,
    rendered_message,
)

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"
GREETING_FALLBACK_FILE = "a0_meta_tool.greeting_fallback.md"


class InitialMessage(Extension):
    @override
    def execute(self, **kwargs: Any) -> None:
        if not self.agent or self.agent.context.log.logs:
            return

        initial_user_message = self.agent.read_prompt(
            "fw.initial_user_message.md"
        ).strip()
        initial_message = self.agent.read_prompt("fw.initial_message.md")

        try:
            initial_message_json = json.loads(initial_message)
            initial_message = json.dumps(initial_message_json, separators=(",", ":"))
            initial_message_text = initial_message_json.get("tool_args", {}).get(
                "text",
                files.read_prompt_file(
                    GREETING_FALLBACK_FILE,
                    _directories=[str(PROMPTS_DIR)],
                    _agent=self.agent,
                ).strip(),
            )
        except (json.JSONDecodeError, TypeError):
            initial_message_text = initial_message

        seed = self.agent.parse_prompt(
            "fw.user_message.md",
            message=initial_user_message,
            attachments=[],
            system_message=[],
        )
        if isinstance(seed, dict):
            seed = {key: value for key, value in seed.items() if value}
        remember_greeting(self.agent, rendered_message(seed), initial_message)

        self.agent.context.log.log(
            type="response",
            content=initial_message_text,
            finished=True,
            update_progress="none",
        )

from typing import Any, override

from agent import LoopData
from helpers.extension import Extension
from usr.plugins.a0_meta_tool.helpers.meta_tool import (
    project_greeting_records,
    prompt_options,
    seeded_greeting,
)


class A0MetaToolGreeting(Extension):
    @override
    def execute(self, **kwargs: Any) -> None:
        agent = self.agent
        if agent is None:
            return
        loop_data: LoopData = kwargs["loop_data"]
        options = prompt_options(agent)
        if options is None:
            return
        seed, greeting, seeded = seeded_greeting(agent, loop_data.history_output)
        loop_data.history_output = project_greeting_records(
            loop_data.history_output, seed, greeting, options["greeting"], seeded
        )

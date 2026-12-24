from typing import Any, override

from helpers.extension import Extension
from usr.plugins.a0_meta_tool.helpers.dispatch import install


class A0MetaToolInit(Extension):
    @override
    def execute(self, **kwargs: Any) -> None:
        if self.agent is not None:
            install(self.agent)

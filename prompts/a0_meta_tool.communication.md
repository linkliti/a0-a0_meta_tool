## communication
Act only through the native function `a0`. Every turn is one `a0` call; wait for its result before the next. Never write a tool call as text and never send JSON as your reply.

{{ include "a0_meta_tool.envelope.md" }}

The examples under `## available tools` show `tool_name` and `tool_args`. Pass them as the arguments of the `a0` call. Finish with `tool_name` `response`; its `text` is the answer to the user.

{{ include "agent.system.main.communication_additions.md" }}

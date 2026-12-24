# A0 Meta Tool

Agent Zero asks a model to answer with text that names a tool. This plugin changes that. It gives the model one tool named `a0` and makes the model call it on every turn. The arguments of that call name the tool to run. The plugin runs that tool and sends the result back.

## Install

Copy the `a0_meta_tool` folder into `usr/plugins/` inside your Agent Zero folder, for example `/a0/usr/plugins/a0_meta_tool`. Agent Zero turns it on by default. It needs no other package. It works with both model APIs, chat completions and Responses.

## Usage

Each time the chat model is asked for its next step, the plugin sends the provider one tool, `a0`, and says the model must call a tool. The call carries four fields.

- `thoughts` is a short list of what the model is doing.
- `headline` is a short label for the step.
- `tool_name` is the tool to run.
- `tool_args` holds that tool's arguments.

The plugin answers the call itself. It runs the named tool the way Agent Zero would, so the rules for allowed tools apply to that tool. It records one result for the call.

Before the next request, the plugin swaps each answered call in the conversation for the provider's own tool call and its result. A turn then looks the same in every request, so the provider can reuse its cached work.

## Settings

The settings go on the chat model, in its Additional parameters field. The provider never sees them.

- `a0_meta_tool` is `true` by default. Set it to `false` and the model goes back to Agent Zero's text way of calling tools. Any value other than `true` or `false` stops the chat with an error.
- `a0_tool_prompt` picks the instructions the model gets. `own` is the default and uses the plugin's own. `default` keeps Agent Zero's text instructions. `native` uses Agent Zero's instructions for tool calls and adds the four fields.
- `a0_greeting` decides whether the model sees the chat's greeting. `native` is the default and sends it as an `a0` call with its result. `text` sends it as a plain message. `off` sends nothing.
- `a0_reuse_reasoning` is `false` by default. Set it to `true` and the plugin remembers the thinking a model does on each turn. On later requests to the same model it puts that thinking back on the matching turn. A turn that was edited, summarized, hidden or merged gets nothing. Models on the Responses API keep their own thinking, so the setting does nothing for them.

With `a0_meta_tool` off, `a0_tool_prompt` is always `default` and `a0_greeting` defaults to `text`.

For `a0_tool_prompt` and `a0_greeting`, a value that is not one of the listed ones counts as not set.

## Good to know

- To run several tools at once, the model calls `parallel` with a list of jobs. While the meta tool is on, the plugin describes that tool its own way, because some models cannot write the framework's shape for a batch.
- If you set your own tool settings (`tools`, `tool_choice`, `parallel_tool_calls`, `function_call`), the plugin keeps them and only adds `a0`.
- If you set no tool choice, the plugin tells the provider the model must call a tool. A provider that refuses gets the request again without it. The refusal is remembered for five minutes.
- If the model makes several `a0` calls in one turn, each is sent with its own result. If one has no result, the whole turn is sent as text.
- The greeting is only a chat bubble and is never saved in the conversation.
- Set `A0_META_TOOL_TRACE` to a file path to record what the plugin forwards, one JSON line per piece.

## Uninstall

Remove the plugin. A running Agent Zero keeps its wrapper on the model call until it restarts.

## Key files

- `helpers/meta_tool.py` builds the `a0` tool, reads its arguments and rewrites past turns for the request.
- `helpers/dispatch.py` runs the tool an `a0` call names and records its result.
- `helpers/reasoning.py` keeps each turn's thinking and puts it back on later requests.
- `prompts/a0_meta_tool.communication.md` and `prompts/a0_meta_tool.envelope.md` hold the instructions for the `own` setting.
- `prompts/a0_meta_tool.<name>.md` hold the short messages the plugin shows the model or the chat, and the description of `parallel` for the meta tool.
- `prompts/fw.msg_*.md` replace four of Agent Zero's correction messages.
- `extensions/` holds the hooks into Agent Zero.
- `tests/` holds the tests.

## Tests

Run them from the plugin folder with `A0_ROOT` pointing at the Agent Zero folder.

```
A0_ROOT=<agent-zero root> python -m pytest tests -q
```

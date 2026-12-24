# a0 wrapper helpers

- Answer the provider's a0 call as a wrapper, not as a framework tool, and keep each chat turn's reasoning for later requests.

## Purpose

The helpers build the one function tool the provider is offered, read its streamed arguments, project the history into the provider's own call and result, and run the tool an a0 call names. They also keep the reasoning a chat-completions response carried and put it back on the assistant messages of later requests to the same model.

## Ownership

This folder owns `helpers/meta_tool.py`, `helpers/dispatch.py` and `helpers/reasoning.py`. `extensions/python/agent_init/_20_a0_meta_tool.py` installs the dispatch. The framework owns tool discovery, the tool policy and history rendering, and this folder only reads them.

## Local Contracts

- a0 is a wrapper around the framework's tools. The plugin has no `tools/` directory and no `tool_access` hook.
- `Agent.get_tool(name="a0")` returns `tools.unknown.Unknown`, and the tool catalog has no a0 entry.
- Do not add a `get_tool` hook, a `Tool` subclass named a0, or any other route that makes a0 resolve as a tool.
- The tool policy applies only to the tool an a0 call names.
- One a0 call records one result, and that result carries `function_call_output` with the provider's call id.
- A result with no a0 call is left to the framework's own dispatch.
- A turn with several a0 calls is sent as one call and result per call. A turn with an unanswered call stays text.
- A tool that raises gets its failure recorded as the call's result, so the pair stays native. A user intervention is not a tool failure. The dispatch re-raises it, so the turn is skipped and nothing is recorded.
- A malformed a0 call answers the call with guidance to call a0 again, logs a warning, and adds that guidance to the history as a warning. The turn counts toward the consecutive unusable response limit through the framework's response recovery. `tests/test_meta_tool.py::test_malformed_envelope_warns_and_answers_the_call` and `test_two_malformed_envelopes_stop_the_loop_at_the_unusable_limit` pin it.
- A reload of the plugin replaces the stream tap left by the earlier load, so the next request still carries the `a0` tool. The framework purges `usr.plugins` modules when a file under a plugin's `extensions/` or `hooks.py` changes. `tests/test_meta_tool.py::test_a_reloaded_plugin_still_sends_the_a0_tool` pins it.
- A replayed a0 call carries no text. The framework's prompt-cache mark for a turn moves to the tool result that ends the turn, so a turn keeps one shape across requests and the provider's prefix cache survives. `tests/test_meta_tool.py::test_consecutive_requests_share_one_prefix` pins it.
- A provider may reuse one call id for every call (Aion sends `call_0`), so a result is matched to its call by its place in the history, never by id alone.
- `outputs_recorded` counts the results the history holds for a call id from a message index on. The dispatch compares the count before and after a tool runs to tell whether that tool recorded its result.
- A turn's answers are the rendered results of its calls in the order they were recorded. The scan stops at the next model turn, so a later turn's result with the same call id does not answer this turn's call.
- A history record is replayed as a native pair only when its rendered text still holds the a0 call the provider sent. A summarized or masked record no longer shows that call and is left as it is.
- The model kwargs `a0_meta_tool`, `a0_tool_prompt` and `a0_greeting` change what the request shows. They never reach the provider. `a0_meta_tool` is a boolean and defaults to `true`. Only `true` and `false` in any case, or a bool, are accepted, and any other value raises `ValueError`. It picks the defaults of the other two: `own` and `native` when on, `default` and `text` when off. A value that names no variant counts as unset. With `a0_meta_tool` off the communication section stays the framework's and a `native` greeting is sent as text.
- `prompts/fw.msg_reasoning_only.md`, `prompts/fw.msg_misformat.md`, `prompts/fw.msg_thoughts_fallback.md` and `prompts/fw.msg_output_limit.md` override the framework's prompts of the same name, so a corrective warning asks for an `a0` call in the history and in every request. The override applies whenever the plugin is enabled, also with `a0_meta_tool` off.
- The greeting is a UI bubble and never history. `extensions/python/agent_init/_10_initial_message.py` overrides the framework's extension by file name. `extensions/python/message_loop_prompts_after/_95_a0_meta_tool.py` adds the seed turn and the greeting to the prompt's history, as text or as an answered a0 call that the tap's replay makes native. An older chat that carries the exchange in its history is projected in place by the tap.
- The Context view shows the request the provider receives. `extensions/python/_functions/agent/Agent/read_prompt/end/_30_a0_meta_tool.py` swaps the communication section as the framework reads the main prompt.
- `prompt_replacements` returns the communication section as the prompt file holds it, code fences included. Each caller renders it: the tap through `project_system_prompt`, the prompt hook through the framework's own fence removal.
- The `a0` function schema carries no descriptions. `prompts/a0_meta_tool.envelope.md` states the envelope fields, and the `own` and `native` prompt variants both include it.
- While the meta tool is on, the description of `parallel` is `prompts/a0_meta_tool.parallel.md` instead of the framework's. It keeps every rule line of the framework's description and names the batch `jobs`, a list of `{tool, args}` objects, because a model that cannot write a `tool_calls` list inside the envelope does write `jobs`. `tests/test_meta_tool.py::test_the_parallel_description_keeps_the_framework_rules` pins it.
- The dispatch renames `jobs` to `tool_calls` before it runs `parallel` and leaves the recorded call as the model sent it. A call that already carries `tool_calls` is passed through. `tests/test_meta_tool.py::test_parallel_jobs_reach_the_parallel_tool_as_tool_calls` and `test_a_parallel_call_with_tool_calls_is_left_alone` pin it.
- Every sentence the dispatch or the greeting shows the model or the UI lives in `prompts/a0_meta_tool.<name>.md`. Each module reads its own files with `files.read_prompt_file` from the plugin's `prompts/` folder and fills `{{tool}}` and `{{detail}}` where a file uses them.
- In Responses mode the request keeps the framework's text communication section. `extensions/python/chat_model_call_before/_10_a0_meta_tool.py` empties `responses_prompt_replacements`, because the text prompt documents the tools an `a0` call names and the native section would leave the model without their arguments.
- A tool field the user set (`tools`, `tool_choice`, `parallel_tool_calls`, `function_call`) is never overwritten. When the user set no tool choice, a provider that rejects the forced one is retried without it, and the rejection is remembered per model in `helpers.cache`, which drops an entry that nothing read for five minutes.
- A model is keyed by `model`, `custom_llm_provider` and the API base (`api_base`, `base_url` or `api_base_url`), as the transport keys a request.
- The framework drops the user's tool fields when a request carries no tools, so the tap puts them back before it adds `a0`.
- The tap in `helpers/meta_tool.py` is the only wrapper on `litellm_transport.acompletion` and `aresponses`. It owns the a0 projection and the reasoning store, so their order is fixed.
- The framework renders the a0 call as text of its own. The stream sink would take that text for a finished tool request and end the chat stream, so a turn forwards text to the sink only until the a0 call starts.
- The reasoning store is off unless the request carries `a0_reuse_reasoning` set to true. The tap removes the flag from every chat-completions and Responses request, so no provider sees it.
- `acompletion` stores and replays. `aresponses` only removes the flag, because Responses models keep their reasoning natively.
- The store's owner is the active `MetaTurn`'s agent. Without an active turn nothing is stored or restored.
- Replay runs after the a0 projection. A turn is keyed by the text the framework replays for it: the provider's tool-call text when the turn has tool calls, otherwise its content. A turn is stored only when that text is not empty and the response carried at least one reasoning field.
- The stored `reasoning_content` is the provider's raw value, including any `__ENCRYPTED_REASONING__` payload the framework hides from the UI.
- Only assistant messages are rewritten. Every other message, including the rebuilt `[EXTRAS]` tail, is passed through as it is.
- A stored turn is restored only on an assistant message that repeats its text exactly, or as the same JSON, and only for the model that produced it. Compression replaces the oldest turns with summaries, so the messages that still repeat a stored turn are the newest ones. Messages are paired with turns from the end of the request backwards, so a turn that compression replaced can never claim a later message. A message that repeats nothing, such as a summary, a masked message or a merged one, gets no reasoning.
- The store keeps every turn for the life of the agent and never evicts. Dropping an old turn would change the request prefix and cost a prompt-cache rewrite.
- The store lives in the agent's data under `_a0_reuse_reasoning`, so it is in memory for the life of the agent and is never written to the chat file.
- A stream that fails stores nothing. A stream that ends, or that the framework stops early and closes, stores its turn once. The reasoning observer sits inside the a0 observer, so both see every chunk.

## Work Guidance

- `helpers/dispatch.py` replaces `agent.process_llm_result_tools` on each agent instance, because the framework offers no extension point between the model result and tool dispatch.
- Keep envelope validation in the dispatch. The provider sends `thoughts`, `headline`, `tool_name` and `tool_args`.

## Verification

- `A0_ROOT=<agent-zero root> python -m pytest tests -q`
- `tests/test_meta_tool.py::test_a0_is_not_a_framework_tool` pins the registration rule.
- `tests/test_meta_tool.py::test_direct_tool_call_is_left_to_the_framework` pins the delegation.
- `tests/test_meta_tool.py::test_context_window_shows_the_own_prompt_and_the_greeting_as_an_a0_call` pins the Context view.
- `tests/test_reasoning.py::test_a_native_a0_pair_gets_its_reasoning_back` pins the replay key.
- `tests/test_reasoning.py::test_the_flag_never_reaches_a_responses_request` pins that the flag stays out of every request.

## Child DOX Index

No child AGENTS.md files.

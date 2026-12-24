# a0_meta_tool tests

- Drive real agent turns against a fake provider, and keep the plugin's conventions true.

## Purpose

The tests run the plugin's helpers and extensions against the framework with a fake provider. They check what the provider, the history and the UI receive.

## Ownership

This folder owns `tests/test_meta_tool.py`, `tests/test_reasoning.py` and `tests/test_conventions.py`. The code under test belongs to `helpers/` and `extensions/`.

## Local Contracts

- `tests/test_meta_tool.py` and `tests/test_reasoning.py` need the framework root. Set `A0_ROOT`, or run from a tree that holds `agent.py`.
- The loop puts its protocol block ahead of the history as a user turn, so `turn` prepends the block to the records as a user record when a test passes one.
- A test reads a prompt text from `prompts/` with `prompt_text` and checks its key phrases. It never copies the sentence into the test.
- `tests/test_conventions.py` holds the comment, prompt text, boolean and license checks. Each failure names the file, the line and the fix.

## Work Guidance

- Keep the tests free of comments. A fact a test needs goes in this file.

## Verification

- `A0_ROOT=<agent-zero root> python -m pytest tests -q`
- `tests/test_conventions.py` needs no framework root and runs on its own.

## Child DOX Index

No child AGENTS.md files.

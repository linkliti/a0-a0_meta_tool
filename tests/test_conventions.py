from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PROMPT_TEXT = re.compile(r"[A-Za-z]+ [A-Za-z]+")
BOOLEAN_WORDS = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0"})
MIT_WORD = re.compile(r"\bMIT\b")
LICENSE_MENTION = re.compile(r"licen[cs]e", re.IGNORECASE)
COMMENT_FIX = "move the fact to the nearest AGENTS.md and delete the comment"
PROMPT_FIX = "move the sentence to prompts/a0_meta_tool.<name>.md and read it with files.read_prompt_file"
BOOLEAN_FIX = "call coerce_bool from helpers.tool instead"


def _python_files() -> list[Path]:
    return sorted(
        path
        for path in PLUGIN_ROOT.rglob("*.py")
        if not any(part.startswith(".") for part in path.relative_to(PLUGIN_ROOT).parts)
    )


def _label(path: Path, line: int) -> str:
    return f"{path.relative_to(PLUGIN_ROOT)}:{line}"


def _literals_in_raises(tree: ast.Module) -> set[int]:
    return {
        id(node)
        for statement in ast.walk(tree)
        if isinstance(statement, ast.Raise)
        for node in ast.walk(statement)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _is_word(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (str, int))
        and str(node.value).lower() in BOOLEAN_WORDS
    )


def _is_word_text(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.lower() in BOOLEAN_WORDS
    )


def _is_word_collection(node: ast.expr) -> bool:
    return (
        isinstance(node, (ast.Set, ast.Tuple))
        and bool(node.elts)
        and all(_is_word(element) for element in node.elts)
    )


def _bound_collections(tree: ast.Module) -> dict[str, ast.expr]:
    bound: dict[str, ast.expr] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            value, targets = statement.value, statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            value, targets = statement.value, [statement.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                bound[target.id] = value
    return bound


def test_no_comments_in_code() -> None:
    found = [
        f"{_label(path, token.start[0])}: {token.string} {COMMENT_FIX}"
        for path in _python_files()
        for token in tokenize.generate_tokens(
            io.StringIO(path.read_text(encoding="utf-8")).readline
        )
        if token.type == tokenize.COMMENT
    ]
    assert not found, "\n".join(found)


def test_no_prompt_text_in_code() -> None:
    found: list[str] = []
    for path in _python_files():
        if path.relative_to(PLUGIN_ROOT).parts[0] == "tests":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exempt = _literals_in_raises(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if id(node) in exempt or not PROMPT_TEXT.search(node.value):
                continue
            found.append(
                f"{_label(path, node.lineno)}: {node.value[:60]!r} {PROMPT_FIX}"
            )
    assert not found, "\n".join(found)


def test_booleans_use_coerce_bool() -> None:
    found: list[str] = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bound = _bound_collections(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            for index, operator in enumerate(node.ops):
                left, right = operands[index], operands[index + 1]
                target = bound.get(right.id) if isinstance(right, ast.Name) else right
                if (
                    isinstance(operator, (ast.In, ast.NotIn))
                    and target is not None
                    and _is_word_collection(target)
                ):
                    found.append(
                        f"{_label(path, node.lineno)}: {ast.unparse(node)} reads a boolean from a set of words, {BOOLEAN_FIX}"
                    )
                elif _is_word_text(left) or _is_word_text(right):
                    found.append(
                        f"{_label(path, node.lineno)}: {ast.unparse(node)} compares with a boolean word, {BOOLEAN_FIX}"
                    )
    assert not found, "\n".join(found)


def test_license_file() -> None:
    license_path = PLUGIN_ROOT / "LICENSE"
    assert license_path.is_file(), (
        "LICENSE:1: add the MIT license text at the plugin root"
    )
    assert MIT_WORD.search(license_path.read_text(encoding="utf-8")), (
        "LICENSE:1: write the word MIT in the license"
    )
    readme = (PLUGIN_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    mentions = [
        f"{_label(PLUGIN_ROOT / 'README.md', number)}: {line} delete the license mention from the README"
        for number, line in enumerate(readme, start=1)
        if LICENSE_MENTION.search(line)
    ]
    assert not mentions, "\n".join(mentions)

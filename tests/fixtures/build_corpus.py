"""
Build the golden corpus (plan step 0.5) from string literals in the legacy
``scripts/test_*.py`` files plus the UI example questions.

The output, ``tests/fixtures/corpus.json``, is committed and is itself part of
the golden inputs: treat it as frozen. The 45 ported scripts were deleted from
``scripts/`` after Phase 1, so running this builder today only sees
``scripts/legacy/`` and would produce a SMALLER corpus. To regenerate the
original, run it on a checkout from before that deletion (commit tagged in
docs/REFACTORING_TRACKER.md), and only in a change that is about the corpus.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("corpus.json")

UI_EXAMPLES = [
    "Show all active projects ordered by approved budget.",
    "Which materials were delivered late?",
    "Show activities that are behind schedule.",
    "Which project has spent the highest percentage of its approved budget?",
]

_SQL_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^(show|list|which|what|who|how|find|give|get|display|compare|are|is|"
    r"do|does|count|total|top|tell|provide|return|fetch|identify|all|i want|"
    r"can you|please|projects|vendors)\b",
    re.IGNORECASE,
)


def _looks_like_question(text: str) -> bool:
    text = text.strip()
    if len(text) < 12 or len(text) > 400 or "\n" in text:
        return False
    if _SQL_START.match(text) or "{" in text or text.startswith(("[", "-", "#")):
        return False
    if len(text.split()) < 3 or text.endswith(":") or "PASSED" in text:
        return False
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        return False
    return text.endswith("?") or bool(_QUESTION_START.match(text))


def _looks_like_sql(text: str) -> bool:
    return bool(_SQL_START.match(text)) and " from " in f" {text.lower()} "


def build() -> dict[str, list[str]]:
    questions: set[str] = set(UI_EXAMPLES)
    sql: set[str] = set()

    for path in sorted((REPO_ROOT / "scripts").glob("**/test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if _looks_like_sql(value):
                    sql.add(value.strip())
                elif _looks_like_question(value):
                    questions.add(value.strip())

    return {"questions": sorted(questions), "sql": sorted(sql)}


if __name__ == "__main__":
    corpus = build()
    OUTPUT.write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"{len(corpus['questions'])} questions, {len(corpus['sql'])} SQL strings -> {OUTPUT}"
    )

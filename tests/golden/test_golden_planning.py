"""
Golden snapshots for the deterministic query planner (plan step 0.5).

For every question in ``tests/fixtures/corpus.json`` this freezes:

* ``build_query_plan(question)``: the whole ``QueryPlan`` object and its
  ``to_prompt()`` text;
* ``build_query_plan_prompt`` and ``build_query_plan_hard_constraints_prompt``
  (prompt text copied into the LLM context);
* ``decompose_question`` and ``build_question_decomposition_prompt``.

``build_canonical_sql_candidates`` is deliberately NOT snapshotted: it is dead
code that moves to ``research/`` in the refactoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.alpha_sql.planning import decomposition
from app.alpha_sql.planning import planner
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"


def load_questions() -> list[str]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    return corpus["questions"]


def call_safely(function, *args):
    """Return the function result, or a description of the exception."""

    try:
        return function(*args)
    except Exception as error:  # noqa: BLE001 - we snapshot the failure itself
        return {"raised": f"{type(error).__name__}: {error}"}


def describe_plan(question: str):
    try:
        plan = planner.build_query_plan(question)
    except Exception as error:  # noqa: BLE001
        return {"raised": f"{type(error).__name__}: {error}"}

    return {
        "plan": plan,
        "to_prompt": call_safely(plan.to_prompt),
        "build_query_plan_prompt": call_safely(
            planner.build_query_plan_prompt, question
        ),
        "hard_constraints_prompt": call_safely(
            planner.build_query_plan_hard_constraints_prompt, question
        ),
    }


def describe_decomposition(question: str):
    clauses = call_safely(decomposition.decompose_question, question)
    if isinstance(clauses, list):
        clause_prompts = [clause.to_prompt() for clause in clauses]
    else:
        clause_prompts = None

    return {
        "clauses": clauses,
        "clause_prompts": clause_prompts,
        "decomposition_prompt": call_safely(
            decomposition.build_question_decomposition_prompt, question
        ),
    }


def test_build_query_plan():
    results = {question: describe_plan(question) for question in load_questions()}
    assert_golden("planning__query_plan", results)


def test_decompose_question():
    results = {
        question: describe_decomposition(question) for question in load_questions()
    }
    assert_golden("planning__decomposition", results)

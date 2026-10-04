"""
Golden snapshots for the question-intent contract (plan step 0.5).

``build_question_intent(question)`` turns a user question into a
``QuestionIntent``. Its ``to_prompt()`` text is sent to the LLM and its fields
drive the planner and the semantic validator, so both are frozen here for
every question in ``tests/fixtures/corpus.json``.

The public ``detect_*`` helpers of the module (which take only a question)
are snapshotted too.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.alpha_sql.intent.detectors import projection
from app.alpha_sql.intent.detectors import relational
from app.alpha_sql.intent import pipeline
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


def describe_intent(question: str):
    try:
        intent = pipeline.build_question_intent(question)
    except Exception as error:  # noqa: BLE001
        return {"raised": f"{type(error).__name__}: {error}"}

    return {
        "to_prompt": call_safely(intent.to_prompt),
        "fields": intent,
    }


def test_build_question_intent_prompt_and_fields():
    results = {question: describe_intent(question) for question in load_questions()}
    assert_golden("intent__build_question_intent", results)


def test_public_detectors():
    detectors = {
        "detect_negated_projection_columns": projection.detect_negated_projection_columns,
        "detect_filter_role_columns": projection.detect_filter_role_columns,
        "detect_direct_projection_columns": projection.detect_direct_projection_columns,
        "detect_relational_detail_outputs": relational.detect_relational_detail_outputs,
    }

    results = {}
    for question in load_questions():
        results[question] = {
            name: call_safely(detector, question)
            for name, detector in detectors.items()
        }

    assert_golden("intent__detectors", results)

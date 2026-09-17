from __future__ import annotations

print('[AlphaSQL patch] query-complexity-bugfix-v1 loaded')

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.llm.client import generate_chat_completion


DEFAULT_SIMPLE_ROLLOUTS = 6
DEFAULT_COMPLEX_ROLLOUTS = 12
DEFAULT_SIMPLE_CONFIDENCE_THRESHOLD = 0.80


class QueryComplexity(str, Enum):
    """Supported rollout-budget classes."""

    SIMPLE = "simple"
    COMPLEX = "complex"


@dataclass(frozen=True)
class QueryComplexityResult:
    """Result returned by the Qwen complexity classifier."""

    complexity: QueryComplexity
    confidence: float
    reason: str
    raw_response: str = ""


COMPLEXITY_SYSTEM_PROMPT = """
You are a query-complexity classifier for an EPC Text-to-SQL system.

Your ONLY job is to choose the MCTS rollout budget for the user's database
question. Do NOT generate SQL and do NOT answer the database question.

Classify the question as SIMPLE or COMPLEX by judging REASONING DIFFICULTY,
not by looking for SQL keywords and not by counting all tables in the database.
Ignore schema tables that are unrelated to the question.

A query may still be SIMPLE even when its correct SQL needs one or more of:
- JOIN
- GROUP BY
- SUM, COUNT, AVG, MIN or MAX
- ORDER BY
- a straightforward derived value

Choose SIMPLE when there is one clear reasoning objective that can be solved in
a direct and stable way. Direct retrieval, one status/date/value filter, one
straightforward aggregation, one ranking objective, or one clear relationship
can still be SIMPLE.

Choose COMPLEX when the question requires multiple dependent reasoning stages,
several separate output requirements, multiple independently aggregated data
sets, multi-hop relationships whose aggregation must be handled carefully,
multiple derived metrics, derived metrics combined with ranking/filtering,
nested/staged reasoning, or meaningful ambiguity.

Examples:
- "Which projects are active?" -> SIMPLE, high confidence
- "Which activities are delayed?" -> SIMPLE, high confidence
- "What are the names of all vendors?" -> SIMPLE, high confidence
- "Which vendor has the most purchase orders?" -> SIMPLE
- "Which material had the highest total ordered quantity?" -> SIMPLE
- "Which materials have not been fully delivered? Show project, PO, vendor,
  ordered quantity, delivered quantity and remaining quantity." -> COMPLEX
- "For each project compare total PO amount with total expenses, calculate the
  difference, and identify the largest difference." -> COMPLEX

IMPORTANT:
- Do not choose COMPLEX merely because the full EPC schema has many tables.
- Do not choose COMPLEX merely because JOIN, GROUP BY or an aggregate may be
  required.
- When genuinely uncertain about the reasoning difficulty, choose COMPLEX.

Return exactly these three lines and nothing else:
COMPLEXITY: SIMPLE or COMPLEX
CONFIDENCE: decimal number from 0.00 to 1.00
REASON: one short sentence
"""


def _clamp_confidence(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


def _normalize_complexity(value: str | None) -> QueryComplexity | None:
    if not value:
        return None

    normalized = value.strip().lower()

    if normalized == QueryComplexity.SIMPLE.value:
        return QueryComplexity.SIMPLE

    if normalized == QueryComplexity.COMPLEX.value:
        return QueryComplexity.COMPLEX

    return None


def _parse_confidence_value(value: Any) -> float | None:
    """
    Parse confidence values emitted by small local models.

    Accepted examples:
    - 0.95
    - "0.95"
    - 95
    - "95"
    - "95%"

    Values above 1 and up to 100 are treated as percentages.
    """

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        numeric = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None

        percent = text.endswith("%")
        if percent:
            text = text[:-1].strip()

        try:
            numeric = float(text)
        except ValueError:
            return None

        if percent:
            numeric /= 100.0

    if numeric > 1.0 and numeric <= 100.0:
        numeric /= 100.0

    if numeric < 0.0 or numeric > 1.0:
        return None

    return _clamp_confidence(numeric)


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json|text)?\s*|\s*```$",
            "",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()

    return cleaned


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Tolerate a JSON object even when Qwen adds a short prefix/suffix."""

    cleaned = text.strip()

    if not cleaned:
        return None

    candidates = [cleaned]

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")

    if (
        first_brace >= 0
        and last_brace > first_brace
    ):
        candidates.append(
            cleaned[first_brace:last_brace + 1]
        )

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(payload, dict):
            return payload

    return None


def _fallback_complexity_match(cleaned: str) -> QueryComplexity | None:
    """
    Recover SIMPLE/COMPLEX when the model ignores the requested label format.

    We intentionally require an unambiguous class token. If both words appear
    outside of the rubric labels, the safe result is None -> COMPLEX fallback.
    """

    tokens = re.findall(
        r"\b(SIMPLE|COMPLEX)\b",
        cleaned,
        flags=re.IGNORECASE,
    )

    normalized_tokens = {
        token.lower()
        for token in tokens
    }

    if normalized_tokens == {"simple"}:
        return QueryComplexity.SIMPLE

    if normalized_tokens == {"complex"}:
        return QueryComplexity.COMPLEX

    return None


def parse_complexity_response(
    response: str,
) -> QueryComplexityResult:
    """
    Parse Qwen's short classifier response.

    The preferred format is the requested three-line response, but small local
    models sometimes emit confidence as 95 or 95% instead of 0.95, wrap the
    result in JSON, add bullets, or return the class in a compact form. Those
    harmless formatting differences must not accidentally force a 12-rollout
    fallback for an otherwise high-confidence SIMPLE classification.

    Truly malformed or ambiguous responses still fall back to COMPLEX so the
    full 12-rollout budget remains the safe default.
    """

    cleaned = _strip_code_fence(response)

    payload = _extract_json_object(cleaned)
    if payload is not None:
        lower_payload = {
            str(key).strip().lower(): value
            for key, value in payload.items()
        }

        complexity = _normalize_complexity(
            str(lower_payload.get("complexity", ""))
        )
        confidence = _parse_confidence_value(
            lower_payload.get("confidence")
        )
        reason = str(
            lower_payload.get("reason", "")
        ).strip()

        if complexity is not None:
            return QueryComplexityResult(
                complexity=complexity,
                confidence=(
                    confidence
                    if confidence is not None
                    else 0.0
                ),
                reason=(
                    reason
                    or "Classifier returned no reason."
                ),
                raw_response=response,
            )

    complexity_match = re.search(
        r"\bCOMPLEXITY\s*[:=\-]\s*(SIMPLE|COMPLEX)\b",
        cleaned,
        flags=re.IGNORECASE,
    )

    if complexity_match:
        complexity = _normalize_complexity(
            complexity_match.group(1)
        )
    else:
        complexity = _fallback_complexity_match(
            cleaned
        )

    confidence_match = re.search(
        (
            r"\bCONFIDENCE\s*[:=\-]\s*"
            r"([0-9]+(?:\.[0-9]+)?\s*%?)"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )

    confidence = (
        _parse_confidence_value(
            confidence_match.group(1)
        )
        if confidence_match
        else None
    )

    reason_match = re.search(
        r"\bREASON\s*[:=\-]\s*(.+)$",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE,
    )

    reason = (
        reason_match.group(1).strip()
        if reason_match
        else ""
    )

    if complexity is None:
        return QueryComplexityResult(
            complexity=QueryComplexity.COMPLEX,
            confidence=0.0,
            reason=(
                "Classifier response could not be parsed; "
                "using the full MCTS budget."
            ),
            raw_response=response,
        )

    if confidence is None:
        return QueryComplexityResult(
            complexity=complexity,
            confidence=0.0,
            reason=(
                reason
                or (
                    "Classifier confidence could not be parsed; "
                    "using the full MCTS budget unless the configured "
                    "threshold permits it."
                )
            ),
            raw_response=response,
        )

    return QueryComplexityResult(
        complexity=complexity,
        confidence=confidence,
        reason=(
            reason
            or "Classifier returned no reason."
        ),
        raw_response=response,
    )



def _question_has_known_complex_reasoning_shape(
    question: str,
) -> str | None:
    """
    Conservatively identify a few EPC question shapes that require the full
    search budget even if the small classifier emits a contradictory SIMPLE
    label.

    These guards are intentionally narrow. A false positive only costs extra
    rollouts; it does not bypass SQL validation or change the generated answer.
    """

    q = " ".join(question.lower().split())

    rank_words = (
        r"\b(highest|lowest|largest|smallest|most|least|"
        r"top|bottom)\b"
    )

    # Derived ratio/percentage + ranking requires aggregation, arithmetic and
    # ranking as dependent stages.  Do NOT treat a stored percentage column
    # such as construction_activities.completion_percentage as a derived ratio.
    # "least-completed activity" is just ORDER BY completion_percentage ASC.
    q_for_derived_percentage = re.sub(
        r"\bcompletion\s+percent(?:age)?\b",
        " ",
        q,
    )
    if (
        re.search(
            r"\b(percent(?:age)?|ratio|utili[sz]ation)\b",
            q_for_derived_percentage,
        )
        and re.search(rank_words, q_for_derived_percentage)
    ):
        return "derived percentage/ratio combined with ranking"

    # Compare two independently aggregated totals and derive a difference.
    if (
        "compare" in q
        and "total" in q
        and re.search(r"\bdifference\b", q)
    ):
        return "comparison of independently aggregated totals plus a difference"

    # Ordered-vs-delivered balance requires relationship joins plus a derived
    # remaining quantity and several requested output dimensions.
    if (
        "ordered quantity" in q
        and "delivered quantity" in q
        and re.search(r"\bremaining quantity\b", q)
    ):
        return "ordered-versus-delivered balance with derived remaining quantity"

    return None


def _reason_explicitly_describes_complexity(
    reason: str,
) -> bool:
    """
    Detect a contradictory classifier response such as:

        COMPLEXITY: SIMPLE
        REASON: ...making it a complex reasoning task.

    Only strong positive complexity phrases are considered. Negated phrases
    such as "no complex reasoning is needed" do not trigger this guard.
    """

    r = " ".join(reason.lower().split())

    strong_patterns = (
        r"\bmaking (?:it|this) (?:a )?complex\b",
        r"\bcomplex reasoning task\b",
        r"\bcomplex query\b",
        r"\brequires multiple independently aggregated\b",
        r"\binvolves multiple independently aggregated\b",
        r"\brequires multiple (?:dependent )?reasoning stages\b",
        r"\binvolves multiple (?:dependent )?reasoning stages\b",
        r"\brequires multiple stages of reasoning\b",
        r"\binvolves multiple stages of reasoning\b",
        r"\bmulti-hop reasoning\b",
        r"\bmultiple derived metrics\b",
    )

    return any(
        re.search(pattern, r) is not None
        for pattern in strong_patterns
    )


def _apply_complexity_safety_guard(
    question: str,
    classification: QueryComplexityResult,
) -> QueryComplexityResult:
    """
    Upgrade only unsafe/contradictory SIMPLE classifications to COMPLEX.

    COMPLEX classifications are never downgraded.
    """

    if classification.complexity != QueryComplexity.SIMPLE:
        return classification

    question_guard = _question_has_known_complex_reasoning_shape(
        question
    )

    reason_guard = _reason_explicitly_describes_complexity(
        classification.reason
    )

    if question_guard is None and not reason_guard:
        return classification

    if question_guard is not None:
        guard_reason = (
            "Complexity safety guard selected the full MCTS budget: "
            + question_guard
            + "."
        )
    else:
        guard_reason = (
            "Complexity safety guard selected the full MCTS budget because "
            "the classifier's SIMPLE label contradicted its own complex "
            "reasoning explanation."
        )

    return QueryComplexityResult(
        complexity=QueryComplexity.COMPLEX,
        confidence=classification.confidence,
        reason=guard_reason,
        raw_response=classification.raw_response,
    )


def classify_query_complexity(
    question: str,
    database_schema: str,
) -> QueryComplexityResult:
    """
    Ask the same local Qwen model for a tiny SIMPLE/COMPLEX decision.

    This is NOT an MCTS action and has no separate reward system. It runs once
    before MCTS and only selects the rollout budget. If classification fails,
    the safe fallback is COMPLEX so the normal 12-rollout search is preserved.
    """

    cleaned_question = question.strip()
    cleaned_schema = database_schema.strip()

    if not cleaned_question:
        raise ValueError("question cannot be empty.")

    if not cleaned_schema:
        raise ValueError("database_schema cannot be empty.")

    user_prompt = f"""
ORIGINAL USER DATABASE QUESTION:
{cleaned_question}

DATABASE SCHEMA:
{cleaned_schema}

Classify only the reasoning difficulty for rollout-budget selection.
Ignore unrelated schema tables.
Do not generate SQL and do not answer the database question.
"""

    try:
        response = generate_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": COMPLEXITY_SYSTEM_PROMPT.strip(),
                },
                {
                    "role": "user",
                    "content": user_prompt.strip(),
                },
            ],
            temperature=0.0,
            max_tokens=80,
        )
    except Exception as error:
        return QueryComplexityResult(
            complexity=QueryComplexity.COMPLEX,
            confidence=0.0,
            reason=(
                "Complexity classification failed; using the full "
                f"MCTS budget. Error: {error}"
            ),
            raw_response="",
        )

    parsed = parse_complexity_response(response)

    return _apply_complexity_safety_guard(
        cleaned_question,
        parsed,
    )


def choose_rollout_count(
    classification: QueryComplexityResult,
    *,
    simple_rollouts: int = DEFAULT_SIMPLE_ROLLOUTS,
    complex_rollouts: int = DEFAULT_COMPLEX_ROLLOUTS,
    simple_confidence_threshold: float = (
        DEFAULT_SIMPLE_CONFIDENCE_THRESHOLD
    ),
) -> int:
    """Convert the Qwen classification into either 6 or 12 rollouts."""

    if simple_rollouts <= 0:
        raise ValueError(
            "simple_rollouts must be greater than zero."
        )

    if complex_rollouts <= 0:
        raise ValueError(
            "complex_rollouts must be greater than zero."
        )

    if complex_rollouts < simple_rollouts:
        raise ValueError(
            "complex_rollouts must be greater than or equal to "
            "simple_rollouts."
        )

    if not 0.0 <= simple_confidence_threshold <= 1.0:
        raise ValueError(
            "simple_confidence_threshold must be between 0 and 1."
        )

    if (
        classification.complexity == QueryComplexity.SIMPLE
        and classification.confidence >= simple_confidence_threshold
    ):
        return simple_rollouts

    return complex_rollouts

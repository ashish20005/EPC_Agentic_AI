"""
Golden snapshots for the small deterministic services (plan step 0.5).

Recorded here:

* ``app/llm/response_parser.py``: SQL extraction from raw LLM replies;
* ``app/services/intent_router.py``: chat-vs-database-vs-classification routing;
* ``app/services/general_chat.py``: instant replies, reply cleaning, the
  corruption filter, and ``generate_general_reply`` with a fake LLM;
* ``app/api/chat.py``: the ``looks_like_epc_database_query`` routing guard;
* ``app/database/sql_validator.py``: the read-only SQL safety check;
* ``app/alpha_sql/query_complexity.py``: reply parsing and the classifier
  (unreachable LLM and scripted replies; the exact prompts are captured from
  ``fake_llm.calls``);
* ``app/llm/client.py``: ``extract_response_content`` for each JSON shape.

Inputs come from ``tests/fixtures/corpus.json`` plus hand-written edge cases
(several mined from ``scripts/test_response_parser.py``,
``scripts/test_intent_router.py`` and ``scripts/test_general_chat.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.alpha_sql import query_complexity
from app.services import chat_service as chat_api
from app.database import sql_validator
from app.adapters.llm import response_shapes
from app.llm import response_parser
from app.services import general_chat, intent_router
from research import rollout_budget
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"


def load_corpus() -> dict[str, list[str]]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def run(function, *args, **kwargs) -> Any:
    """Call ``function``; return its result, or a description of the error."""

    try:
        return function(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 - we snapshot the failure
        return {"raised": f"{type(error).__name__}: {error}"}


# ----------------------------------------------------------------------
# Response parser
# ----------------------------------------------------------------------

LLM_REPLIES = [
    "SELECT * FROM projects;",
    "\n    ```sql\n    SELECT project_name\n    FROM projects;\n    ```\n    ",
    "\n    Here is the query:\n\n    SELECT vendor_name\n    FROM vendors\n"
    "    ORDER BY performance_rating DESC;\n    ",
    "```\nSELECT 1\n```",
    "```sqlite\nselect a from t\n```",
    "```SQL SELECT a FROM t```",
    "Sure! The query with a join is below.\n```sql\nSELECT p.project_name FROM projects p "
    "JOIN vendors v ON v.id = p.id;\n```\nThis query lists projects.",
    "```text\nnot sql here\n```\nSELECT a FROM fallback;",
    "WITH totals AS (SELECT project_id, SUM(amount) AS s FROM project_expenses GROUP BY 1)\n"
    "SELECT * FROM totals;",
    "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 3) "
    "SELECT x FROM cnt",
    "Here is the query with the answer: SELECT a FROM t",
    "SELECT a FROM t; SELECT b FROM u;",
    "SELECT a FROM t WHERE name = 'x;y'; DROP TABLE t;",
    "SELECT a FROM t WHERE name = 'it''s;fine' AND b = \"q\"\"x;\" ;",
    "SELECT a\nFROM t\nThis query returns a.",
    "SELECT a\nFROM t\nNote: uses t.\nmore",
    "SELECT a\nFROM t\nhere is why",
    "SELECT a\nFROM t\n```\ntrailing",
    "DELETE FROM projects;",
    "UPDATE projects SET a = 1 WHERE b IN (SELECT b FROM c)",
    "I cannot answer that.",
    "",
    "   \n  ",
    "<think>reasoning</think>\nSELECT a FROM t;",
    "select count(*) from vendors",
    "Explanation: none\nWITH x AS (SELECT 1) SELECT * FROM x",
]


def test_response_parser():
    snapshot = {}
    for reply in LLM_REPLIES:
        snapshot[reply] = {
            "extract_sql_from_response": run(
                response_parser.extract_sql_from_response, reply
            ),
            "extract_fenced_sql_block": run(
                response_parser.extract_fenced_sql_block, reply
            ),
            "remove_markdown_code_fences": run(
                response_parser.remove_markdown_code_fences, reply
            ),
            "strip_leading_explanation": run(
                response_parser.strip_leading_explanation, reply
            ),
            "truncate_after_first_statement": run(
                response_parser.truncate_after_first_statement, reply
            ),
            "remove_trailing_explanation": run(
                response_parser.remove_trailing_explanation, reply
            ),
            "is_read_only_sql": run(response_parser.is_read_only_sql, reply),
        }
    snapshot["<non-string: None>"] = run(
        response_parser.extract_sql_from_response, None
    )
    snapshot["<non-string: 42>"] = run(response_parser.extract_sql_from_response, 42)
    assert_golden("services__response_parser", snapshot)


def test_response_parser_over_corpus_sql():
    """Corpus SQL handed back as a bare reply and as a fenced reply."""

    snapshot = {}
    for sql in load_corpus()["sql"]:
        snapshot[sql] = {
            "bare": run(response_parser.extract_sql_from_response, sql),
            "fenced_with_prose": run(
                response_parser.extract_sql_from_response,
                f"Here you go:\n```sql\n{sql}\n```\nThis query answers the question.",
            ),
        }
    assert_golden("services__response_parser_corpus_sql", snapshot)


# ----------------------------------------------------------------------
# Intent routing and general chat
# ----------------------------------------------------------------------

CHAT_MESSAGES = [
    "Hi",
    "hi",
    "Hello!",
    "hey",
    "heyy",
    "hii",
    "Good morning",
    "good evening.",
    "How's your day going?",
    "How are you?",
    "how are you doing",
    "hows your day",
    "Are you a chatbot?",
    "What can you do?",
    "what can you do",
    "How can you help me?",
    "What do you do",
    "Thanks",
    "Thank you!",
    "Bye",
    "Who are you?",
    "What's your name?",
    "what is your name",
    "Tell me your name",
    "How old are you?",
    "What is your age",
    "Who created you?",
    "who made you",
    "Who developed you?",
    "Tell me about it",
    "Show all active projects",
    "Which vendors missed delivery dates?",
    "Calculate the total project expenses",
    "Classify these projects by risk level",
    "categorise the incidents",
    "What is in the database?",
    "list the tables",
    "how many projects are there",
    "what materials do we have",
    "which project is late",
    "Show me the stored records",
    "Give me all vendors",
    "",
    "   ",
    "!!!",
    "SELECT * FROM projects",
]


def all_messages() -> list[str]:
    seen: list[str] = []
    for message in CHAT_MESSAGES + load_corpus()["questions"]:
        if message not in seen:
            seen.append(message)
    return seen


def test_intent_router():
    snapshot = {}
    for message in all_messages():
        snapshot[message] = {
            "classify_message": run(intent_router.classify_message, message),
            "is_database_query": run(intent_router.is_database_query, message),
            "is_classification_request": run(
                intent_router.is_classification_request, message
            ),
            "normalize_message": run(intent_router.normalize_routing_message, message),
            "chat.looks_like_epc_database_query": run(
                chat_api.looks_like_epc_database_query, message
            ),
        }
    assert_golden("services__intent_router", snapshot)


def test_general_chat_instant_replies():
    snapshot = {}
    for message in all_messages():
        snapshot[message] = {
            "normalize_message": run(general_chat.normalize_chat_message, message),
            "get_instant_application_reply": run(
                general_chat.get_instant_application_reply, message
            ),
        }
    assert_golden("services__general_chat_instant_replies", snapshot)


MODEL_REPLIES = [
    "Hello! How can I help you today?",
    "  Sure.\n\n  I can   help.\t ",
    "<think>secret reasoning</think>The answer is 42.",
    "<THINK>\nmulti\nline\n</THINK> Hi there",
    "Here is code: ```python\nprint('x')\n``` done.",
    "Zero​width\u0000control\u0007chars",
    "",
    "     ",
    "a" * 701,
    "a" * 700,
    "Please call handleRequest now",
    "host:: something",
    "path \\api here",
    "日本語のテキストです",
    "Mixed ascii and 日本語",
    "Wow!!! ### $$$ @@@ ~~~",
    "Rate is 5% (approx), ok: yes; no - maybe / fine?",
    "It costs $5 and #1 item",
    "émigré café naïve",
]


def test_general_chat_reply_cleaning():
    snapshot = {}
    for reply in MODEL_REPLIES:
        cleaned = general_chat.clean_model_reply(reply)
        snapshot[reply] = {
            "remove_control_characters": general_chat.remove_control_characters(reply),
            "clean_model_reply": cleaned,
            "is_corrupted_reply(raw)": general_chat.is_corrupted_reply(reply),
            "is_corrupted_reply(cleaned)": general_chat.is_corrupted_reply(cleaned),
        }
    assert_golden("services__general_chat_reply_cleaning", snapshot)


def test_generate_general_reply_with_fake_llm(fake_llm):
    snapshot: dict[str, Any] = {}
    messages = ["Hi", "Tell me a joke", "   ", "What can you do?"]

    snapshot["llm_unreachable"] = {
        message: run(general_chat.generate_general_reply, message)
        for message in messages
    }

    replies = {
        "Tell me a joke": "  <think>hmm</think> Why did the pipe leak? It was under pressure. ",
        "Explain EPC": "handlerequest corrupted output",
        "Long": "word " * 200,
    }
    fake_llm.script = lambda label, msgs: replies.get(msgs[-1]["content"], "OK.")
    snapshot["llm_scripted"] = {
        message: run(general_chat.generate_general_reply, message)
        for message in ["Tell me a joke", "Explain EPC", "Long", "Anything else"]
    }
    snapshot["prompts"] = [
        {"label": label, "messages": msgs} for label, msgs in fake_llm.calls
    ]
    assert_golden("services__generate_general_reply", snapshot)


# ----------------------------------------------------------------------
# SQL safety validator
# ----------------------------------------------------------------------

UNSAFE_SQL = [
    "",
    "   ",
    "-- only a comment",
    "/* block */",
    "SELECT 1; SELECT 2",
    "SELECT 1;",
    "SELECT 1;;",
    "DROP TABLE projects",
    "delete from projects",
    "INSERT INTO projects VALUES (1)",
    "UPDATE projects SET a = 1",
    "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
    "SELECT * FROM projects WHERE note = 'please delete me'",
    "SELECT created_at FROM projects",
    "SELECT * FROM projects -- DROP TABLE projects",
    "SELECT * FROM projects /* ; DROP TABLE x */",
    "SELECT 'a;b' FROM t",
    "PRAGMA table_info(projects)",
    "ATTACH DATABASE 'x.db' AS x",
    "SELECT replace(name, 'a', 'b') FROM t",
    "  with t as (select 1) select * from t",
    "EXPLAIN SELECT 1",
    "SELECT * FROM t WHERE a = 'x' -- trailing\n;",
]


def test_sql_validator():
    snapshot = {}
    for sql in load_corpus()["sql"] + UNSAFE_SQL:
        snapshot[sql] = {
            "validate_sql": run(sql_validator.validate_sql, sql),
            "contains_multiple_statements": run(
                sql_validator.contains_multiple_statements, sql
            ),
            "remove_sql_comments": run(sql_validator.remove_sql_comments, sql),
        }
    assert_golden("services__sql_validator", snapshot)


# ----------------------------------------------------------------------
# Query complexity
# ----------------------------------------------------------------------

COMPLEXITY_REPLIES = [
    "COMPLEXITY: SIMPLE\nCONFIDENCE: 0.95\nREASON: One clear objective.",
    "COMPLEXITY: COMPLEX\nCONFIDENCE: 0.70\nREASON: Several stages.",
    "complexity = simple\nconfidence - 95%\nreason: lower-case labels",
    "COMPLEXITY: SIMPLE\nCONFIDENCE: 95\nREASON: percent without sign",
    "COMPLEXITY: SIMPLE\nCONFIDENCE: 150\nREASON: out of range",
    "COMPLEXITY: SIMPLE\nCONFIDENCE: high\nREASON: no number",
    "COMPLEXITY: SIMPLE\nREASON: no confidence line",
    "COMPLEXITY: SIMPLE\nCONFIDENCE: 0.9",
    '{"complexity": "simple", "confidence": 0.91, "reason": "json form"}',
    '{"Complexity": "COMPLEX", "Confidence": "85%"}',
    'Answer: {"complexity": "simple", "confidence": true, "reason": "bool confidence"} thanks',
    '{"complexity": "medium", "confidence": 0.5}',
    '```json\n{"complexity": "complex", "confidence": 0.6, "reason": "fenced"}\n```',
    "```\nCOMPLEXITY: SIMPLE\nCONFIDENCE: 0.88\nREASON: fenced text\n```",
    "This is a SIMPLE question.",
    "This is a COMPLEX question.",
    "It is either SIMPLE or COMPLEX.",
    "- COMPLEXITY: SIMPLE\n- CONFIDENCE: 0.99\n- REASON: bullets",
    "",
    "nonsense",
    "[1, 2, 3]",
]


def test_parse_complexity_response():
    snapshot = {
        reply: run(query_complexity.parse_complexity_response, reply)
        for reply in COMPLEXITY_REPLIES
    }
    assert_golden("services__parse_complexity_response", snapshot)


SHORT_SCHEMA = (
    "projects(project_id, project_name, approved_budget, project_status)\n"
    "vendors(vendor_id, vendor_name, performance_rating)"
)


def classify_all(questions: list[str]) -> dict[str, Any]:
    results = {}
    for question in questions:
        result = run(query_complexity.classify_query_complexity, question, SHORT_SCHEMA)
        rollouts = (
            rollout_budget.choose_rollout_count(result)
            if isinstance(result, query_complexity.QueryComplexityResult)
            else None
        )
        results[question] = {"result": result, "choose_rollout_count": rollouts}
    return results


def user_prompts_by_question(
    calls: list[tuple[str, list[dict[str, str]]]],
) -> dict[str, Any]:
    """Map each classifier call to (label, user prompt); system prompt is stored once."""

    prompts = {}
    for label, messages in calls:
        user_prompt = messages[-1]["content"]
        prompts[user_prompt] = {"label": label, "roles": [m["role"] for m in messages]}
    return prompts


def test_classify_query_complexity(fake_llm):
    questions = load_corpus()["questions"] + [
        "Which project has the highest percentage of budget spent?",
        "Compare total PO amount with total expenses and show the difference.",
        "Show ordered quantity, delivered quantity and remaining quantity for each material.",
        "Which activity has the lowest completion percentage?",
        "   ",
    ]
    snapshot: dict[str, Any] = {}

    # 1. Default fake: the LLM is unreachable, so every call falls back.
    snapshot["llm_unreachable"] = classify_all(questions)

    # 2. A confident SIMPLE reply: exercises the question-shape safety guard.
    fake_llm.script = lambda label, messages: (
        "COMPLEXITY: SIMPLE\nCONFIDENCE: 0.95\nREASON: One clear objective."
    )
    snapshot["scripted_simple"] = classify_all(questions)

    # 3. A SIMPLE label that contradicts its own reason.
    fake_llm.script = lambda label, messages: (
        "COMPLEXITY: SIMPLE\nCONFIDENCE: 0.9\nREASON: This is a complex reasoning task."
    )
    snapshot["scripted_contradictory"] = classify_all(questions[:5])

    snapshot["empty_schema"] = run(
        query_complexity.classify_query_complexity, "Q?", "  "
    )

    snapshot["system_prompts"] = sorted(
        {messages[0]["content"] for _, messages in fake_llm.calls}
    )
    snapshot["user_prompts"] = user_prompts_by_question(fake_llm.calls)
    snapshot["call_count"] = len(fake_llm.calls)
    assert_golden("services__classify_query_complexity", snapshot)


def test_choose_rollout_count():
    result = query_complexity.QueryComplexityResult
    simple = query_complexity.QueryComplexity.SIMPLE
    complex_ = query_complexity.QueryComplexity.COMPLEX
    cases = {
        "simple_0.95": result(simple, 0.95, "r"),
        "simple_0.80": result(simple, 0.80, "r"),
        "simple_0.79": result(simple, 0.79, "r"),
        "complex_1.0": result(complex_, 1.0, "r"),
    }
    snapshot = {
        name: rollout_budget.choose_rollout_count(value)
        for name, value in cases.items()
    }
    snapshot["custom_budget"] = rollout_budget.choose_rollout_count(
        cases["simple_0.79"],
        simple_rollouts=2,
        complex_rollouts=4,
        simple_confidence_threshold=0.5,
    )
    snapshot["bad_simple"] = run(
        rollout_budget.choose_rollout_count, cases["simple_0.95"], simple_rollouts=0
    )
    snapshot["bad_complex"] = run(
        rollout_budget.choose_rollout_count, cases["simple_0.95"], complex_rollouts=0
    )
    snapshot["complex_less_than_simple"] = run(
        rollout_budget.choose_rollout_count,
        cases["simple_0.95"],
        simple_rollouts=8,
        complex_rollouts=4,
    )
    snapshot["bad_threshold"] = run(
        rollout_budget.choose_rollout_count,
        cases["simple_0.95"],
        simple_confidence_threshold=1.5,
    )
    assert_golden("services__choose_rollout_count", snapshot)


# ----------------------------------------------------------------------
# LLM client response shapes
# ----------------------------------------------------------------------

RESPONSE_SHAPES: dict[str, Any] = {
    "plain_string": "  SELECT 1  ",
    "empty_string": "   ",
    "openai_chat": {"choices": [{"message": {"role": "assistant", "content": " hi "}}]},
    "openai_chat_empty_content_then_text": {
        "choices": [{"message": {"content": ""}, "text": "from text"}]
    },
    "openai_completion_text": {"choices": [{"text": "completion text"}]},
    "openai_empty_choices_then_content": {
        "choices": [],
        "content": "top-level content",
    },
    "openai_choice_not_dict": {"choices": ["raw"], "reply": "reply field"},
    "message_object": {"message": {"content": "message content"}},
    "message_string": {"message": "a plain message string"},
    "content": {"content": "content field"},
    "response": {"response": "response field"},
    "reply": {"reply": "reply field"},
    "text": {"text": "text field"},
    "answer": {"answer": "answer field"},
    "key_priority": {"text": "text wins?", "content": "content wins?"},
    "content_not_string": {"content": 5, "response": "fallback response"},
    "nested_data_content": {"data": {"content": "nested content"}},
    "nested_data_answer": {"data": {"answer": "nested answer"}},
    "nested_data_message": {"data": {"message": {"content": "nested message"}}},
    "nested_data_too_deep": {"data": {"data": {"content": "too deep"}}},
    "empty_dict": {},
    "list": [{"content": "x"}],
    "none": None,
    "number": 3.14,
}


def test_extract_response_content():
    snapshot = {
        name: run(response_shapes.extract_response_content, shape)
        for name, shape in RESPONSE_SHAPES.items()
    }
    assert_golden("services__extract_response_content", snapshot)

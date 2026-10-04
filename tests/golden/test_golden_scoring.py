"""
Golden snapshots for candidate scoring (plan step 0.5).

What is recorded here (frozen contract: "reward and ranking"):

* SQL text helpers used for fingerprints and duplicate grouping
  (``reward.normalize_sql_text``, ``controller.normalize_sql`` and friends)
  over every SQL string in the corpus;
* question detectors used by the reward (order sensitivity, grouped/ranked
  totals, numeric comparison) over every corpus question;
* execution-result fingerprints for many result shapes;
* terminal / provisional rewards, ranking and early-stop decisions for small
  synthetic MCTS node sets (taken from the legacy ``scripts/test_*`` files);
* expansion fingerprints and UCT selection on synthetic trees.

Nodes get a human label (``"a1"``, ``"wrong"``...) so snapshots never contain
the random ``node_id`` UUID. ``calculate_paper_reward`` is dead code and is
deliberately not snapshotted.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from app import config
from app.alpha_sql import expansion, selection
from app.alpha_sql.scoring import (
    execution_results,
    question_signals,
    reward_cache,
    sql_fingerprint,
    terminal_reward,
)
from app.alpha_sql.search import candidates as controller_candidates
from app.alpha_sql.search import early_stop as controller_early_stop
from app.alpha_sql.search import policy
from app.alpha_sql.search import ranking
from app.alpha_sql.search import recovery
from app.common import sql_text
from app.alpha_sql.actions import ACTION_NAMES, ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from research import controller_fallbacks
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"


def load_corpus() -> dict[str, list[str]]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _clear_reward_cache():
    """The reward cache is module-global; start every test empty."""

    reward_cache.clear_reward_cache()
    yield
    reward_cache.clear_reward_cache()


def run(function, *args, **kwargs) -> Any:
    """Call ``function``; return its result, or a description of the error."""

    try:
        return function(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 - we snapshot the failure
        return {"raised": f"{type(error).__name__}: {error}"}


# ----------------------------------------------------------------------
# Building synthetic nodes
# ----------------------------------------------------------------------


def execution(
    rows: list[Any],
    columns: list[str] | None = None,
    *,
    quality: float | None = 1.0,
    success: bool = True,
    semantic_success: bool = True,
    grounding_success: bool = True,
) -> dict[str, Any]:
    """A result dictionary shaped like the real query executor's output."""

    result: dict[str, Any] = {
        "success": success,
        "message": "Query executed successfully." if success else "no such column",
        "columns": columns if columns is not None else ["value"],
        "rows": rows,
        "row_count": len(rows),
        "semantic_success": semantic_success,
        "semantic_errors": [] if semantic_success else ["forced semantic failure"],
        "semantic_warnings": [],
        "value_grounding_success": grounding_success,
        "value_grounding_errors": []
        if grounding_success
        else ["forced grounding failure"],
    }
    if quality is not None:
        result["semantic_quality_score"] = quality
    return result


class NodeSet:
    """A root node plus labelled terminal nodes built under it."""

    def __init__(self, question: str) -> None:
        self.root = MCTSNode(
            state=ReasoningState(question=question, database_schema="")
        )
        self.labels: dict[int, str] = {id(self.root): "root"}
        self.nodes: list[MCTSNode] = []

    def label(self, node: MCTSNode) -> str:
        return self.labels.get(id(node), "?")

    def add(
        self,
        label: str,
        sql: str,
        result: Any,
        error: str | None = None,
        *,
        revised: bool = False,
        terminal: bool = True,
    ) -> MCTSNode:
        """Add root -> A5 (-> A6) -> A7 and return the last node."""

        state = deepcopy(self.root.state)
        state.generated_sql = sql
        state.execution_result = result
        state.execution_error = error
        state.add_reasoning_step(
            ActionType.SQL_GENERATION, ACTION_NAMES[ActionType.SQL_GENERATION], sql
        )
        node = self.root.add_child(state=state, action=ActionType.SQL_GENERATION)

        if revised:
            state = deepcopy(node.state)
            state.revised_sql = sql
            state.add_reasoning_step(
                ActionType.SQL_REVISION, ACTION_NAMES[ActionType.SQL_REVISION], sql
            )
            node = node.add_child(state=state, action=ActionType.SQL_REVISION)

        if terminal:
            state = deepcopy(node.state)
            state.is_terminal = True
            state.add_reasoning_step(
                ActionType.TERMINATION, ACTION_NAMES[ActionType.TERMINATION], sql
            )
            node = node.add_child(state=state, action=ActionType.TERMINATION)

        self.labels[id(node)] = label
        self.nodes.append(node)
        return node


def describe_candidates(
    node_set: NodeSet, candidates: list[Any]
) -> list[dict[str, Any]]:
    """RankedCandidate objects hold whole trees; keep only stable fields."""

    return [
        {
            "rank": candidate.rank,
            "node": node_set.label(candidate.terminal_node),
            "sql": candidate.sql,
            "reward": candidate.reward,
            "occurrence_count": candidate.occurrence_count,
            "path": candidate.path,
            "execution_result": candidate.execution_result,
        }
        for candidate in candidates
    ]


# ----------------------------------------------------------------------
# Synthetic scenarios (each function builds a fresh node set)
# ----------------------------------------------------------------------

ORDERED_BUDGET_QUESTION = "Show all active projects ordered by approved budget."
VENDORS_QUESTION = "What are the names of all vendors?"
ALPHA_ORDER_QUESTION = "List vendor names ordered alphabetically."
RANK_QUESTION = (
    "Which project has the highest total expenses, and how much of its approved "
    "budget has already been spent as a percentage?"
)
VENDOR_ROWS = [
    {"vendor_name": "AquaPure Systems"},
    {"vendor_name": "BuildSteel Industries"},
]
VENDOR_ROWS_REVERSED = list(reversed(VENDOR_ROWS))


def scenario_legacy_list_results() -> NodeSet:
    """scripts/test_mcts_reward.py: fake list results + one failed SQL."""

    s = NodeSet(ORDERED_BUDGET_QUESTION)
    correct = [
        {"project_name": "Project Alpha", "approved_budget": 5000000},
        {"project_name": "Project Beta", "approved_budget": 3500000},
    ]
    s.add(
        "single_quotes",
        "SELECT project_name, approved_budget FROM projects "
        "WHERE project_status = 'Active' ORDER BY approved_budget DESC;",
        deepcopy(correct),
    )
    s.add(
        "double_quotes",
        "SELECT project_name, approved_budget FROM projects "
        'WHERE project_status = "Active" ORDER BY approved_budget DESC;',
        deepcopy(correct),
    )
    s.add(
        "partial",
        "SELECT project_name FROM projects WHERE project_status = 'Active';",
        [{"project_name": "Project Alpha"}, {"project_name": "Project Beta"}],
    )
    s.add(
        "error",
        "SELECT invalid_column FROM projects;",
        None,
        "no such column: invalid_column",
    )
    return s


def scenario_unordered_vendors() -> NodeSet:
    """scripts/test_equivalent_result_early_stop.py: unordered agreement."""

    s = NodeSet(VENDORS_QUESTION)
    s.add(
        "direct",
        "SELECT vendor_name FROM vendors",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "alias",
        "SELECT v.vendor_name FROM vendors AS v",
        execution(VENDOR_ROWS_REVERSED, ["vendor_name"]),
    )
    s.add(
        "cte",
        "WITH vendor_rows AS (SELECT vendor_name FROM vendors) SELECT vendor_name FROM vendor_rows",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "only_1",
        "SELECT vendor_name FROM vendors WHERE vendor_id = 1",
        execution(VENDOR_ROWS[:1], ["vendor_name"]),
    )
    s.add(
        "only_2",
        "SELECT vendor_name FROM vendors WHERE vendor_id = 2",
        execution(VENDOR_ROWS[1:], ["vendor_name"]),
        revised=True,
    )
    return s


def scenario_cosmetic_variants() -> NodeSet:
    """Three cosmetic variants of one SQL are not independent evidence."""

    s = NodeSet(VENDORS_QUESTION)
    s.add(
        "plain",
        "SELECT vendor_name FROM vendors",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "alias",
        "SELECT v.vendor_name FROM vendors AS v",
        execution(VENDOR_ROWS_REVERSED, ["vendor_name"]),
    )
    s.add(
        "qualified",
        "SELECT vendors.vendor_name FROM vendors",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "only_1",
        "SELECT vendor_name FROM vendors WHERE vendor_id = 1",
        execution(VENDOR_ROWS[:1], ["vendor_name"]),
    )
    s.add(
        "only_2",
        "SELECT vendor_name FROM vendors WHERE vendor_id = 2",
        execution(VENDOR_ROWS[1:], ["vendor_name"]),
    )
    return s


def scenario_explicit_order() -> NodeSet:
    """Row order matters when the question asks for an ordering."""

    s = NodeSet(ALPHA_ORDER_QUESTION)
    s.add(
        "asc_1",
        "SELECT vendor_name FROM vendors ORDER BY vendor_name ASC",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "asc_2",
        "SELECT v.vendor_name FROM vendors AS v ORDER BY v.vendor_name ASC",
        execution(VENDOR_ROWS, ["vendor_name"]),
    )
    s.add(
        "desc_1",
        "SELECT vendor_name FROM vendors ORDER BY vendor_name DESC",
        execution(VENDOR_ROWS_REVERSED, ["vendor_name"]),
    )
    s.add(
        "desc_2",
        "SELECT v.vendor_name FROM vendors AS v ORDER BY v.vendor_name DESC",
        execution(VENDOR_ROWS_REVERSED, ["vendor_name"]),
    )
    s.add(
        "third",
        "SELECT vendor_name FROM vendors WHERE vendor_id = 1 ORDER BY vendor_name ASC",
        execution(VENDOR_ROWS[:1], ["vendor_name"]),
    )
    return s


def scenario_sql_support_tiebreak() -> NodeSet:
    """scripts/test_reward_runtime_scoring.py: exact-SQL support tie-break."""

    s = NodeSet(RANK_QUESTION)
    rows = [["Project Delta", 130250000, 74.43]]
    columns = ["project_name", "total_expenses", "percentage_spent"]
    for label, table in [
        ("a1", "answer_a"),
        ("a2", "answer_a"),
        ("a3", "answer_a"),
        ("b1", "answer_b"),
        ("b2", "answer_b"),
        ("c1", "answer_c"),
    ]:
        s.add(
            label,
            f"SELECT project_name, total_expenses, percentage_spent FROM {table}",
            execution(deepcopy(rows), columns),
        )
    return s


def scenario_quality_dominates_support() -> NodeSet:
    """A repeated lower-quality SQL must not beat a cleaner candidate."""

    s = NodeSet(RANK_QUESTION)
    rows = [["Project Delta", 130250000, 74.43]]
    columns = ["project_name", "total_expenses", "percentage_spent"]
    for index in range(5):
        s.add(
            f"low_{index}",
            "SELECT project_name, total_expenses, percentage_spent FROM answer_b",
            execution(deepcopy(rows), columns, quality=0.90),
        )
    s.add(
        "clean",
        "SELECT project_name, total_expenses, percentage_spent FROM answer_c",
        execution(deepcopy(rows), columns, quality=1.0),
    )
    return s


def scenario_invalid_peers() -> NodeSet:
    """Semantically invalid / failed peers must not vote."""

    s = NodeSet(VENDORS_QUESTION)
    s.add("target", "SELECT vendor_name FROM vendors", execution([["A"]]))
    s.add(
        "disagreeing_peer",
        "SELECT vendor_name FROM vendors WHERE vendor_name = 'B'",
        execution([["B"]]),
    )
    s.add(
        "semantic_fail",
        "SELECT project_name FROM projects",
        execution([["Wrong"]], semantic_success=False),
    )
    s.add(
        "grounding_fail",
        "SELECT vendor_name FROM vendors WHERE vendor_name = 'Nope'",
        execution([["A"]], grounding_success=False),
    )
    s.add(
        "zero_quality",
        "SELECT vendor_name FROM vendors ORDER BY 1",
        execution([["A"]], quality=0.0),
    )
    s.add(
        "exec_failed",
        "SELECT missing FROM vendors",
        execution([], success=False),
    )
    s.add("exec_error", "SELECT missing FROM vendors", None, "no such column: missing")
    s.add("not_select", "DELETE FROM vendors", execution([["A"]]))
    s.add("empty_sql", "", execution([["A"]]))
    return s


def scenario_real_semantic_validation() -> NodeSet:
    """No cached quality score: the reward runs the real semantic validator."""

    s = NodeSet("Which projects are active?")
    rows = [{"project_name": "Project Alpha"}, {"project_name": "Project Beta"}]
    s.add(
        "good",
        "SELECT project_name FROM projects WHERE project_status = 'Active';",
        execution(deepcopy(rows), ["project_name"], quality=None),
    )
    s.add(
        "good_alias",
        "SELECT p.project_name FROM projects p WHERE p.project_status = 'Active'",
        execution(deepcopy(rows), ["project_name"], quality=None),
    )
    s.add(
        "missing_filter",
        "SELECT project_name FROM projects;",
        execution(
            rows + [{"project_name": "Project Gamma"}], ["project_name"], quality=None
        ),
    )
    s.add(
        "wrong_table",
        "SELECT vendor_name FROM vendors;",
        execution([{"vendor_name": "AquaPure Systems"}], ["vendor_name"], quality=None),
    )
    return s


def scenario_recovery_low_quality() -> NodeSet:
    """scripts/test_recovery_confidence_diagnostics.py: low quality."""

    s = NodeSet("test recovery confidence")
    s.add("q76", "SELECT 1;", execution([[1]], quality=0.76))
    s.add("q72", "SELECT value FROM demo;", execution([[1]], quality=0.72))
    return s


def scenario_recovery_high_quality_diverse() -> NodeSet:
    s = NodeSet("test recovery confidence")
    s.add("one", "SELECT 1 AS value;", execution([[1]], quality=0.99))
    s.add("cast", "SELECT CAST(1 AS INTEGER) AS value;", execution([[1]], quality=0.99))
    s.add("one_again", "SELECT 1 AS value;", execution([[1]], quality=0.99))
    return s


def scenario_recovery_same_sql_four() -> NodeSet:
    s = NodeSet("test recovery confidence")
    for index in range(4):
        s.add(f"same_{index}", "SELECT 1 AS value;", execution([[1]], quality=0.99))
    return s


def scenario_mixed_scope() -> NodeSet:
    """UNION answers carrying a ``result_scope`` column (scope-aware grouping)."""

    s = NodeSet(
        "Show the target activity and compare its progress with other activities."
    )
    columns = [
        "result_scope",
        "activity_name",
        "completion_percentage",
        "contractor_name",
    ]
    base_rows = [
        ["target_entity_details", "Foundation Work", 40, None],
        ["peer_comparison", "Steel Erection", 75, None],
        ["peer_comparison", "Piping", 60, None],
    ]
    wider_rows = [
        ["target", "Foundation Work", 40, "BuildCo"],
        ["peer comparison", "Piping", 60, "PipeCo"],
        ["peer comparison", "Steel Erection", 75, "SteelCo"],
    ]
    s.add(
        "narrow",
        "SELECT 'target_entity_details' AS result_scope ... UNION ALL ...",
        execution(deepcopy(base_rows), columns),
    )
    s.add(
        "wider",
        "SELECT 'target' AS result_scope, contractor_name ... UNION ALL ...",
        execution(deepcopy(wider_rows), columns),
    )
    s.add(
        "narrow_again",
        "WITH t AS (...) SELECT 'target_entity_details' AS result_scope",
        execution(deepcopy(base_rows), columns),
    )
    s.add(
        "other_cardinality",
        "SELECT 'target' AS result_scope ... LIMIT 1",
        execution(deepcopy(base_rows[:2]), columns),
    )
    return s


SCENARIOS = {
    "legacy_list_results": scenario_legacy_list_results,
    "unordered_vendors": scenario_unordered_vendors,
    "cosmetic_variants": scenario_cosmetic_variants,
    "explicit_order": scenario_explicit_order,
    "sql_support_tiebreak": scenario_sql_support_tiebreak,
    "quality_dominates_support": scenario_quality_dominates_support,
    "invalid_peers": scenario_invalid_peers,
    "real_semantic_validation": scenario_real_semantic_validation,
    "recovery_low_quality": scenario_recovery_low_quality,
    "recovery_high_quality_diverse": scenario_recovery_high_quality_diverse,
    "recovery_same_sql_four": scenario_recovery_same_sql_four,
    "mixed_scope": scenario_mixed_scope,
}


# ----------------------------------------------------------------------
# Text helpers over the corpus
# ----------------------------------------------------------------------


def test_sql_text_helpers_over_corpus():
    sql_list = load_corpus()["sql"] + [
        "  SELECT  x FROM t ;;  ",
        "-- comment only\nSELECT p.a FROM projects p -- trailing\n/* block */ WHERE p.b > 5",
        "SELECT projects.project_name FROM projects AS projects WHERE projects.x = 1",
        "SELECT a FROM t1 JOIN t2 ON t1.id = t2.id",
        "select * from projects where",
        "with x as (select 1) select * from x",
        "UPDATE projects SET a = 1",
        "",
    ]
    snapshot = {}
    for sql in sql_list:
        snapshot[sql] = {
            "reward.normalize_sql_text": run(sql_fingerprint.normalize_sql_text, sql),
            "reward.sql_has_numeric_comparison_operator": run(
                question_signals.sql_has_numeric_comparison_operator, sql
            ),
            "controller.normalize_sql": run(controller_candidates.normalize_sql, sql),
            "controller.remove_sql_comments": run(sql_text.remove_sql_comments, sql),
            "controller.get_single_table_reference": run(
                controller_candidates.get_single_table_reference, sql
            ),
            "controller.is_select_query": run(controller_candidates.is_select_query, sql),
            "controller.remove_final_semicolon": run(
                controller_candidates.remove_final_semicolon, sql
            ),
        }
    assert_golden("scoring__sql_text_helpers", snapshot)


def select_clause(sql: str) -> str | None:
    """Text between the first SELECT and the next FROM (test-side helper)."""

    match = re.search(r"\bselect\b(.*?)\bfrom\b", sql, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else None


def test_select_item_helpers_over_corpus():
    clauses = [select_clause(sql) for sql in load_corpus()["sql"]]
    clauses += [
        "a, b AS c, t.d e, COUNT(*), ROUND(SUM(x) * 100.0 / y, 2) AS pct",
        "  , a,,b ,",
        "COALESCE(a, (b)), CASE WHEN x IN (1, 2) THEN 'a,b' END",
        "",
    ]
    snapshot = {}
    for clause in clauses:
        if clause is None or clause in snapshot:
            continue
        items = controller_fallbacks.split_top_level_select_items(clause)
        snapshot[clause] = {
            "items": items,
            "simple_column_names": [
                run(controller_fallbacks.simple_column_name, item) for item in items
            ],
        }
    assert_golden("scoring__select_item_helpers", snapshot)


def test_question_helpers_over_corpus():
    questions = load_corpus()["questions"] + [
        "Show projects with budget above 1000000",
        "List vendors with rating at least 4.5",
        "Which materials cost less than -3?",
        "How much has each project spent in total?",
        "Which project has spent the most money?",
        "Top 5 vendors",
    ]
    snapshot = {}
    for question in questions:
        snapshot[question] = {
            "question_requires_order_sensitive_result": run(
                execution_results.question_requires_order_sensitive_result, question
            ),
            "question_requires_grouped_total": run(
                question_signals.question_requires_grouped_total, question
            ),
            "question_requires_ranked_total": run(
                question_signals.question_requires_ranked_total, question
            ),
            "question_has_numeric_comparison": run(
                question_signals.question_has_numeric_comparison, question
            ),
        }
    assert_golden("scoring__question_helpers", snapshot)


def test_sql_contains_quoted_phrase():
    cases = [
        ("SELECT * FROM projects WHERE project_status = 'Active'", "Active"),
        ('SELECT * FROM projects WHERE project_status = "Active"', "active"),
        ("SELECT * FROM projects WHERE project_status = 'Active'", " Active "),
        ("SELECT * FROM projects WHERE project_status = 'Inactive'", "Active"),
        ("SELECT * FROM projects WHERE name = 'Kochi, Kerala'", "Kochi, Kerala"),
        ("SELECT * FROM projects WHERE name LIKE '%Kochi%'", "Kochi"),
        ("SELECT * FROM t WHERE a = 'x.y'", "x.y"),
        ("SELECT * FROM t WHERE a = 'xzy'", "x.y"),
        ("SELECT * FROM t", ""),
    ]
    snapshot = [
        {
            "sql": sql,
            "phrase": phrase,
            "result": run(question_signals.sql_contains_quoted_phrase, sql, phrase),
        }
        for sql, phrase in cases
    ]
    assert_golden("scoring__sql_contains_quoted_phrase", snapshot)


# ----------------------------------------------------------------------
# Execution-result fingerprints
# ----------------------------------------------------------------------

EXECUTION_RESULTS = {
    "none": None,
    "dict_rows_columns": execution(
        [{"b": 2, "a": 1.123456789123}, {"b": 1, "a": 0.5}], ["b", "a"]
    ),
    "list_rows_columns": execution([[2, 1], [1, 0.5]], ["b", "a"]),
    "duplicate_column_labels": execution([[2, 1], [1, 3]], ["id", "ID"]),
    "dict_rows_no_columns": {"success": True, "rows": [{"z": 1, "y": None}]},
    "scalar_rows": execution([3, 1, 2]),
    "row_length_mismatch": execution([[1, 2, 3]], ["a", "b"]),
    "nested_values": execution([[{"k": {2, 1}}, (1, 2)]], ["obj", "tup"]),
    "empty_rows": execution([], ["a"]),
    "success_false": execution([[1]], success=False),
    "semantic_false": execution([[1]], semantic_success=False),
    "grounding_false": execution([[1]], grounding_success=False),
    "semantic_errors_only": {"success": True, "semantic_errors": ["x"], "rows": [[1]]},
    "legacy_list": [{"a": 1}, {"a": 2}],
    "legacy_tuple": (2, 1),
    "legacy_set": {3, 1, 2},
    "legacy_string": "abc",
    "legacy_int": 7,
    "legacy_float": 1.123456789123,
    "legacy_bool": True,
    "dict_without_success": {"rows": [[1]]},
}


def test_execution_result_fingerprints():
    snapshot = {}
    for name, result in EXECUTION_RESULTS.items():
        snapshot[name] = {
            "execution_result_is_valid": run(execution_results.execution_result_is_valid, result),
            "extract_execution_answer": run(execution_results.extract_execution_answer, result),
            "normalize_execution_result(ordered)": run(
                execution_results.normalize_execution_result, result, preserve_row_order=True
            ),
            "normalize_execution_result(unordered)": run(
                execution_results.normalize_execution_result, result, preserve_row_order=False
            ),
        }
        if isinstance(result, dict):
            snapshot[name]["controller.is_valid_real_execution_result"] = run(
                controller_candidates.is_valid_real_execution_result, result
            )
    assert_golden("scoring__execution_result_fingerprints", snapshot)


# ----------------------------------------------------------------------
# Rewards over synthetic node sets
# ----------------------------------------------------------------------


def per_node_scores(s: NodeSet) -> dict[str, Any]:
    """Every per-node score, computed against the whole node set."""

    scores = {}
    for node in s.nodes:
        reward_cache.clear_reward_cache()
        scores[s.label(node)] = {
            "sql": node.state.current_sql(),
            "path": [action.value for action in node.get_path_actions()],
            "is_valid_terminal_node": controller_candidates.is_valid_terminal_node(node),
            "get_result_fingerprint": run(execution_results.get_result_fingerprint, node),
            "get_sql_candidate_fingerprint": run(
                sql_fingerprint.get_sql_candidate_fingerprint, node
            ),
            "calculate_semantic_quality_score": run(
                terminal_reward.calculate_semantic_quality_score, node.state
            ),
            "calculate_legacy_test_reward": run(
                terminal_reward.calculate_legacy_test_reward, node, s.nodes
            ),
            "calculate_provisional_rollout_reward(alone)": run(
                terminal_reward.calculate_provisional_rollout_reward, node
            ),
            "calculate_provisional_rollout_reward(peers)": run(
                terminal_reward.calculate_provisional_rollout_reward, node, s.nodes
            ),
            "calculate_terminal_reward(alone)": run(
                terminal_reward.calculate_terminal_reward, node
            ),
            "calculate_terminal_reward(peers)": run(
                terminal_reward.calculate_terminal_reward, node, s.nodes
            ),
            "cached_reward_details": reward_cache.get_cached_reward_details(node),
        }
    return scores


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_rewards_for_node_sets(scenario):
    s = SCENARIOS[scenario]()
    snapshot = {"question": s.root.state.question, "nodes": per_node_scores(s)}

    reward_cache.clear_reward_cache()
    scored = run(terminal_reward.score_terminal_nodes, s.nodes)
    if isinstance(scored, list):
        scored = [[s.label(node), score] for node, score in scored]
    snapshot["score_terminal_nodes"] = scored
    assert_golden(f"scoring__rewards__{scenario}", snapshot)


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_ranking_and_confidence_for_node_sets(scenario):
    snapshot: dict[str, Any] = {}

    s = SCENARIOS[scenario]()
    snapshot["rank_valid_distinct_candidates"] = describe_candidates(
        s, ranking.rank_valid_distinct_candidates(s.nodes)
    )

    reward_cache.clear_reward_cache()
    s = SCENARIOS[scenario]()
    ranked = ranking.rank_distinct_candidates(s.nodes)
    snapshot["rank_distinct_candidates"] = describe_candidates(s, ranked)
    snapshot["fill_with_independent_valid_rollouts"] = describe_candidates(
        s, ranking.fill_with_independent_valid_rollouts(s.nodes, ranked)
    )

    reward_cache.clear_reward_cache()
    s = SCENARIOS[scenario]()
    representative = run(controller_candidates.choose_representative_node, s.nodes, s.nodes)
    if isinstance(representative, tuple):
        representative = [s.label(representative[0]), representative[1]]
    snapshot["choose_representative_node(all)"] = representative

    # rank_full_budget_hitl_candidates writes hitl_* keys into the execution
    # payloads, so it gets its own fresh node set and runs last.
    reward_cache.clear_reward_cache()
    s = SCENARIOS[scenario]()
    snapshot["rank_full_budget_hitl_candidates"] = describe_candidates(
        s, ranking.rank_full_budget_hitl_candidates(s.nodes)
    )

    s = SCENARIOS[scenario]()
    early_stop = {}
    for completed, requested in [(4, 12), (5, 12), (6, 12), (12, 12), (6, 6)]:
        early_stop[f"completed={completed},requested={requested}"] = run(
            controller_early_stop.should_stop_complex_search_early,
            s.nodes,
            completed_rollouts=completed,
            requested_rollouts=requested,
        )
    snapshot["should_stop_complex_search_early"] = early_stop
    snapshot["should_stop_recovery_search_early(recovery=all)"] = run(
        recovery.should_stop_recovery_search_early, s.nodes, recovery_nodes=s.nodes
    )
    snapshot["should_stop_recovery_search_early(recovery=last)"] = run(
        recovery.should_stop_recovery_search_early,
        s.nodes,
        recovery_nodes=s.nodes[-1:],
    )
    snapshot["is_validated_confidence_healthy"] = {
        str(completed): run(
            controller_early_stop.is_validated_confidence_healthy,
            s.nodes,
            completed_rollouts=completed,
        )
        for completed in [None, 1, 3, 6, 12]
    }
    assert_golden(f"scoring__ranking__{scenario}", snapshot)


def test_reward_cache_and_errors():
    """Single-node calls reuse the cache; peer calls recompute; bad input raises."""

    s = scenario_invalid_peers()
    target, peer = s.nodes[0], s.nodes[1]
    snapshot = {
        "first_alone": terminal_reward.calculate_terminal_reward(target),
        "with_peer": terminal_reward.calculate_terminal_reward(
            target, terminal_nodes=[target, peer]
        ),
        "alone_after_peer_call(cached)": terminal_reward.calculate_terminal_reward(target),
        "alone_forced": terminal_reward.calculate_terminal_reward(
            target, force_recalculate=True
        ),
        "cached_details": reward_cache.get_cached_reward_details(target),
    }

    non_terminal = NodeSet(VENDORS_QUESTION).add(
        "non_terminal",
        "SELECT vendor_name FROM vendors",
        execution([["A"]]),
        terminal=False,
    )
    snapshot["non_terminal"] = {
        "calculate_terminal_reward": run(
            terminal_reward.calculate_terminal_reward, non_terminal
        ),
        "calculate_provisional_rollout_reward": run(
            terminal_reward.calculate_provisional_rollout_reward, non_terminal
        ),
        "get_result_fingerprint": run(execution_results.get_result_fingerprint, non_terminal),
        "get_sql_candidate_fingerprint": run(
            sql_fingerprint.get_sql_candidate_fingerprint, non_terminal
        ),
    }
    snapshot["choose_representative_node(empty)"] = run(
        controller_candidates.choose_representative_node, [], []
    )
    snapshot["rank_valid_distinct_candidates(empty)"] = (
        ranking.rank_valid_distinct_candidates([])
    )
    snapshot["rank_full_budget_hitl_candidates(empty)"] = (
        ranking.rank_full_budget_hitl_candidates([])
    )
    assert_golden("scoring__reward_cache_and_errors", snapshot)


def test_combine_runtime_reward_grid():
    snapshot = {}
    for semantic in [-0.5, 0.0, 0.5, 0.88, 0.9, 1.0, 1.5]:
        for consistency in [-1.0, 0.0, 0.5, 1.0, 2.0]:
            for support in [0.0, 0.5, 1.0, 3.0]:
                key = f"semantic={semantic},consistency={consistency},support={support}"
                snapshot[key] = terminal_reward.combine_runtime_reward(
                    semantic, consistency, support
                )
    snapshot["default_support"] = terminal_reward.combine_runtime_reward(0.8, 0.5)
    snapshot["weights"] = [
        terminal_reward.RUNTIME_SEMANTIC_BASE_WEIGHT,
        terminal_reward.RUNTIME_CONSISTENCY_WEIGHT,
        terminal_reward.RUNTIME_SQL_SUPPORT_WEIGHT,
    ]
    assert_golden("scoring__combine_runtime_reward", snapshot)


# ----------------------------------------------------------------------
# Controller policy helpers
# ----------------------------------------------------------------------


def test_controller_policy_helpers():
    questions = load_corpus()["questions"]
    snapshot: dict[str, Any] = {
        # These thresholds come from env vars (app/config.py loads .env), so
        # they are recorded to make a drift in the environment visible.
        "config": {
            "MCTS_RUNTIME_EXPANSION_SAMPLES": config.MCTS_RUNTIME_EXPANSION_SAMPLES,
            "MCTS_COMPLEX_EARLY_STOP_ENABLED": config.MCTS_COMPLEX_EARLY_STOP_ENABLED,
            "MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS": config.MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS,
            "MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING": config.MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING,
            "MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO": (
                config.MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO
            ),
            "MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY": (
                config.MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY
            ),
        },
    }

    temperatures = {}
    for rollout_number in range(0, 16):
        temperatures[str(rollout_number)] = (
            policy.get_rollout_generation_temperatures(
                rollout_number=rollout_number,
                requested_rollouts=12,
                expansion_temperature=0.8,
                simulation_temperature=0.9,
                current_temperature=0.4,
                terminal_nodes=[],
                completed_rollouts=rollout_number,
            )
        )
    snapshot["get_rollout_generation_temperatures"] = temperatures

    expansion_samples = {}
    for configured in [-1, 0, 1, 3]:
        for rollouts in [6, 12]:
            expansion_samples[f"configured={configured},rollouts={rollouts}"] = run(
                policy.get_runtime_expansion_samples,
                "Which projects are active?",
                configured,
                rollouts,
            )
    for question in questions:
        expansion_samples[f"rollouts=8 | {question}"] = run(
            policy.get_runtime_expansion_samples, question, 3, 8
        )
    snapshot["get_runtime_expansion_samples"] = expansion_samples
    assert_golden("scoring__controller_policy_helpers", snapshot)


# ----------------------------------------------------------------------
# Expansion and selection
# ----------------------------------------------------------------------


def test_expansion_helpers():
    snapshot: dict[str, Any] = {}

    samples = {}
    for action in ActionType:
        for configured in [-1, 0, 1, 3, 5]:
            samples[f"{action.value},configured={configured}"] = run(
                expansion.get_samples_for_action, action, configured
            )
    snapshot["get_samples_for_action"] = samples

    texts = [None, "", "   ", "  SELECT  A\n FROM\tB ; ", "Mixed CASE text", "a b"]
    snapshot["normalize_text"] = [
        [text, expansion.normalize_state_output(text)] for text in texts
    ]

    states = {}
    empty = ReasoningState(question="Q", database_schema="")
    states["empty"] = empty

    with_step = deepcopy(empty)
    with_step.add_reasoning_step(
        ActionType.SCHEMA_SELECTION, "Schema Selection", "  Projects(A, B) "
    )
    states["one_step"] = with_step

    with_sql = deepcopy(with_step)
    with_sql.generated_sql = "SELECT  a FROM  projects"
    with_sql.add_reasoning_step(
        ActionType.SQL_GENERATION, "SQL Generation", "SELECT a FROM projects"
    )
    states["generated_sql"] = with_sql

    revised = deepcopy(with_sql)
    revised.revised_sql = "SELECT b FROM projects"
    revised.execution_error = "  No Such Column: A "
    states["revised_with_error"] = revised

    terminal = deepcopy(revised)
    terminal.is_terminal = True
    states["terminal"] = terminal

    snapshot["create_state_fingerprint"] = {
        name: expansion.create_state_fingerprint(state)
        for name, state in states.items()
    }

    root = MCTSNode(state=empty)
    root.add_child(state=with_step, action=ActionType.SCHEMA_SELECTION)
    snapshot["child_fingerprint_exists"] = {
        "same_action_same_state": expansion.child_fingerprint_exists(
            root, ActionType.SCHEMA_SELECTION, deepcopy(with_step)
        ),
        "other_action_same_state": expansion.child_fingerprint_exists(
            root, ActionType.QUESTION_REPHRASING, deepcopy(with_step)
        ),
        "same_action_other_state": expansion.child_fingerprint_exists(
            root, ActionType.SCHEMA_SELECTION, with_sql
        ),
    }
    assert_golden("scoring__expansion_helpers", snapshot)


def build_selection_tree() -> tuple[MCTSNode, dict[int, str]]:
    """Root with one child per START action, with fixed visits/rewards."""

    root = MCTSNode(state=ReasoningState(question="Q", database_schema=""))
    root.visits = 10
    root.total_reward = 6.0
    labels = {id(root): "root"}
    stats = {
        ActionType.QUESTION_REPHRASING: (3, 2.4),
        ActionType.SCHEMA_SELECTION: (3, 2.4),  # tie with A1
        ActionType.COLUMN_VALUE_IDENTIFICATION: (2, 0.5),
        ActionType.COLUMN_FUNCTION_IDENTIFICATION: (1, 0.5),
        ActionType.SQL_GENERATION: (1, 0.0),
    }
    for action, (visits, total) in stats.items():
        state = deepcopy(root.state)
        state.add_reasoning_step(
            action, ACTION_NAMES[action], f"output for {action.value}"
        )
        child = root.add_child(state=state, action=action)
        child.visits = visits
        child.total_reward = total
        labels[id(child)] = action.value
    return root, labels


def test_selection_uct():
    root, labels = build_selection_tree()
    snapshot: dict[str, Any] = {}

    for constant in [0.0, 1.0, selection.DEFAULT_EXPLORATION_CONSTANT]:
        snapshot[f"uct(c={constant})"] = {
            labels[id(child)]: selection.calculate_uct_score(root, child, constant)
            for child in root.children
        }

    unvisited = root.add_child(
        state=deepcopy(root.state), action=ActionType.SQL_GENERATION
    )
    labels[id(unvisited)] = "A5_unvisited"
    snapshot["uct_unvisited_child"] = selection.calculate_uct_score(root, unvisited)
    root.children.remove(unvisited)

    fresh_parent = MCTSNode(state=root.state)
    snapshot["uct_unvisited_parent"] = selection.calculate_uct_score(
        fresh_parent, root.children[0]
    )

    # Ties are broken with the global ``random`` module (seeded per test).
    snapshot["select_best_child(c=0)x5"] = [
        labels[id(selection.select_best_child(root, 0.0))] for _ in range(5)
    ]
    snapshot["select_best_child(default)"] = labels[
        id(selection.select_best_child(root))
    ]
    snapshot["select_best_child(no_children)"] = run(
        selection.select_best_child, fresh_parent
    )

    snapshot["select_node_for_expansion(samples=1)"] = labels.get(
        id(selection.select_node_for_expansion(root, samples_per_action=1)), "other"
    )
    snapshot["select_node_for_expansion(samples=2)"] = labels.get(
        id(selection.select_node_for_expansion(root, samples_per_action=2)), "other"
    )
    snapshot["select_node_for_expansion(samples=0)"] = run(
        selection.select_node_for_expansion, root, samples_per_action=0
    )
    assert_golden("scoring__selection_uct", snapshot)

"""
End-to-end replay of the Alpha-SQL MCTS search (plan step 0.6).

Each test runs the REAL ``run_mcts_search`` (real actions, prompts, SQL
execution on the test database, validation, reward and ranking). Only the LLM
is replaced, by the pure scripted responder in ``llm_scripts.py``.

Determinism: ``MCTS_PARALLEL_WORKERS=1`` (conftest), a fixed ``random_seed``,
``random.seed()`` before every search, and every module cache cleared first.

What is snapshotted per question (``e2e__<scenario>``):

* the complexity decision and initial checkpoint the API would choose;
* every rollout: number, action path, SQL, provisional reward, validity;
* every ranked candidate: rank, SQL, reward, occurrence count, path, and
  the execution payload (rows, semantic flags, errors, warnings);
* the LLM call count per label and the ordered list of
  ``(label, sha256(messages))`` for every LLM call.

Timings are never part of the payload, so they are not stripped here.
"""

from __future__ import annotations

import random
import time
from collections import Counter

import pytest

from tests.golden.snapshot import assert_golden
from tests.integration import llm_scripts

pytestmark = [pytest.mark.integration, pytest.mark.golden]

RANDOM_SEED = 20240601

# Same values the API service uses (alpha_sql_service defaults).
EXPANSION_SAMPLES = 3
EXPANSION_TEMPERATURE = 0.85
SIMULATION_TEMPERATURE = 0.85
MAX_SIMULATION_STEPS = 10

# A deadline is needed for recovery mode to run at all (the controller skips
# recovery for direct calls without one). It is far in the future, so it never
# triggers with the instant fake LLM.
FAR_DEADLINE_SECONDS = 3600.0


def clear_search_caches() -> None:
    """Reset every module-level cache that could leak between searches."""

    from app.alpha_sql.action_handlers.grounding import (
        get_cached_value_retrieval_context,
    )
    from app.alpha_sql.action_handlers.support_plan import (
        clear_intermediate_action_cache,
    )
    from app.alpha_sql.scoring.reward_cache import clear_reward_cache
    from app.value_retrieval import retriever

    clear_reward_cache()
    clear_intermediate_action_cache()
    get_cached_value_retrieval_context.cache_clear()
    retriever.retrieve_relevant_values.cache_clear()

    # Building the MinHash LSH value index consumes the GLOBAL ``random``
    # state (datasketch). Build it now, before the search re-seeds ``random``,
    # so the search does not depend on whether an earlier test built it.
    retriever.get_value_index()


@pytest.fixture(autouse=True)
def _clean_caches():
    clear_search_caches()
    yield
    clear_search_caches()


def choose_checkpoint(question: str, database_schema: str) -> tuple[dict, int]:
    """Mirror how ``alpha_sql_service`` picks the initial rollout checkpoint."""

    from app.alpha_sql.search.policy import MCTS_MAX_ROLLOUTS
    from app.alpha_sql.query_complexity import classify_query_complexity

    complexity = classify_query_complexity(
        question=question,
        database_schema=database_schema,
    )
    simple_rollouts, complex_rollouts = 6, 12  # service defaults
    if complexity.complexity.value.upper() == "SIMPLE":
        checkpoint = min(simple_rollouts, MCTS_MAX_ROLLOUTS)
    else:
        checkpoint = min(complex_rollouts, MCTS_MAX_ROLLOUTS)

    decision = {
        "complexity": complexity.complexity.value,
        "confidence": complexity.confidence,
        "reason": complexity.reason,
        "initial_checkpoint_rollouts": checkpoint,
    }
    return decision, checkpoint


def describe_rollout(rollout) -> dict:
    from app.alpha_sql.search.candidates import is_valid_terminal_node

    return {
        "rollout_number": rollout.rollout_number,
        "path": rollout.path,
        "sql": rollout.sql,
        "provisional_reward": rollout.provisional_reward,
        "valid": is_valid_terminal_node(rollout.terminal_node),
        "execution_error": rollout.execution_error,
    }


def describe_candidate(candidate) -> dict:
    from app.alpha_sql.search.candidates import is_valid_terminal_node

    return {
        "rank": candidate.rank,
        "sql": candidate.sql,
        "reward": candidate.reward,
        "occurrence_count": candidate.occurrence_count,
        "path": candidate.path,
        "valid": is_valid_terminal_node(candidate.terminal_node),
        "execution_error": candidate.execution_error,
        # The stored execution payload has no timings, so it is kept whole.
        "execution_result": candidate.execution_result,
    }


def describe_terminal(node) -> dict:
    return {
        "path": [action.value for action in node.get_path_actions()],
        "sql": node.state.current_sql(),
        "execution_error": node.state.execution_error,
    }


def describe_llm_calls(calls) -> dict:
    return {
        "count_per_label": dict(
            sorted(Counter(label or "<unlabelled>" for label, _ in calls).items())
        ),
        "sequence": [
            [label or "<unlabelled>", llm_scripts.prompt_hash(messages)]
            for label, messages in calls
        ],
    }


def run_search_for(question: str, fake_llm) -> dict:
    """Run one search the way the API does and describe the result."""

    from app.alpha_sql.action_handlers.executor import execute_action
    from app.alpha_sql.search.engine import run_mcts_search
    from app.alpha_sql.search.policy import MCTS_MAX_ROLLOUTS
    from app.alpha_sql.state import ReasoningState
    from app.database.schema_reader import format_schema_for_llm

    fake_llm.script = llm_scripts.scripted_reply
    random.seed(RANDOM_SEED)

    database_schema = format_schema_for_llm()
    decision, checkpoint = choose_checkpoint(question, database_schema)

    initial_state = ReasoningState(
        question=question,
        database_schema=database_schema,
    )
    result = run_mcts_search(
        initial_state=initial_state,
        action_executor=execute_action,
        number_of_rollouts=MCTS_MAX_ROLLOUTS,
        expansion_samples=EXPANSION_SAMPLES,
        expansion_temperature=EXPANSION_TEMPERATURE,
        simulation_temperature=SIMULATION_TEMPERATURE,
        max_simulation_steps=MAX_SIMULATION_STEPS,
        random_seed=RANDOM_SEED,
        deadline_monotonic=time.perf_counter() + FAR_DEADLINE_SECONDS,
        initial_checkpoint_rollouts=checkpoint,
    )

    return {
        "question": question,
        "complexity_decision": decision,
        "rollouts_completed": len(result.rollout_results),
        "terminal_node_count": len(result.terminal_nodes),
        # Recovery attempts are appended to terminal_nodes after the rollouts.
        "recovery_attempts": len(result.terminal_nodes) - len(result.rollout_results),
        "rollouts": [describe_rollout(r) for r in result.rollout_results],
        "terminal_nodes": [describe_terminal(n) for n in result.terminal_nodes],
        "ranked_candidates": [describe_candidate(c) for c in result.ranked_candidates],
        "llm_calls": describe_llm_calls(fake_llm.calls),
    }


def test_simple_lookup_search(fake_llm):
    assert_golden(
        "e2e__simple_lookup",
        run_search_for(llm_scripts.SIMPLE_LOOKUP_QUESTION, fake_llm),
    )


def test_aggregate_search(fake_llm):
    assert_golden(
        "e2e__aggregate",
        run_search_for(llm_scripts.AGGREGATE_QUESTION, fake_llm),
    )


def test_join_search(fake_llm):
    assert_golden(
        "e2e__join",
        run_search_for(llm_scripts.JOIN_QUESTION, fake_llm),
    )


def test_a6_repair_search(fake_llm):
    assert_golden(
        "e2e__a6_repair",
        run_search_for(llm_scripts.REPAIR_QUESTION, fake_llm),
    )


def test_all_fail_search_fails_open_to_hitl(fake_llm):
    assert_golden(
        "e2e__all_fail_hitl_fail_open",
        run_search_for(llm_scripts.ALL_FAIL_QUESTION, fake_llm),
    )

"""Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.alpha_sql.search instead."""

from app.common.sql_text import remove_sql_comments
from app.alpha_sql.search.policy import (
    DEFAULT_NUMBER_OF_ROLLOUTS,
    MCTS_MAX_RECOVERY_ATTEMPTS,
    MCTS_MAX_ROLLOUTS,
    MCTS_RECOVERY_MAX_TEMPERATURE,
    MCTSSearchDeadlineExceeded,
    get_rollout_generation_temperatures,
    get_runtime_expansion_samples,
)
from app.alpha_sql.search.candidates import (
    MCTSResult,
    RankedCandidate,
    choose_representative_node,
    get_single_table_reference,
    is_select_query,
    is_valid_real_execution_result,
    is_valid_terminal_node,
    normalize_sql,
    remove_final_semicolon,
)
from app.alpha_sql.search.ranking import (
    fill_with_independent_valid_rollouts,
    rank_distinct_candidates,
    rank_full_budget_hitl_candidates,
    rank_valid_distinct_candidates,
)
from app.alpha_sql.search.early_stop import (
    _high_quality_result_fingerprint,
    is_validated_confidence_healthy,
    should_stop_complex_search_early,
)
from app.alpha_sql.search.recovery import (
    build_recovery_terminal_node,
    run_recovery_until_confident,
    should_stop_recovery_search_early,
)
from app.alpha_sql.search.engine import run_mcts_search

__all__ = [
    "DEFAULT_NUMBER_OF_ROLLOUTS",
    "MCTS_MAX_RECOVERY_ATTEMPTS",
    "MCTS_MAX_ROLLOUTS",
    "MCTS_RECOVERY_MAX_TEMPERATURE",
    "MCTSResult",
    "MCTSSearchDeadlineExceeded",
    "RankedCandidate",
    "_high_quality_result_fingerprint",
    "build_recovery_terminal_node",
    "choose_representative_node",
    "fill_with_independent_valid_rollouts",
    "get_rollout_generation_temperatures",
    "get_runtime_expansion_samples",
    "get_single_table_reference",
    "is_select_query",
    "is_valid_real_execution_result",
    "is_valid_terminal_node",
    "is_validated_confidence_healthy",
    "normalize_sql",
    "rank_distinct_candidates",
    "rank_full_budget_hitl_candidates",
    "rank_valid_distinct_candidates",
    "remove_final_semicolon",
    "remove_sql_comments",
    "run_mcts_search",
    "run_recovery_until_confident",
    "should_stop_complex_search_early",
    "should_stop_recovery_search_early",
]

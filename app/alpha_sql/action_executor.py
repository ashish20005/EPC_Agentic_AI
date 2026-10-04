"""
Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.alpha_sql.action_handlers instead.
"""

from app.alpha_sql.action_handlers.grounding import (  # noqa: F401
    _detect_explicit_named_entity_lookup,
    _looks_like_filter_predicate,
    extract_retrieved_value_map,
    extract_sql_text_filters,
    get_cached_value_retrieval_context,
    get_value_retrieval_context,
    validate_required_retrieved_entity_filter,
    validate_sql_value_grounding,
)
from app.alpha_sql.action_handlers.prompt_builders import (  # noqa: F401
    SQL_REVISION_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_a5_candidate_guidance,
    build_question_intent_constraints,
    build_reasoning_history,
    build_standard_action_prompt,
    build_structured_query_plan,
    build_universal_result_grain_contract,
)
from app.alpha_sql.action_handlers.sanitizers import (  # noqa: F401
    clean_filter_expression,
    remove_sorting_from_conditions,
    safely_extract_sql,
    sanitize_a3_output,
    sanitize_a4_output,
)
from app.alpha_sql.action_handlers.support_plan import (  # noqa: F401
    clear_intermediate_action_cache,
    prepare_shared_support_plan,
)
from app.alpha_sql.action_handlers.revision_prompts import (  # noqa: F401
    build_sql_revision_prompt,
    build_sql_revision_retry_prompt,
)
from app.alpha_sql.action_handlers.sql_repair import (  # noqa: F401
    normalize_generated_aggregate_filter_shape,
)
from app.alpha_sql.action_handlers.execution import (  # noqa: F401
    execute_sql_and_update_state,
)
from app.alpha_sql.action_handlers.executor import (  # noqa: F401
    execute_action,
    get_action_generation_settings,
)

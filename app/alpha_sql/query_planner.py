"""
Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.alpha_sql.planning instead.
"""

from app.alpha_sql.planning.decomposition import (  # noqa: F401
    build_question_decomposition_prompt,
    decompose_question,
)
from app.alpha_sql.planning.planner import (  # noqa: F401
    build_query_plan,
    build_query_plan_hard_constraints_prompt,
    build_query_plan_prompt,
)
from app.alpha_sql.planning.recognizers import (  # noqa: F401
    _has,
    _normalize_question_text,
)

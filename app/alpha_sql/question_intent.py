"""Facade kept during refactoring Phase 4; removed in step 4.9. Import from app.alpha_sql.intent instead."""

from app.alpha_sql.intent.detectors.output_scope import _direct_output_scope  # noqa: F401
from app.alpha_sql.intent.detectors.projection import (  # noqa: F401
    detect_direct_projection_columns,
    detect_filter_role_columns,
    detect_negated_projection_columns,
)
from app.alpha_sql.intent.detectors.relational import detect_relational_detail_outputs  # noqa: F401
from app.alpha_sql.intent.model import QuestionIntent  # noqa: F401
from app.alpha_sql.intent.pipeline import build_question_intent  # noqa: F401

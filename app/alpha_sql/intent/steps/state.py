"""Shared state of one ``build_question_intent`` run.

``start_intent_build`` normalises the question and runs the up-front topic
detectors (in the original order); the pipeline steps then read these facts
and update ``state.intent``. Facts that a later step needs from an earlier
step (for example ``active_project_phrase``) are stored on the state too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from app.alpha_sql.intent.detectors.full_row import (
    _is_full_row_wildcard_request,
    _is_scoped_anchor_full_detail_request,
    _detect_full_row_tables,
)
from app.alpha_sql.intent.detectors.ordering import _detect_generic_aggregate_ranking
from app.alpha_sql.intent.detectors.relational import (
    _detect_project_expense_vendor_bundle,
    _detect_schema_wide_column_lookup,
    _requests_scoped_relationship_integrity,
    _requests_peer_comparison,
)
from app.alpha_sql.intent.detectors.topics import (
    _contains_project_topic,
    _contains_expense_topic,
    _is_po_context,
    _vendor_requested_in_po_context,
    _detect_purchase_order_year_requirement,
    _is_material_delivery_balance_question,
    _is_current_delivery_problem_question,
    _is_direct_project_expense_row_listing,
    _is_database_table_listing_question,
)
from app.alpha_sql.intent.model import QuestionIntent
from app.alpha_sql.intent.normalize import (
    _strip_terminal_ui_role_artifact,
    _normalize_and_repair_question,
    _has,
)


class _FinalMarker:
    """Sentinel type: a step returned the final intent (early exit)."""

    def __repr__(self) -> str:
        return "FINAL"


# A step returns FINAL to stop the pipeline; the intent is then finalised.
FINAL: Final = _FinalMarker()


@dataclass
class IntentBuildState:
    """The question, its normalised form, the intent being built and shared facts."""

    question: str
    q: str
    intent: QuestionIntent

    # Up-front detector results (computed by ``start_intent_build``).
    project_topic: bool = False
    expense_topic: bool = False
    po_context: bool = False
    po_vendor_context: bool = False
    material_delivery_balance: bool = False
    current_delivery_problem: bool = False
    database_table_listing: bool = False
    direct_project_expense_rows: bool = False
    po_order_year: int | None = None
    aggregate_ranking: dict[str, str] | None = None
    project_expense_vendor_bundle: tuple[str, str, str] | None = None
    schema_wide_lookup: tuple[str, str, str, bool] | None = None
    full_row_requested: bool = False
    full_row_tables: set[str] = field(default_factory=set)
    full_row_table: str | None = None

    # Facts computed by one step and read by a later step.
    direct_projection_columns: set[str] = field(default_factory=set)
    active_project_phrase: bool = False
    per_project_total: bool = False
    total_expense_requested: bool = False
    percentage_threshold: tuple[str, float] | None = None
    budget_percentage_phrase: bool = False
    sort_all_by_percentage: bool = False
    highest_budget_percentage: bool = False
    ranked_highest_expense: bool = False
    ranked_lowest_expense: bool = False
    po_expense_difference: bool = False
    direct_output_order: list[str] = field(default_factory=list)


def _add_generic_status_note(intent: QuestionIntent, q: str) -> None:
    """Bare "status" asks for a status output, but not automatically project_status."""

    # Bare "status" is an output request, but it is not automatically
    # project_status.  The relevant grounded entity/schema path decides the
    # concrete *_status column (for example purchase_orders.po_status for a
    # vendor-linked PO lookup).
    generic_status_requested = bool(
        _has(q, r"\bstatus\b")
        and not _has(
            q,
            r"\b(project|po|purchase\s+order|delivery|activity|"
            r"construction\s+activity|drawing|milestone)\s+status\b",
        )
    )
    if generic_status_requested:
        intent.notes.append(
            "The user explicitly requested a status output. Return the "
            "semantically appropriate grounded *_status column; do not replace "
            "status with name/category/rating fields and do not assume "
            "project_status unless project context actually requires it."
        )


def start_intent_build(question: str) -> IntentBuildState:
    """Normalise the question and run the up-front detectors in their original order."""

    clean_question = _strip_terminal_ui_role_artifact(question)
    q = _normalize_and_repair_question(clean_question)
    intent = QuestionIntent(question=clean_question)
    state = IntentBuildState(question=question, q=q, intent=intent)

    intent.require_scoped_relationship_integrity = (
        _requests_scoped_relationship_integrity(question)
    )
    intent.require_peer_comparison = _requests_peer_comparison(question)
    intent.require_scoped_anchor_full_details = bool(
        intent.require_scoped_relationship_integrity
        and _is_scoped_anchor_full_detail_request(q)
    )

    state.project_topic = _contains_project_topic(q)
    state.expense_topic = _contains_expense_topic(q)
    state.po_context = _is_po_context(q)

    _add_generic_status_note(intent, q)

    state.po_vendor_context = _vendor_requested_in_po_context(q)
    state.material_delivery_balance = _is_material_delivery_balance_question(q)
    state.current_delivery_problem = _is_current_delivery_problem_question(q)
    state.database_table_listing = _is_database_table_listing_question(q)
    state.direct_project_expense_rows = _is_direct_project_expense_row_listing(q)
    state.po_order_year = _detect_purchase_order_year_requirement(q)
    state.aggregate_ranking = _detect_generic_aggregate_ranking(q)
    state.project_expense_vendor_bundle = _detect_project_expense_vendor_bundle(
        question
    )
    state.schema_wide_lookup = _detect_schema_wide_column_lookup(question)
    state.full_row_requested = (
        _is_full_row_wildcard_request(q)
        and not intent.require_scoped_anchor_full_details
    )
    state.full_row_tables = _detect_full_row_tables(q)
    state.full_row_table = (
        next(iter(state.full_row_tables)) if len(state.full_row_tables) == 1 else None
    )
    return state

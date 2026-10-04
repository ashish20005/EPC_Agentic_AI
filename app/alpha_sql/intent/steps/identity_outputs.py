"""Basic output identities: default display columns (project_name,
vendor_name, material_name, po_number, ...) unless the user named narrower
answer fields.
"""

from __future__ import annotations

from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.normalize import _has
from app.alpha_sql.intent.steps.state import IntentBuildState


def step_project_identity_output(state: IntentBuildState) -> None:
    """Default to project_name unless explicit answer fields name something narrower."""

    # Explicit answer fields take precedence over generic entity identity
    # defaults.  For example, "give planned and actual dates for project X"
    # names a project as a FILTER TARGET; it does not automatically ask to
    # return project_name.  Conversely, "show active projects" has no narrower
    # projection, so project_name remains the natural default identity.
    intent, q = state.intent, state.q
    direct_projection_columns = set(detect_direct_projection_columns(state.question))
    state.direct_projection_columns = direct_projection_columns

    if _has(q, r"\bproject\s+names?\b"):
        intent.required_output_columns.add("project_name")
    elif (
        state.project_topic
        and _has(q, r"\b(which|show|list|display|give|what|find)\b")
        and (
            not direct_projection_columns or "project_name" in direct_projection_columns
        )
    ):
        intent.required_output_columns.add("project_name")


def step_vendor_identity_outputs(state: IntentBuildState) -> None:
    """Keep vendor identity outputs faithful to the requested projection."""

    intent, q = state.intent, state.q
    direct_projection_columns = state.direct_projection_columns
    explicit_vendor_id_output = "vendor_id" in direct_projection_columns
    explicit_vendor_name_output = "vendor_name" in direct_projection_columns

    # Keep vendor identity outputs faithful to the user's requested projection.
    # "vendor ids" means vendor_id, not vendor_name.  Preserve the historical
    # shorthand behavior for generic requests such as "show vendors" /
    # "which vendors", where vendor_name is the natural display identity.
    if explicit_vendor_id_output:
        intent.required_output_columns.add("vendor_id")

    if explicit_vendor_name_output:
        intent.required_output_columns.add("vendor_name")
    elif (
        not explicit_vendor_id_output
        and _has(q, r"\bvendors?\b|\bsuppliers?\b")
        and _has(q, r"\b(which|show|list|display|give|what|find|names?)\b")
    ):
        intent.required_output_columns.add("vendor_name")


def step_rating_material_po_outputs(state: IntentBuildState) -> None:
    """Add performance_rating, material_name and po_number display defaults."""

    intent, q = state.intent, state.q
    if _has(q, r"\bperformance\s+rating\b"):
        intent.required_output_columns.add("performance_rating")

    explicit_material_id_without_name = bool(
        _has(q, r"\bmaterial[_\s]+ids?\b") and not _has(q, r"\bmaterial\s+names?\b")
    )

    if (
        _has(q, r"\bmaterials?\b")
        and _has(q, r"\b(associated|show|list|what|which)\b")
        and not explicit_material_id_without_name
    ):
        intent.required_output_columns.add("material_name")

    po_row_output_requested = bool(
        state.po_context
        and not _has(q, r"\bpurchase\s+order\s+items?\b|\bpo\s+items?\b")
        and (
            _has(q, r"\b(show|list|display|give)\b[\s\S]*\bpurchase\s+orders?\b")
            or _has(q, r"\bwhat\s+purchase\s+orders?\b")
            or _has(
                q,
                r"\bpurchase\s+orders?\b[\s\S]*\b(associated|details?|along\s+with)\b",
            )
        )
    )
    if po_row_output_requested:
        intent.required_output_columns.add("po_number")

"""Request-scoped value evidence prepared once, before entering MCTS."""
from dataclasses import dataclass, replace
from typing import Any
import re
from app.alpha_sql.performance import span
from app.value_retrieval import retriever


@dataclass(frozen=True)
class CandidateEvidence:
    table_name: str
    column_name: str
    value: Any
    matched_phrase: str
    edit_similarity: float


@dataclass(frozen=True)
class ValueRetrievalSnapshot:
    question: str
    context: str
    candidates: tuple[CandidateEvidence, ...]
    error: str | None = None
    resolutions: tuple = ()
    diagnostics: tuple[str, ...] = ()
    schema_notes: tuple[str, ...] = ()
    grounding_status: str = "not_required"


def require_snapshot(state):
    snapshot = state.retrieval_snapshot
    if snapshot is None:
        raise RuntimeError("Value retrieval must be prepared before MCTS.")
    if snapshot.question != state.question:
        raise RuntimeError("Value retrieval snapshot belongs to a different question.")
    return snapshot


def _explicit_text_filter_span(question):
    """Extract a quoted/unquoted text operand from explicit filter grammar.

    This fallback is for unresolved or misspelled field labels that the schema
    parser could not type. Numeric predicates are intentionally excluded.
    """
    pattern = re.compile(
        r"\b(?:where|whose|having|with)\s+(?:the\s+)?(?:column\s+)?"
        r"[a-zA-Z_][a-zA-Z0-9_ ]{0,48}?\s*(?:=|\bis\b|\bequals\b|"
        r"\bcontains\b|\bcontaining\b|\bstarts with\b|\bends with\b|\blike\b)\s*"
        r"(?P<value>[^,;.!?]+)", re.I
    )
    for match in pattern.finditer(question):
        from app.alpha_sql.schema_resolution import trim_scope
        value = re.split(r"\s+(?:and|or|order by|group by|limit)\b", match.group('value'), maxsplit=1, flags=re.I)[0]
        value = trim_scope(value)
        value = value.strip().strip("\"'").strip().strip('%_')
        if value and not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value) and not re.match(
            r"^(?:above|below|greater than|less than|at least|at most)\s*[-+]?\d+(?:\.\d+)?$",
            value, re.I,
        ):
            return value
    return None


def prepare_value_retrieval(state):
    # This function is called serially by the request service before workers exist.
    if state.retrieval_snapshot is not None:
        return require_snapshot(state)
    from app.alpha_sql.question_intent import build_question_intent
    from app.database.project_profile import is_wrench_schema
    intent = build_question_intent(state.question)
    state.semantic_contract = intent
    wrench_schema = is_wrench_schema()
    # Entity spans are derived from the query's value grammar and live schema
    # evidence. Generic table/output wording does not create a value request.
    from app.alpha_sql.entity_contract import extract_entity_filters
    inferred_entities = extract_entity_filters(
        state.question,
        tuple(intent.required_filters),
        output_columns=getattr(intent, "required_output_columns", ()) or (),
    )
    known_entities = {(e.raw_text.casefold(), e.table, e.column) for e in intent.entity_filters}
    intent.entity_filters = tuple(intent.entity_filters) + tuple(
        e for e in inferred_entities
        if (e.raw_text.casefold(), e.table, e.column) not in known_entities
    )

    # A typed entity mention is a value constraint even when the user did not
    # spell its field as an explicit "column = value" condition.
    from app.alpha_sql.question_intent import FilterRequirement
    for entity in intent.entity_filters:
        # Guessed values (loose wording) stay soft: they are scored, not
        # turned into hard filters.
        if not getattr(entity, "explicit", True):
            continue
        if entity.table and entity.column and not any(
            f.column == entity.qualified_column and f.value == entity.raw_text
            for f in intent.required_filters
        ):
            intent.required_filters.append(
                FilterRequirement(entity.qualified_column, entity.operator, entity.raw_text, True)
            )

    filters = tuple(
        f for f in intent.required_filters
        if f.value_is_text and f.operator in ('=', 'LIKE')
    )
    entities_need_grounding = bool(intent.entity_filters)
    unresolved_filter_span = _explicit_text_filter_span(state.question)
    grounding_required = bool(filters or entities_need_grounding or unresolved_filter_span)
    from app.value_retrieval.diagnostics import capture
    with capture() as diagnostics, span("value_retrieval_pre_mcts"):
        try:
            if not grounding_required:
                candidates = ()
                context = "VALUE GROUNDING: not required. No specific database value was identified; continue schema/value analysis in MCTS."
                diagnostics.append(
                    "VALUE GROUNDING DECISION: not_required; no specific value mention or value filter was identified; "
                    "LSH, edit distance, and embeddings skipped."
                )
            else:
                diagnostics.append(
                    "VALUE GROUNDING DECISION: required; running LSH candidate retrieval, edit-distance scoring, "
                    "embedding evidence, and candidate ranking before MCTS."
                )
                unresolved_spans = [e.raw_text for e in intent.entity_filters if not (e.table and e.column)]
                if unresolved_filter_span:
                    unresolved_spans.append(unresolved_filter_span)
                if filters:
                    retrieval_filters = tuple(
                        FilterRequirement(f.column, '=', f.value.strip('%_')) if f.operator == 'LIKE' else f
                        for f in filters
                    )
                    candidates = retriever.retrieve_relevant_values(state.question, filters=retrieval_filters)
                elif unresolved_spans:
                    # Search only the detected entity span; generic query words
                    # must not be added as independent retrieval phrases.
                    candidates = retriever.retrieve_relevant_values(
                        state.question, raw_phrase=max(unresolved_spans, key=len)
                    )
                else:
                    candidates = retriever.retrieve_relevant_values(state.question)
                context = retriever.format_retrieved_candidates_for_prompt(state.question, candidates)
            evidence = tuple(CandidateEvidence(c.table_name, c.column_name, c.value,
                                              c.matched_phrase, c.edit_similarity)
                             for c in candidates)
            resolutions = ()
            if wrench_schema:
                from app.value_retrieval.literal_grounding import (
                    assign_entity_owners_from_candidates,
                    bind_literals,
                    mark_bound_entities,
                    narrow_entities_to_contained_values,
                )
                # A mention without a known column takes the single column its
                # admitted retrieval candidates share; the value itself is then
                # resolved by the same rules as every typed text filter.
                for raw_text, qualified in assign_entity_owners_from_candidates(intent, candidates):
                    diagnostics.append(
                        f"ENTITY OWNER FROM RETRIEVAL: {raw_text!r} -> {qualified} "
                        "(all admitted candidates share this column)"
                    )
                narrowed = narrow_entities_to_contained_values(intent)
                for phrase, column, value in narrowed:
                    diagnostics.append(
                        f"ENTITY NARROWED: {phrase!r} contains the stored value {column} = {value!r}"
                    )
                resolutions = bind_literals(intent)
                mark_bound_entities(intent, resolutions)
                # A phrase the parser could not settle (lookup value that is not
                # an exact stored value, or an "inside X" label that is not a
                # table) is an error only if retrieval + binding left it unbound.
                for phrase, message in getattr(intent, "deferred_value_errors", ()):
                    key = " ".join(phrase.casefold().split())
                    # A phrase narrowed to a stored value it contains counts too.
                    keys = {key} | {
                        " ".join(value.casefold().split())
                        for original, _column, value in narrowed
                        if " ".join(original.casefold().split()) == key
                    }
                    bound = any(
                        e.grounding_status == "grounded"
                        and " ".join(e.raw_text.casefold().split()) in keys
                        for e in intent.entity_filters
                    )
                    if bound:
                        diagnostics.append(
                            f"DEFERRED PHRASE {phrase!r}: resolved as a database value by literal binding."
                        )
                        continue
                    # Only columns that store the phrase EXACTLY count; every
                    # near-miss also carries matched_phrase == phrase.
                    from app.value_retrieval.literal_grounding import exact_value_owners
                    owners = [f"{t}.{c}" for t, c in exact_value_owners(phrase, candidates)]
                    if len(owners) > 1:
                        message = (
                            f"{phrase!r} is stored as a value in several fields ("
                            + ", ".join(owners)
                            + "). Specify which field you mean."
                        )
                    intent.contract_errors.append(message)
                intent.deferred_value_errors = []
                if resolutions:
                    context += "\nAUTHORITATIVE FILTER RESOLUTION (do not substitute other suggestions):\n"
                    context += "\n".join(f"- {r.column}: {r.original!r} -> {r.operator} {r.value!r} [{r.status}]" for r in resolutions)
            resolution_ok = all(r.status in ("exact", "case", "spelling", "prefix") for r in resolutions)
            if not grounding_required:
                grounding_status = "not_required"
            elif any(r.status == "ambiguous" for r in resolutions):
                grounding_status = "required_ambiguous"
            elif any(r.status == "unmatched" for r in resolutions):
                grounding_status = "required_not_found"
            elif any(not e.table or not e.column for e in intent.entity_filters):
                grounding_status = "required_not_found"
            elif candidates or (resolutions and resolution_ok):
                grounding_status = "required_and_found"
            else:
                grounding_status = "required_not_found"
            if grounding_status == "required_not_found":
                context += "\nVALUE GROUNDING: required, but no justified database candidate was found. Preserve the user's literal and do not substitute a semantic suggestion."
            elif grounding_status == "required_ambiguous":
                context += "\nVALUE GROUNDING: multiple plausible values remain. Preserve all alternatives and request clarification; do not select one by semantic similarity alone."
            snapshot = ValueRetrievalSnapshot(
                state.question, context, evidence, resolutions=resolutions,
                diagnostics=tuple(diagnostics), schema_notes=tuple(intent.notes),
                grounding_status=grounding_status,
            )
            state.entities_grounded = wrench_schema and grounding_status == "required_and_found"
        except Exception as error:
            message = str(error)
            snapshot = ValueRetrievalSnapshot(state.question,
                "Value retrieval failed. Do not invent database values. Error: " + message,
                (), message, diagnostics=tuple(diagnostics), schema_notes=tuple(intent.notes),
                grounding_status="error" if grounding_required else "not_required")
    # Anything still deferred (retrieval failed or never ran) is final.
    for _phrase, message in getattr(intent, "deferred_value_errors", ()):
        intent.contract_errors.append(message)
    intent.deferred_value_errors = []
    state.retrieval_snapshot = snapshot
    # Ground against the same evidence; no per-entity retrieval during actions.
    from app.alpha_sql.action_executor import get_state_semantic_contract
    contract = get_state_semantic_contract(state)
    if not wrench_schema and snapshot.grounding_status not in ("error", "not_required") and contract.entity_filters:
        if any(entity.grounding_status == "ambiguous" for entity in contract.entity_filters):
            grounding_status = "required_ambiguous"
        elif all(entity.grounding_status == "grounded" for entity in contract.entity_filters):
            grounding_status = "required_and_found"
        else:
            grounding_status = "required_not_found"
        if grounding_status != snapshot.grounding_status:
            context = snapshot.context + "\nVALUE GROUNDING RESOLUTION: " + grounding_status + "."
            snapshot = replace(snapshot, context=context, grounding_status=grounding_status)
            state.retrieval_snapshot = snapshot
    return snapshot

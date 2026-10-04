"""Direct output scope extraction: finds the part of a question that names
requested output columns. Used by the projection detectors and (via the
facade) by the semantic validator.
"""

from __future__ import annotations

import re

from app.alpha_sql.intent.detectors.schema_match import (
    _with_starts_filter_clause,
    _prepositional_schema_filter_target_match,
)
from app.alpha_sql.intent.normalize import _normalize_and_repair_question


def _direct_output_scope(question: str) -> str:
    """Return the direct answer-field portion of a SHOW/LIST style question.

    Filter clauses introduced by WHERE/WHOSE/THAT HAS must not leak identifiers
    or filter metrics into the final SELECT list. Underscores are converted to
    spaces so chat-style names such as expense_catogery are still understood.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))

    request_match = re.search(
        r"\b(show|list|display|return|give|get|include|find)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if request_match is None:
        return normalized

    scope = normalized[request_match.start() :]

    boundary_patterns = (
        r"\bfrom\s+(?:the\s+)?(?:table|tables)\s+whose\b",
        r"\bwhose\b",
        r"\bthat\s+(?:has|have|matches?|satisfies?)\b",
    )

    boundary_positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, scope, flags=re.IGNORECASE)
        if match is not None:
            boundary_positions.append(match.start())

    # ``where`` is normally a filter boundary, but natural output lists also
    # use relative phrases such as "the PO item ids where it appears, the
    # corresponding PO ids and vendor ids".  Cutting at that relative WHERE
    # loses real requested output columns and can make A6 replace vendor_id
    # with vendor_name.  Ignore only these narrow reference-style WHERE
    # phrases; ordinary predicates such as "where status is Active" remain
    # hard output-scope boundaries.
    for match in re.finditer(r"\bwhere\b", scope, flags=re.IGNORECASE):
        where_tail = scope[match.start() :]
        relative_reference = bool(
            re.match(
                r"where\s+(?:"
                r"it\s+(?:appears?|occurs?|is\s+used)|"
                r"they\s+(?:appear|occur|are\s+used)|"
                r"(?:this|that|the)\s+(?:material|item|value|record)\s+"
                r"(?:appears?|occurs?|is\s+used)"
                r")\b",
                where_tail,
                flags=re.IGNORECASE,
            )
        )
        if not relative_reference:
            boundary_positions.append(match.start())
            break

    # ``for`` / ``of`` can introduce a filter target even when natural
    # language omits an explicit comparator, e.g. ``for location Kochi, Kerala``
    # or ``for vendor ElectroTech Systems``.  Such filter text must not leak
    # into the direct SELECT projection.  Keep relationship prose intact unless
    # the preposition is followed by a controlled schema/entity target or by an
    # explicit comparison predicate.
    prepositional_filter_target = re.compile(
        r"(?:for|of)\s+(?:the\s+)?(?:"
        r"location|project(?:\s+name|\s+status)?|"
        r"vendor(?:\s+name|\s+category)?|supplier(?:\s+name)?|"
        r"contractor(?:\s+name)?|material(?:\s+name)?|"
        r"activity(?:\s+name|\s+status)?|milestone(?:\s+name)?|"
        r"purchase\s+order(?:\s+number|\s+status)?|po(?:\s+number|\s+status)?|"
        r"completion\s+percent(?:age)?|delay\s+reason|"
        r"ordered\s+quantity|delivered\s+quantity|"
        r"performance\s+rating|approved\s+budget|"
        r"expense\s+(?:amount|date|category)|order\s+date|"
        r"expected\s+delivery\s+date|actual\s+delivery\s+date"
        r")\b",
        flags=re.IGNORECASE,
    )

    for match in re.finditer(r"\b(?:for|of)\b", scope, flags=re.IGNORECASE):
        relation_tail = scope[match.start() :]
        named_filter_target = bool(prepositional_filter_target.match(relation_tail))
        # V17: use the same controlled schema typo matcher as direct
        # projection detection. This catches filter boundaries such as
        # ``for completion percentag 72`` without globally spell-correcting
        # user/database values.
        fuzzy_named_filter_target = _prepositional_schema_filter_target_match(
            relation_tail
        )
        comparator_filter = bool(
            re.match(
                r"(?:for|of)\s+[a-z][a-z0-9_\- ]{0,60}?\s+"
                r"(?:is|equals?|equal\s+to|==|=|!=|<>|>=|<=|>|<)\s+"
                r"(?:['\"]?[-+]?[a-z0-9][a-z0-9_.%\- ]*['\"]?)",
                relation_tail,
                flags=re.IGNORECASE,
            )
        )
        if named_filter_target or fuzzy_named_filter_target or comparator_filter:
            boundary_positions.append(match.start())
            break

    # V27: WITH is ambiguous: it can introduce either another requested
    # output ("show A with B") or a predicate ("show A with B = 10").
    # Do not cut merely because a schema field follows WITH.  Cut only when
    # the WITH phrase contains predicate/value evidence for that leading field.
    # This keeps B visible in "show A, B with B = 10" while preventing a
    # filter-only B from leaking into SELECT in "show A with B = 10".
    for match in re.finditer(r"\bwith\b", scope, flags=re.IGNORECASE):
        relation_tail = scope[match.start() :]
        if _with_starts_filter_clause(relation_tail):
            boundary_positions.append(match.start())
            break

    if boundary_positions:
        scope = scope[: min(boundary_positions)]

    return scope.strip()


def _direct_output_scopes(question: str) -> list[str]:
    """Return every explicit answer-field scope in a question.

    The primary scope is still handled by ``_direct_output_scope`` so WHERE/WHOSE
    filter text cannot leak into the SELECT contract.  Some natural questions,
    however, put the requested projection *after* that filter, for example::

        Show all purchase-order items whose actual delivery was late,
        including PO number, material name, expected date and actual date.

    The old parser stopped at ``whose`` and never examined the trailing
    ``including ...`` list.  That made correct SQL look as if it returned
    unrequested columns, reducing semantic quality by 0.12 per column (capped
    at 0.36) and preventing confidence early-stop.

    Keep the scopes separate so filter predicates remain excluded while a
    trailing INCLUDE/INCLUDING projection can still be recognized.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    scopes: list[str] = []

    primary = _direct_output_scope(question)
    if primary:
        scopes.append(primary)

    for match in re.finditer(
        r"\b(?:including|include)\b",
        normalized,
        flags=re.IGNORECASE,
    ):
        trailing = normalized[match.start() :].strip()
        if trailing and trailing not in scopes:
            scopes.append(trailing)

    return scopes

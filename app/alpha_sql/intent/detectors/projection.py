"""Projection column detectors: requested, negated and filter-role columns.
Called by ``build_question_intent``, ``_finalize_column_role_contract``
and (via the facade) by the semantic validator.
"""

from __future__ import annotations

import re

from app.domain.vocabulary import (  # noqa: F401  (schema knowledge, plan step 3.5)
    PROJECTION_ALIASES as _DIRECT_PROJECTION_ALIASES,
)
from app.alpha_sql.intent.detectors.output_scope import _direct_output_scopes
from app.alpha_sql.intent.detectors.schema_match import (
    _find_projection_alias,
    _with_starts_filter_clause,
)
from app.alpha_sql.intent.normalize import _normalize_and_repair_question


def _explicit_only_projection_scope(question: str) -> str | None:
    """Return the answer-field span governed by an explicit ``only`` modifier.

    ``only`` is a projection operator in questions such as::

        show the project names only for active projects ordered by budget
        show only project names for active projects ordered by budget

    Terms appearing after that output list can still be filters, relationship
    context, grouping keys, or ordering keys.  They must not be promoted into
    the FINAL SELECT merely because they are valid schema columns.

    This is deliberately generic: it operates on the live projection alias
    vocabulary and never hardcodes a project/material/vendor value.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    request_match = re.search(
        r"\b(show|list|display|return|give|get|include|find)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if request_match is None:
        return None

    request_scope = normalized[request_match.start() :]
    only_matches = list(re.finditer(r"\bonly\b", request_scope, flags=re.IGNORECASE))
    if not only_matches:
        return None

    def contains_projection_alias(text: str) -> bool:
        for aliases, _column_name in _DIRECT_PROJECTION_ALIASES:
            for alias in aliases:
                if _find_projection_alias(text, alias) is not None:
                    return True
        return False

    # Suffix form: ``show project names only ...``.  Everything after ONLY is
    # context, not another requested output.  This is the most reliable form
    # because at least one recognized output must occur before ONLY.
    for only_match in only_matches:
        before_only = request_scope[: only_match.start()].strip()
        if contains_projection_alias(before_only):
            return before_only

    # Prefix form: ``show only project names ...`` / ``give me only unit price``.
    # Capture the field list following ONLY, then stop at ordinary context
    # boundaries.  ORDER/SORT/GROUP/RANK clauses are especially important:
    # their columns control result presentation but are not answer columns.
    only_match = only_matches[0]
    after_only = request_scope[only_match.end() :].strip()
    if not after_only:
        return None

    boundary_patterns = (
        r"\bwhere\b",
        r"\bwhose\b",
        r"\bthat\s+(?:has|have|matches?|satisfies?)\b",
        r"\b(?:for|of|from)\b",
        r"\b(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b",
        r"\bin\s+(?:ascending|descending|asc|desc)\s+order\s+(?:by|of)\b",
        r"\binside\s+(?:the\s+)?database\b",
    )
    positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, after_only, flags=re.IGNORECASE)
        if match is not None:
            positions.append(match.start())

    candidate = (after_only[: min(positions)] if positions else after_only).strip(
        " ,.;:-"
    )

    if candidate and contains_projection_alias(candidate):
        return candidate

    return None


def _columns_mentioned_in_scope(scope: str) -> list[str]:
    """Return schema columns explicitly named in a small semantic text span.

    This helper intentionally uses exact alias matching only.  Negation spans
    such as ``do not include project name`` are control language, so fuzzy
    matching arbitrary nearby words would be unsafe.
    """

    matches: list[tuple[int, int, str]] = []
    for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
        for alias in aliases:
            match = re.search(
                rf"\b{re.escape(alias)}\b",
                scope,
                flags=re.IGNORECASE,
            )
            if match is None:
                continue
            matches.append((match.start(), -(match.end() - match.start()), column_name))
            break

    matches.sort()
    ordered: list[str] = []
    for _start, _length, column_name in matches:
        if column_name not in ordered:
            ordered.append(column_name)
    return ordered


def _explicit_requested_projection_scope(question: str) -> str | None:
    """Capture an authoritative explicit output list in correction/follow-up prose.

    Examples of the generic grammar handled here include ``I only requested A,
    B and C`` and ``I asked only for A and B``.  The field list is cut before
    filter/relationship/order context, so a later WHERE-style column cannot
    leak back into SELECT.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    patterns = (
        r"\bonly\s+(?:requested|wanted|needed|required|asked\s+for)\s+",
        r"\b(?:requested|wanted|needed|required|asked\s+for)\s+only\s+",
    )
    start: int | None = None
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match is not None:
            start = match.end()
            break
    if start is None:
        return None

    tail = normalized[start:]
    boundary_patterns = (
        r"\bwhere\b",
        r"\bwhose\b",
        r"\bwith\b",
        r"\bfor\s+(?:the\s+)?(?:records?|rows?|entries?)\b",
        r"\brelated\s+to\b",
        r"\bassociated\s+with\b",
        r"\b(?:order(?:ed)?|sort(?:ed)?|group(?:ed)?|rank(?:ed)?)\s+by\b",
        r"\binside\s+(?:my\s+|the\s+)?database\b",
        r"\bwhy\b",
    )
    positions: list[int] = []
    for pattern in boundary_patterns:
        match = re.search(pattern, tail, flags=re.IGNORECASE)
        if match is not None:
            positions.append(match.start())

    candidate = tail[: min(positions)] if positions else tail
    candidate = candidate.strip(" ,.;:-")
    return candidate or None


def detect_negated_projection_columns(question: str) -> set[str]:
    """Return columns the user explicitly says must NOT be shown.

    Negation is treated as a projection role, not as absence of a schema
    mention.  This prevents sentences such as ``I didn't ask for project name``
    from being misread as a positive request merely because ``project name``
    occurs in the text.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    spans: list[str] = []
    patterns = (
        # "I didn't ask for A or B ..."
        r"\b(?:i\s+)?(?:didn['’]?t|did\s+not|do\s+not|don['’]?t)\s+"
        r"(?:ask\s+for|request|want|need|include|show|return|display)\s+"
        r"(?P<body>[^.;?!]+)",
        # "without A/B in the output"
        r"\bwithout(?:\s+(?:including|showing|returning|displaying))?\s+"
        r"(?P<body>[^.;?!]+)",
        # "exclude/omit A and B"
        r"\b(?:exclude|excluding|omit|omitting)\s+(?P<body>[^.;?!]+)",
    )

    for pattern in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            body = match.group("body")
            # Stop a negated span before a later positive correction clause.
            split = re.split(
                r"\b(?:but|however|instead|only\s+requested|only\s+wanted|"
                r"only\s+needed|only\s+asked\s+for|why)\b",
                body,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if split.strip():
                spans.append(split.strip())

    excluded: set[str] = set()
    for span in spans:
        excluded.update(_columns_mentioned_in_scope(span))
    return excluded


def detect_filter_role_columns(question: str) -> set[str]:
    """Detect schema columns mentioned in filter-only language.

    This does not invent or canonicalize a database VALUE.  It records only the
    structural role of the schema field so A5 can know that a column belongs in
    WHERE/EXISTS rather than SELECT while Value Retrieval remains authoritative
    for the literal value.
    """

    normalized = _normalize_and_repair_question(question.replace("_", " "))
    columns: set[str] = set()
    introducer = re.compile(
        r"\b(?P<introducer>where|whose|with|for|of|related\s+to|associated\s+with)\b\s+(?:the\s+)?",
        flags=re.IGNORECASE,
    )

    for match in introducer.finditer(normalized):
        introducer_name = match.group("introducer").lower()
        if introducer_name == "with":
            # V27: WITH can join requested outputs. Only label its leading
            # schema field as FILTER when predicate/value evidence exists.
            relation_tail = normalized[match.start() :]
            if not _with_starts_filter_clause(relation_tail):
                continue

        tail = normalized[match.end() :]
        # The filter field must occur close to the clause introducer.  Limiting
        # the window prevents unrelated later answer words from being promoted.
        words = list(re.finditer(r"[a-z0-9]+", tail.lower()))[:6]
        if not words:
            continue
        leading = tail[: words[-1].end()]

        candidates: list[tuple[int, int, str]] = []
        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            for alias in aliases:
                alias_match = _find_projection_alias(leading, alias)
                if alias_match is None:
                    continue
                start, end = alias_match
                # Schema label should begin the clause (allowing generic row
                # nouns such as "records with" to be skipped by the nested WITH
                # match rather than matching a distant term here).
                if start > 2:
                    continue
                candidates.append((start, -(end - start), column_name))

        if candidates:
            candidates.sort()
            columns.add(candidates[0][2])

    return columns


def detect_direct_projection_columns(question: str) -> list[str]:
    """Return explicitly requested output columns in user-specified order.

    The parser considers both the normal SHOW/LIST answer scope and any
    trailing INCLUDE/INCLUDING projection list that appears after a WHOSE/WHERE
    condition.  Bare entity nouns are accepted only inside these explicit
    output scopes, which avoids turning filter-only mentions into answer fields.

    Short date labels such as ``expected date`` and ``actual date`` are mapped
    to delivery dates only when the question itself is clearly about delivery
    or purchase-order-item delivery.  This prevents a generic ``actual date``
    phrase in another domain from being silently treated as a delivery field.
    """

    only_scope = _explicit_requested_projection_scope(
        question
    ) or _explicit_only_projection_scope(question)
    scopes = [only_scope] if only_scope else _direct_output_scopes(question)
    if not scopes:
        return []

    normalized_question = _normalize_and_repair_question(question.replace("_", " "))
    material_context = bool(
        re.search(r"\bmaterials?\b", normalized_question, flags=re.IGNORECASE)
    )
    project_context = bool(
        re.search(r"\bprojects?\b", normalized_question, flags=re.IGNORECASE)
    )
    delivery_context = bool(
        re.search(
            r"\b(?:deliver(?:y|ies|ed)|purchase[-\s]+order\s+items?|po\s+items?)\b",
            normalized_question,
            flags=re.IGNORECASE,
        )
    )

    ordered: list[str] = []

    for scope in scopes:
        matches: list[tuple[int, int, str]] = []

        for aliases, column_name in _DIRECT_PROJECTION_ALIASES:
            best: tuple[int, int, str] | None = None
            for alias in aliases:
                alias_match = _find_projection_alias(scope, alias)
                if alias_match is None:
                    continue
                match_start, match_end = alias_match

                # Bare entity nouns are useful output shorthand in phrases such
                # as "show project, contractor, activity and milestone", but the
                # same words can identify a filter target after a preposition,
                # e.g. "give planned and actual dates for project Gamma".  Do
                # not let a target entity leak into the SELECT projection.
                if alias in {
                    "project",
                    "projects",
                    "contractor",
                    "contractors",
                    "activity",
                    "activities",
                    "milestone",
                    "milestones",
                }:
                    before = scope[:match_start]
                    if re.search(
                        r"\b(?:for|of)\s+(?:the\s+)?$", before, flags=re.IGNORECASE
                    ):
                        continue
                    # Do not treat the bare entity token nested inside a more
                    # specific field phrase as a second output.  For example,
                    # ``activity id`` means activity_id, not activity_id +
                    # activity_name; the same rule applies to project id/status
                    # and other qualified entity fields.
                    after = scope[match_end:]
                    if re.match(
                        r"\s+(?:ids?|names?|status|category|rating|email|"
                        r"specialisation|specialization|percentage|reason)\b",
                        after,
                        flags=re.IGNORECASE,
                    ):
                        continue

                candidate = (
                    match_start,
                    -(match_end - match_start),
                    column_name,
                )
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                matches.append(best)

        # V26: when one recognized schema label is fully contained inside a
        # longer recognized label at the same position, keep the longer label.
        # Example: ``total amount`` must not also create a second generic
        # ``amount`` output. This is structural overlap resolution, not a
        # question-specific exception. Contextual multi-output shorthand added
        # below (planned/actual date pairs) is intentionally handled afterward.
        if matches:
            resolved_alias_matches: list[tuple[int, int, str]] = []
            for candidate in sorted(matches):
                start, neg_length, _column = candidate
                end = start + (-neg_length)
                contained = False
                for kept_start, kept_neg_length, _kept_column in resolved_alias_matches:
                    kept_end = kept_start + (-kept_neg_length)
                    if kept_start <= start and end <= kept_end:
                        contained = True
                        break
                if not contained:
                    resolved_alias_matches.append(candidate)
            matches = resolved_alias_matches

        # "correct name" is common in typo-correction material lookups, e.g.
        # "show its material id and correct name".  Bind it to material_name
        # only when the question is clearly about a material and the same output
        # scope explicitly asks for a material id; this avoids treating a bare
        # ambiguous "correct name" as an arbitrary entity name.
        if material_context and re.search(
            r"\bmaterial\s+ids?\b",
            scope,
            flags=re.IGNORECASE,
        ):
            correct_name_match = re.search(
                r"\bcorrect\s+(?:material\s+)?name\b",
                scope,
                flags=re.IGNORECASE,
            )
            if correct_name_match is not None:
                matches.append(
                    (
                        correct_name_match.start(),
                        -(correct_name_match.end() - correct_name_match.start()),
                        "material_name",
                    )
                )

        # Contextual coordinated date shorthand.  Project-level end dates and
        # milestone schedule dates are different schema concepts:
        #   - "planned/actual END (or completion) dates" -> projects.*_end_date
        #   - bare "planned and actual dates for project X" -> milestone rows
        #     (project_milestones.planned_date / actual_date), with milestone_name
        #     included so multiple returned dates are intelligible.
        # Do not silently convert a bare date pair into project end dates.
        if project_context:
            project_pair = re.search(
                r"\bplanned(?P<planned_qual>\s+(?:end|completion))?\s*"
                r"(?:and|&|vs\.?|versus|/)\s*actual"
                r"(?P<actual_qual>\s+(?:end|completion))?\s+dates?\b",
                scope,
                flags=re.IGNORECASE,
            )
            repeated_pair = re.search(
                r"\bplanned\s+date\s*(?:and|&|vs\.?|versus|/)\s*"
                r"actual\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )

            if project_pair is not None:
                explicit_project_end = bool(
                    project_pair.group("planned_qual")
                    or project_pair.group("actual_qual")
                )
                if explicit_project_end:
                    matches.append(
                        (
                            project_pair.start(),
                            -len(project_pair.group(0)),
                            "planned_end_date",
                        )
                    )
                    matches.append(
                        (
                            project_pair.start() + 1,
                            -len(project_pair.group(0)),
                            "actual_end_date",
                        )
                    )
                else:
                    matches.append(
                        (
                            project_pair.start(),
                            -len(project_pair.group(0)),
                            "milestone_name",
                        )
                    )
                    matches.append(
                        (
                            project_pair.start() + 1,
                            -len(project_pair.group(0)),
                            "planned_date",
                        )
                    )
                    matches.append(
                        (
                            project_pair.start() + 2,
                            -len(project_pair.group(0)),
                            "actual_date",
                        )
                    )
            elif repeated_pair is not None:
                matches.append(
                    (
                        repeated_pair.start(),
                        -len(repeated_pair.group(0)),
                        "milestone_name",
                    )
                )
                matches.append(
                    (
                        repeated_pair.start() + 1,
                        -len(repeated_pair.group(0)),
                        "planned_date",
                    )
                )
                matches.append(
                    (
                        repeated_pair.start() + 2,
                        -len(repeated_pair.group(0)),
                        "actual_date",
                    )
                )

        if delivery_context:
            delivery_pair = re.search(
                r"\bexpected\s*(?:and|&|vs\.?|versus|/)\s*actual"
                r"(?:\s+delivery)?\s+dates?\b",
                scope,
                flags=re.IGNORECASE,
            )
            if delivery_pair is not None:
                matches.append(
                    (
                        delivery_pair.start(),
                        -len(delivery_pair.group(0)),
                        "expected_delivery_date",
                    )
                )
                matches.append(
                    (
                        delivery_pair.start() + 1,
                        -len(delivery_pair.group(0)),
                        "actual_delivery_date",
                    )
                )

        # Contextual short forms used naturally in delivery questions.
        if delivery_context:
            expected_match = re.search(
                r"\bexpected\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )
            if expected_match is not None:
                matches.append(
                    (
                        expected_match.start(),
                        -(expected_match.end() - expected_match.start()),
                        "expected_delivery_date",
                    )
                )

            actual_match = re.search(
                r"\bactual\s+date\b",
                scope,
                flags=re.IGNORECASE,
            )
            if actual_match is not None:
                matches.append(
                    (
                        actual_match.start(),
                        -(actual_match.end() - actual_match.start()),
                        "actual_delivery_date",
                    )
                )

        # In PO-header context, a bare "delivery date" means the PO's expected
        # delivery date unless the user explicitly says actual delivery date.
        # Fuzzy matching handles forms such as "delivy date" without enumerating
        # typo spellings.
        po_header_context = bool(
            _find_projection_alias(scope, "po status")
            or _find_projection_alias(scope, "order date")
            or re.search(r"\bpurchase\s+orders?\b", scope, flags=re.IGNORECASE)
        )
        if po_header_context:
            bare_delivery_match = _find_projection_alias(scope, "delivery date")
            actual_delivery_match = _find_projection_alias(
                scope, "actual delivery date"
            )
            expected_delivery_match = _find_projection_alias(
                scope, "expected delivery date"
            )
            if (
                bare_delivery_match is not None
                and actual_delivery_match is None
                and expected_delivery_match is None
            ):
                start, end = bare_delivery_match
                matches.append((start, -(end - start), "expected_delivery_date"))

        matches.sort()

        for _position, _neg_length, column_name in matches:
            if column_name not in ordered:
                ordered.append(column_name)

    # "average completion percentage" is one derived output phrase.  Do not
    # also infer the nested shorter phrase "completion percentage" as a second
    # raw output requirement.
    if (
        "average_completion_percentage" in ordered
        and "completion_percentage" in ordered
    ):
        ordered.remove("completion_percentage")

    # V26: explicit negative projection language wins over a mere schema-word
    # occurrence. The column can still be used later as a FILTER/JOIN/ORDER
    # dependency; it is removed only from the user-visible answer list.
    negated_outputs = detect_negated_projection_columns(question)
    if negated_outputs:
        ordered = [column for column in ordered if column not in negated_outputs]

    return ordered

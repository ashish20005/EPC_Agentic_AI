"""Resolve explicit text filters against live column values, before MCTS only."""
from dataclasses import dataclass, replace
from functools import lru_cache
import re
from rapidfuzz.distance import DamerauLevenshtein


@dataclass(frozen=True)
class LiteralResolution:
    column: str
    original: str
    value: str
    status: str
    alternatives: tuple[str, ...] = ()
    operator: str = '='


def normalize_literal_for_matching(raw):
    """Remove one dangling terminal escape from the comparison form only.

    Exact database values are checked against the original text first. This
    helper is for matching an incomplete user-entered value such as a prefix
    followed by an unmatched backslash; internal or paired backslashes remain
    untouched.
    """
    text = str(raw).strip()
    trailing_backslashes = len(text) - len(text.rstrip('\\'))
    if trailing_backslashes % 2:
        return text[:-1].rstrip()
    return text


@lru_cache(maxsize=128)
def column_values(column, version):
    from app.database.connection import get_connection
    from app.database.schema_reader import quote_identifier
    table, field = column.split('.', 1)
    connection = get_connection()
    try:
        return tuple(str(row[0]) for row in connection.execute(
            f'SELECT DISTINCT {quote_identifier(field)} FROM {quote_identifier(table)} '
            f'WHERE {quote_identifier(field)} IS NOT NULL ORDER BY {quote_identifier(field)}'))
    finally:
        connection.close()


def resolve_literal(column, raw, values, strict=False):
    """Exact first; safe case binding; otherwise conservative spelling correction.

    Stored prefixes permit LIKE; close spelling competitors need clarification. Similar meaning alone is
    never permission to replace an equality filter. Numeric identifiers are not
    spelling mistakes. No database-specific names or answers occur here.
    """
    values = tuple(sorted(set(values)))
    if raw in values:
        return LiteralResolution(column, raw, raw, 'exact')
    if strict:
        return LiteralResolution(column, raw, raw, 'unmatched')
    matching_raw = normalize_literal_for_matching(raw)
    folded = matching_raw.casefold()
    equal = tuple(value for value in values if value.casefold() == folded)
    if len(equal) == 1:
        return LiteralResolution(column, raw, equal[0], 'case')
    if equal:
        return LiteralResolution(column, raw, raw, 'ambiguous', equal)
    if len(folded) < 4 or any(ch.isdigit() for ch in folded) or any(ch in matching_raw for ch in '%_\\'):
        return LiteralResolution(column, raw, raw, 'unmatched')
    prefixes = tuple(value for value in values if value.casefold().startswith(folded))
    if prefixes:
        return LiteralResolution(column, raw, matching_raw + '%', 'prefix', prefixes, 'LIKE')
    ranked = sorted(((DamerauLevenshtein.normalized_similarity(folded, v.casefold()), v)
                     for v in values), reverse=True)
    if not ranked or ranked[0][0] < .80:
        return LiteralResolution(column, raw, raw, 'unmatched')
    best, value = ranked[0]
    rivals = tuple(v for score, v in ranked if best - score < .08)
    if len(rivals) > 1:
        return LiteralResolution(column, raw, raw, 'ambiguous', rivals)
    return LiteralResolution(column, raw, value, 'spelling')


_BOUND_STATUSES = ('exact', 'case', 'spelling', 'prefix')


def _phrase_key(text):
    return ' '.join(str(text).casefold().split())


def _same_value(stored, phrase):
    """True when a stored database value IS the phrase (not merely similar to it)."""
    if _phrase_key(stored) == _phrase_key(phrase):
        return True
    try:
        return float(stored) == float(phrase)  # 108271 vs REAL 108271.0
    except (TypeError, ValueError):
        return False


def exact_value_owners(phrase, candidates):
    """
    Columns whose retrieved stored value equals phrase exactly.

    A candidate's matched_phrase is the phrase that was SEARCHED, so every
    near-miss (108201 for 108271) carries it too. Only the stored value says
    where the phrase actually lives.
    """
    return sorted({(c.table_name, c.column_name) for c in candidates
                   if _same_value(getattr(c, 'value', None), phrase)})


def assign_entity_owners_from_candidates(intent, candidates):
    """
    Give an ownerless value mention the column its retrieval evidence points to.

    Retrieval only admits candidates with exact, edit-distance or prefix
    evidence (never embeddings alone). When every admitted candidate for the
    mention lives in ONE column, that column becomes the mention's owner and
    the mention becomes an ordinary text filter, which bind_literals() then
    resolves with the usual exact/case/prefix/spelling rules. Candidates spread
    over several columns leave the mention unresolved.
    """
    from app.alpha_sql.question_intent import FilterRequirement

    ownerless = [e for e in intent.entity_filters if not (e.table and e.column)]
    if not ownerless or not candidates:
        return []

    assigned = []
    entities = []
    for entity in intent.entity_filters:
        if entity.table and entity.column:
            entities.append(entity)
            continue
        matching = [c for c in candidates
                    if _phrase_key(getattr(c, 'matched_phrase', '')) == _phrase_key(entity.raw_text)]
        if not matching and len(ownerless) == 1:
            # Retrieval searched this single mention; its candidates are its own.
            matching = list(candidates)
        # The column that stores the phrase exactly decides; near-misses in
        # other columns are suggestions only. Two exact owners stay ambiguous.
        exact = exact_value_owners(entity.raw_text, matching)
        owners = set(exact) or {(c.table_name, c.column_name) for c in matching}
        if len(owners) != 1:
            entities.append(entity)
            continue
        table, column = next(iter(owners))
        qualified = f'{table}.{column}'
        stored = next((c.value for c in matching if (c.table_name, c.column_name) == (table, column)), '')
        if exact:
            # The column stores the phrase itself: grounded, not just typed.
            # (bind_literals resolves text only, so a number would otherwise
            # stay unconfirmed and keep its deferred "not found" error.)
            entities.append(replace(entity, table=table, column=column,
                                    canonical_value=entity.raw_text, grounding_status='grounded'))
        else:
            entities.append(replace(entity, table=table, column=column, grounding_status='typed'))
        if not any(f.column == qualified and f.value == entity.raw_text for f in intent.required_filters):
            intent.required_filters.append(FilterRequirement(
                qualified, '=', entity.raw_text, isinstance(stored, str)))
        assigned.append((entity.raw_text, qualified))

    intent.entity_filters = tuple(entities)
    return assigned


_MIN_CONTAINED_VALUE_CHARS = 3


def narrow_entities_to_contained_values(intent):
    """
    Bind a mention to the stored value it contains word for word.

    "details of only its project manager" mentions the stored designation
    'Project Manager' plus extra words. When the whole phrase is not a stored
    value of the mention's column but exactly one longest stored value
    appears inside it as whole words, that value is what the user referred
    to. The mention and its filter are narrowed to it; the usual binding
    rules then resolve it exactly.
    """
    from app.database.version import database_version

    narrowed = []
    entities = []
    for entity in intent.entity_filters:
        if not (entity.table and entity.column) or entity.grounding_status == 'grounded':
            entities.append(entity)
            continue
        column = entity.qualified_column
        values = column_values(column, database_version())
        phrase = entity.raw_text.casefold()
        if any(value.casefold() == phrase for value in values):
            entities.append(entity)
            continue
        contained = {
            value for value in values
            if len(value) >= _MIN_CONTAINED_VALUE_CHARS
            and re.search(r'[A-Za-z]', value)
            and re.search(r'(?<!\w)' + re.escape(value.casefold()) + r'(?!\w)', phrase)
        }
        longest = max((len(v) for v in contained), default=0)
        best = {v.casefold(): v for v in contained if len(v) == longest}
        if len(best) != 1:
            entities.append(entity)
            continue
        value = next(iter(best.values()))
        intent.required_filters = [
            replace(f, value=value) if f.column == column and f.value == entity.raw_text else f
            for f in intent.required_filters
        ]
        entities.append(replace(entity, raw_text=value))
        narrowed.append((entity.raw_text, column, value))
    intent.entity_filters = tuple(entities)
    return narrowed


def mark_bound_entities(intent, resolutions):
    """Mark entities grounded when bind_literals() resolved their filter."""
    by_key = {(r.column, r.original): r for r in resolutions}
    entities = []
    for entity in intent.entity_filters:
        resolution = by_key.get((entity.qualified_column, entity.raw_text))
        if resolution is None or resolution.status not in _BOUND_STATUSES:
            entities.append(entity)
            continue
        completions = tuple(dict.fromkeys(resolution.alternatives))
        entities.append(replace(
            entity,
            canonical_value=resolution.value,
            operator=resolution.operator,
            grounding_status='grounded',
            equivalent_values=(
                completions
                if resolution.status == 'prefix' and len(completions) == 1
                else ()
            ),
        ))
    intent.entity_filters = tuple(entities)


def bind_literals(intent):
    """Bind once during preparation; downstream stages consume the frozen result."""
    from app.database.version import database_version
    strict = bool(re.search(r'\b(?:case[- ]sensitive|verbatim|exact(?:ly)?|exact spelling|exactly as (?:written|typed))\b', intent.question, re.I))
    resolutions = []
    replacements = {}
    for requirement in intent.required_filters:
        if not requirement.value_is_text or requirement.operator != '=':
            continue
        key = (requirement.column, requirement.value)
        if key in replacements:
            continue
        resolution = resolve_literal(requirement.column, requirement.value,
                                     column_values(requirement.column, database_version()), strict)
        resolutions.append(resolution)
        replacements[key] = resolution
        if resolution.status == 'unmatched' and not strict:
            from app.alpha_sql.wrench_runtime import _text_values
            owners = sorted({f'{t}.{c}' for t,c,v in _text_values(database_version())
                             if v.casefold() == requirement.value.casefold() and f'{t}.{c}' != requirement.column})
            if owners:
                intent.contract_errors.append(f'{requirement.value!r} does not match {requirement.column}, but exists in '
                                              + ', '.join(owners) + '. Confirm the intended field; the filter has not been changed.')
        if resolution.status == 'ambiguous':
            choices = ', '.join(repr(v) for v in resolution.alternatives[:8])
            more = ' (additional matches exist)' if len(resolution.alternatives) > 8 else ''
            intent.contract_errors.append(
                f'{requirement.column}: {requirement.value!r} has multiple or partial matches: '
                f'{choices}{more}. Specify the full value or explicitly request starts with/contains.')
        elif resolution.status == 'prefix':
            intent.notes.append(f'Partial value {resolution.original!r} has stored prefix matches in {resolution.column}. '
                                f'Require {resolution.column} LIKE {resolution.value!r}; return ALL matching rows. '
                                'Do not select a single alternative or broaden this to contains matching.')
        elif resolution.status in ('case', 'spelling'):
            intent.notes.append(f'Resolved {requirement.column}: original {resolution.original!r} '
                                f'-> stored value {resolution.value!r} ({resolution.status} match). '
                                'Preserve this resolved equality filter in every SQL candidate.')
    def resolved_fields(column, value):
        resolution = replacements.get((column, value))
        return {'value': resolution.value, 'operator': resolution.operator} if resolution else {}
    intent.required_filters = [replace(f, **resolved_fields(f.column, f.value)) for f in intent.required_filters]
    intent.entity_filters = tuple(replace(e, canonical_value=replacements[(e.qualified_column, e.raw_text)].value,
                                         operator=replacements[(e.qualified_column, e.raw_text)].operator)
                                  if (e.qualified_column, e.raw_text) in replacements else e
                                  for e in intent.entity_filters)
    intent.predicates = tuple(replace(p, **resolved_fields(p.column, p.value)) for p in intent.predicates)
    return tuple(resolutions)

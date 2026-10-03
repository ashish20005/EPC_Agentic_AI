"""Schema-specific entry points; the existing MCTS and grounding stay in use."""
import re

from app.database.project_profile import GUIDANCE, mentioned_tables, projection_registry


def _value_span(question, after, value):
    """(start, end) of a filter value's text in question, searching from after."""
    text = str(value).strip('%').strip()
    if not text:
        return None
    match = re.search(re.escape(text), question[after:], re.I)
    if match is None:
        return None
    return after + match.start(), after + match.end()


def _is_stored_value_in(label, tables):
    """True when label is (case-insensitively) a stored text value of one of tables."""
    from app.alpha_sql.wrench_runtime import _text_values
    from app.database.version import database_version
    key = ' '.join(str(label).casefold().split())
    return any(
        table in tables and ' '.join(value.casefold().split()) == key
        for table, _column, value in _text_values(database_version())
    )


def _spans(question, text):
    return [(m.start(), m.end()) for m in re.finditer(re.escape(text), question, re.I)] if text else []


def _inside_known_mention(question, label, mentions):
    """True when every occurrence of label in question lies within a longer mention."""
    label_spans = _spans(question, label)
    mention_spans = [s for m in mentions if m and len(m) > len(label) for s in _spans(question, m)]
    return bool(label_spans) and all(
        any(start <= ls and le <= end for start, end in mention_spans) for ls, le in label_spans)


def _contradictory_equalities(tree):
    """Columns required (AND) to equal two different text literals: never true for any row."""
    from sqlglot import exp
    problems = []
    for select in tree.find_all(exp.Select):
        where = select.args.get('where')
        if where is None:
            continue
        required = {}
        for node in where.this.flatten() if isinstance(where.this, exp.And) else [where.this]:
            if (isinstance(node, exp.EQ) and isinstance(node.this, exp.Column)
                    and isinstance(node.expression, exp.Literal) and node.expression.is_string):
                key = (node.this.table.casefold(), node.this.name.casefold())
                required.setdefault(key, set()).add(node.expression.this)
        problems += [f'{column} cannot equal both ' + ' and '.join(repr(v) for v in sorted(values))
                     + ' in the same row; this filter can never match.'
                     for (_, column), values in required.items() if len(values) > 1]
    return problems


def build_intent(question):
    from app.alpha_sql.question_intent import QuestionIntent, FilterRequirement
    from app.alpha_sql.semantic_contract import populate_structured_contract
    from app.alpha_sql.table_contract import contract_schema, minimum_fk_closure
    schema = contract_schema()
    intent = QuestionIntent(question=question)
    from app.alpha_sql.schema_resolution import (
        normalize_schema_labels, explicit_tables, trim_scope,
        unknown_filter_labels, unresolved_table_references,
    )
    # "details of IC SCM Head": when the looked-up phrase is a stored value, the
    # words inside it ("IC") are part of the value, not field or table labels.
    # Hide it from label inference/correction, then restore it unchanged.
    from app.alpha_sql.wrench_runtime import lookup_phrase as _lookup_phrase
    looked_up = _lookup_phrase(question)
    if not (looked_up and _is_stored_value_in(looked_up, set(schema['tables']))):
        looked_up = None
    mask = 'zzlookedupvaluezz'
    masked = re.sub(re.escape(looked_up), mask, question, count=1, flags=re.I) if looked_up else question
    normalized, schema_notes, contextual_tables = normalize_schema_labels(masked, schema)
    if looked_up and mask in normalized:
        question = normalized.replace(mask, looked_up)
    else:
        question, schema_notes, contextual_tables = normalize_schema_labels(question, schema)
    intent.notes.extend(schema_notes)
    # "inside X" / "from X" where X is not a table may name a stored VALUE
    # ("inside Earthwork"). Keep X as a value mention for retrieval + literal
    # binding; it is reported as an unknown table only if it stays unbound.
    # Explicit table wording ("the table X", "X table") is always a table
    # reference and is reported at once, as before.
    unknown_table_labels = []
    for unknown_table in unresolved_table_references(question, schema):
        message = f"Unrecognized table reference {unknown_table!r}. Choose a table from the live schema."
        label = re.escape(unknown_table)
        if re.search(rf"\btables?\s+{label}\b|\b{label}\s+tables?\b", question, re.I):
            intent.contract_errors.append(message)
        else:
            unknown_table_labels.append(unknown_table)
            intent.deferred_value_errors.append((unknown_table, message))
    intent.contract_errors.extend(unknown_filter_labels(question,schema))
    q = question.casefold()
    flag_request = bool(re.search(r'(?:marked|flagged|designated) as (?:a )?project managers?|project.manager.flag', q))
    table_question = re.sub(r'\bproject[ _]+managers?\b', '', question, flags=re.I) if flag_request else question
    # Field phrases such as "project key" do not independently request a
    # project table. Their owners are established from schema/context below.
    labels = sorted({a for aa,_ in projection_registry(schema) for a in aa}, key=len, reverse=True)
    for label in labels:
        table_question = re.sub(r'\b'+re.escape(label).replace(r'\ ',r'[\s_]+')+r'\b', ' ', table_question, flags=re.I)
    tables = mentioned_tables(table_question)
    if flag_request:
        tables.add('projectresources')
    intent.require_database_table_listing = bool(re.search(r'\btable\s+names?\b|\b(?:list|show)\s+(?:all\s+)?(?:database\s+)?tables\b', q))
    if intent.require_database_table_listing:
        return intent

    # Match the longest label at each span, preserving packed physical names.
    matches = []
    for aliases, column in projection_registry(schema):
        for alias in aliases:
            for m in re.finditer(r'\b' + re.escape(alias).replace(r'\ ', r'[\s_]+') + r'\b', q):
                matches.append((m.start(), m.end(), column))
    strict_tables = explicit_tables(question)
    tables.update(contextual_tables)
    kept = []
    def match_priority(match):
        start, end, column = match
        owners = {t for t, info in schema['tables'].items()
                  if any(c['column_name'] == column for c in info['columns'])}
        return (-(end-start), start, q[start:end] != column, not bool(owners & tables), column)
    for match in sorted(matches, key=match_priority):
        if not any(match[0] < other[1] and other[0] < match[1] for other in kept):
            kept.append(match)
    matches = sorted(kept)
    aggregate = bool(re.search(r'\b(count|number of|how many|sum|total|average|avg|minimum|maximum)\b', q))
    filter_start = re.search(r'\b(where|whose|having|with|for)\b', q)
    order_start = re.search(r'\b(order(?:ed)?|sort(?:ed)?|rank(?:ed)?)\s+by\b', q)
    full = bool(re.search(
        r'\ball\s+(?:(?:the|my|its|their)\s+)?(?:details|values|information|data|columns|rows?|records?)\b'
        r'|\b(?:entire|complete|full)\s+(?:data|table|rows?|records?|details|information)\b', q
    ))
    intent.require_full_row_wildcard = full and not aggregate
    # Character spans of filter values already read from the question
    # ("designation IC SCM Head"). A column name found inside a value ("IC")
    # is part of that value, not a request for another column or table.
    value_spans = []
    # A column label inside the stored looked-up value is not a requested field.
    if looked_up:
        span = _value_span(question, 0, looked_up)
        if span:
            value_spans.append(span)
    for start, end, column in matches:
        if any(span_start <= start and end <= span_end for span_start, span_end in value_spans):
            continue
        if column == 'projectmanager' and flag_request:
            continue
        if column == 'number' and re.match(r'\s+of\b', q[end:]):
            continue  # Counting language does not request a document number.
        choices = {t for t, info in schema['tables'].items() if any(c['column_name'] == column for c in info['columns'])}
        local = choices & tables
        owner = next(iter(local)) if len(local) == 1 else next(iter(choices)) if len(choices) == 1 else None
        if not owner:
            if len(choices) > 1:
                intent.contract_errors.append(f'Please specify which table owns {column}: ' + ', '.join(sorted(choices)) + '.')
            continue  # Never silently choose between same-named fields.
        # The question names a table, this label's column lives in another
        # table, and the label text is itself a stored value of a named table
        # ("project manager in projectresources" = designation 'Project
        # Manager'): it describes rows of the named table, not another
        # table's column, so it is left to value grounding.
        named_tables = set(contextual_tables) | set(strict_tables)
        if named_tables and owner not in named_tables and _is_stored_value_in(q[start:end], named_tables):
            continue
        direct = any(f['referenced_table']==owner for t in contextual_tables for f in schema['tables'][t].get('foreign_keys',[])) or any(f['referenced_table'] in contextual_tables for f in schema['tables'][owner].get('foreign_keys',[]))
        if contextual_tables and owner not in contextual_tables and (q[start:end] in {'key', 'id'} or (len(strict_tables)==1 and not direct)):
            scope = ', '.join(sorted(contextual_tables))
            intent.contract_errors.append(f'{scope} has no field named {column}. Specify the intended field in that table; an unrelated table will not be added.')
            continue
        intent.column_owners[column] = owner
        tail = q[end:]
        numeric = re.match(r'\s*(?:is\s+)?(>=|<=|!=|=|>|<|above|below|greater than|less than|at least|at most)\s*(-?\d+(?:\.\d+)?)', tail)
        if not numeric:
            numeric = re.match(r'\s*(is|equals)\s*(-?\d+(?:\.\d+)?)', tail)
        if not numeric:
            bare_number = re.match(r'\s+(-?\d+(?:\.\d+)?)(?=$|[.;,?!]|\s+(?:and|or)\b)', tail)
            if bare_number:
                numeric = (None, '=', bare_number[1])
        text = re.match(r'''\s*(?:=|is|equals)\s*['"]([^'"]+)['"]''', question[end:], re.I)
        info = next(c for c in schema['tables'][owner]['columns'] if c['column_name'] == column)
        text_operator = '='
        # Pattern verbs in any form after the field, optionally after
        # "is/are/that/which": "name starts with X", "name is starting with X",
        # "number that ends in 5", "description containing pump".
        from app.alpha_sql.schema_resolution import PATTERN_VERB, pattern_verb_kind
        pattern_filter = re.match(
            r"\s*(?:(?:is|are|that|which)\s+)?(?:" + PATTERN_VERB + r"|(?P<pattern_like>like))\s+(?P<rest>.+)",
            question[end:], re.I)
        if pattern_filter and 'TEXT' in info['data_type'].upper():
            raw = trim_scope(re.split(r'\s+(?:and|or|order by|sort by|limit)\b', pattern_filter['rest'], maxsplit=1, flags=re.I)[0].strip().rstrip('.;?!')).strip("\"'")
            kind = pattern_verb_kind(pattern_filter)
            value = (raw if pattern_filter['pattern_like'] else raw + '%' if kind == 'start'
                     else '%' + raw if kind == 'end' else '%' + raw + '%')
            text = (None, value)
            text_operator = 'LIKE'
        if not numeric and not text and 'TEXT' in info['data_type'].upper():
            explicit = re.match(r"\s*(?:is|equals|=)\s+(?:exactly\s+)?(.+)", question[end:], re.I)
            if explicit:
                raw = re.split(r"\s+(?:and|or|order by|sort by|group by|limit)\b", explicit[1], maxsplit=1, flags=re.I)[0].strip().rstrip('.;?!')
                if raw:
                    # User literals remain mandatory even when absent from the snapshot.
                    text = (None, trim_scope(raw))
            # In a filter clause, "name <value>" is an equality obligation
            # even when <value> is misspelled or absent. Do not require an exact
            # database hit before allowing the pre-MCTS resolver to see it.
            elif re.search(r'\b(?:where|whose|having|with|for)\s+(?:(?:the|my|its|their)\s+)?(?:column\s+)?$', q[:start]):
                raw = re.split(r'\s+(?:and|or|order by|sort by|group by|limit|from)\b',
                               question[end:], maxsplit=1, flags=re.I)[0].strip().rstrip('.;?!')
                if raw and not re.match(r'^(?:is|equals|contains|containing|starts|ends|like|order|sort|asc|desc|ascending|descending|of|in|from|column|columns)\b',raw,re.I):
                    text = (None, trim_scope(raw).strip("\"'"))
        if numeric:
            op = {'is': '=', 'equals': '=', 'above': '>', 'below': '<', 'greater than': '>', 'less than': '<', 'at least': '>=', 'at most': '<='}.get(numeric[1], numeric[1])
            intent.required_filters.append(FilterRequirement(f'{owner}.{column}', op, numeric[2], False))
        elif text:
            intent.required_filters.append(FilterRequirement(f'{owner}.{column}', text_operator, text[1], True))
            span = _value_span(question, end, text[1])
            if span:
                value_spans.append(span)
        elif order_start and start >= order_start.end():
            intent.order_by = f'{owner}.{column}'
            intent.order_direction = 'DESC' if re.search(r'\b(desc|descending|highest|largest)\b', q) else 'ASC'
        elif not aggregate and not full and (not filter_start or start < filter_start.start()):
            intent.required_output_columns.add(column)
            intent.requested_output_order.append(column)
        tables.add(owner)
        # Recognize unquoted categorical values only when actually present in
        # this column. Never translate familiar EPC statuses into Wrench values.
        if not numeric and not text:
            tail_value = re.sub(r'^\s*(?:is\s+|equals\s+|=\s*)?', '', question[end:], flags=re.I)
            info = next(c for c in schema['tables'][owner]['columns'] if c['column_name'] == column)
            if 'TEXT' in info['data_type'].upper() and tail_value:
                from app.database.connection import get_connection
                from app.database.schema_reader import quote_identifier as quote
                connection = get_connection()
                try:
                    values = connection.execute(f'SELECT DISTINCT {quote(column)} FROM {quote(owner)} WHERE {quote(column)} IS NOT NULL').fetchall()
                finally:
                    connection.close()
                candidates = [str(row[0]) for row in values if str(row[0]) and re.match(re.escape(str(row[0])) + r'(?=$|\s+(?:and|or|order|sort|with)\b|[.;,?!])', tail_value, re.I)]
                if candidates:
                    value = max(candidates, key=len)
                    intent.required_filters.append(FilterRequirement(f'{owner}.{column}', '=', value, True))
                    span = _value_span(question, end, value)
                    if span:
                        value_spans.append(span)
                    intent.required_output_columns.discard(column)
                    intent.requested_output_order = [c for c in intent.requested_output_order if c != column]
    if intent.require_full_row_wildcard:
        intent.required_full_row_tables = set(tables)
        if len(tables) == 1:
            intent.required_full_row_table = next(iter(tables))
    # A milestone is a WBS task flag, not an old project_milestones table.
    if not aggregate and re.search(r'\bmilestones?\b', q) and 'wbstaskdetails' in tables:
        intent.required_filters.append(FilterRequirement('wbstaskdetails.ismilestone', '=', '1', False))
    if not aggregate and flag_request:
        intent.required_filters.append(FilterRequirement('projectresources.isprojectmanager', '=', '1', False))
    limit = re.search(r'\b(?:top|first|last|limit)\s+(\d+)\b', q)
    column_count = re.search(r'\b(first|last)\s+(\d+)\s+(?:column|field)s?\b', q)
    if limit and not column_count:
        intent.limit = int(limit[1])
    if column_count:
        if len(tables) != 1:
            intent.contract_errors.append('Please specify the table whose first or last columns you want.')
        else:
            owner = next(iter(tables))
            ordered = [c['column_name'] for c in schema['tables'][owner]['columns']]
            count = int(column_count[2])
            selected = ordered[:count] if column_count[1] == 'first' else ordered[-count:] if count else []
            if not selected or count > len(ordered):
                intent.contract_errors.append(f'{owner} has {len(ordered)} columns; specify a valid column count.')
            intent.required_output_columns = set(selected)
            intent.requested_output_order = selected
            intent.notes.append("Return these columns in this exact schema order: " + ", ".join(selected))
            intent.column_owners.update({c: owner for c in selected})
            intent.require_full_row_wildcard = False
            intent.require_exact_direct_projection = True
    from app.alpha_sql.question_policy import field_clarifications
    intent.contract_errors.extend(field_clarifications(question, schema))
    # Explicit ranking is permitted even when its expression needs LLM parsing.
    from app.alpha_sql.entity_contract import EntityFilter, entity_catalog
    catalog = set(entity_catalog())
    intent.entity_filters = tuple(EntityFilter(f.value, *f.column.split('.', 1), operator=f.operator, canonical_value=f.value, grounding_status='grounded', explicit=True)
                                  for f in intent.required_filters
                                  if f.value_is_text and tuple(f.column.split('.', 1)) in catalog)
    from app.alpha_sql.wrench_runtime import (
        LookupValueAmbiguous, LookupValueNotFound, lookup_phrase, requested_text_patterns,
        resolve_lookup,
    )
    text_patterns = requested_text_patterns(question)
    if lookup_phrase(question) and not intent.required_filters:
        try:
            table, column, value = resolve_lookup(question)
        except LookupValueNotFound as error:
            phrase = lookup_phrase(question)
            if ('contain', phrase) in text_patterns:
                # "rows which contain X": a substring of stored text is a
                # valid request, not a misspelled value. The SQL decides the
                # field; LIKE '%X%' is checked against this requested pattern.
                pass
            else:
                # Not an exact stored value. Value retrieval and literal binding
                # (case/prefix/spelling rules) decide before MCTS; the error is
                # raised only if they cannot bind it (retrieval_snapshot). The
                # phrase is a value mention so retrieval actually searches it.
                intent.deferred_value_errors.append((phrase, str(error)))
                intent.entity_filters = tuple(intent.entity_filters) + (
                    EntityFilter(phrase, None, None, explicit=False),)
        except LookupValueAmbiguous as error:
            # The exact value is stored in several fields (e.g. a task name and
            # a document description). Each field is a valid reading: keep one
            # guessed value satisfied by any of them, and let candidates per
            # field reach human review instead of blocking the search.
            (first_table, first_column, first_value), *others = error.owners
            intent.entity_filters = (EntityFilter(
                error.raw, first_table, first_column, canonical_value=first_value,
                grounding_status='grounded', explicit=False,
                alternative_columns=tuple((t, c, v) for t, c, v in others)),)
            fields = ', '.join(f'{t}.{c}' for t, c, _ in error.owners)
            intent.notes.append(
                f'{error.raw!r} is stored in several fields ({fields}). Answer from ONE of '
                'these tables per SQL candidate; do not OR-join different tables to cover both.')
        except ValueError as error:
            intent.contract_errors.append(str(error))
        else:
            tables.add(table)
            intent.entity_filters = (EntityFilter(lookup_phrase(question), table, column,
                                                  canonical_value=value, grounding_status='grounded',
                                                  explicit=True),)
            column_type = next((c['data_type'] for c in schema['tables'].get(table, {}).get('columns', [])
                                if c['column_name'] == column), 'TEXT')
            intent.required_filters.append(FilterRequirement(
                f'{table}.{column}', '=', value, 'TEXT' in column_type.upper()))
            # "details/rows/records of <stored value>" with no named field asks
            # for that value's whole record, the same as "all details of".
            if not aggregate and not intent.required_output_columns:
                intent.require_full_row_wildcard = True
            if intent.require_full_row_wildcard:
                intent.required_full_row_tables = {table}
                intent.required_full_row_table = table
    # Unknown table labels become ownerless value mentions, so value retrieval
    # searches them; their deferred error is dropped only if they get bound.
    # One stretch of the question is one value: a label that lies inside an
    # already-read value ("inside A,B,C" cut at the comma -> "A") is part of
    # that value, not a second value to search for.
    nested = {label for label in unknown_table_labels
              if _inside_known_mention(question, label, [e.raw_text for e in intent.entity_filters])}
    if nested:
        intent.deferred_value_errors = [(phrase, message) for phrase, message in intent.deferred_value_errors
                                        if phrase not in nested]
    known_mentions = {e.raw_text.casefold() for e in intent.entity_filters}
    intent.entity_filters = tuple(intent.entity_filters) + tuple(
        EntityFilter(label, None, None, explicit=False)
        for label in unknown_table_labels
        if label.casefold() not in known_mentions and label not in nested
    )
    populate_structured_contract(intent)
    if intent.ordering is None and re.search(r'\b(highest|lowest|largest|smallest|top|bottom|sort|order|rank)\b', q):
        from app.alpha_sql.semantic_contract import OrderSpec
        intent.ordering = OrderSpec('', 'DESC' if re.search(r'\b(highest|largest|top)\b', q) else 'ASC', intent.limit)
    intent.required_endpoints = set(tables)
    try:
        intent.required_tables = minimum_fk_closure(tables, schema)
    except ValueError as error:
        intent.contract_errors.append(str(error))
        intent.required_tables = tables
    intent.allowed_tables = set(intent.required_tables) or None
    for requirement in intent.required_filters:
        child = requirement.column.split('.')[0]
        output_tables = {intent.column_owners.get(c) for c in intent.required_output_columns} | set(intent.required_full_row_tables)
        for fk in schema['tables'].get(child, {}).get('foreign_keys', []):
            if fk['referenced_table'] in output_tables:
                intent.notes.append(f"Preserve the direct relationship {child}.{fk['from_column']} = {fk['referenced_table']}.{fk['referenced_column']}. A shared project does not identify the requested record.")

    if aggregate and 'milestone' in q:
        intent.notes.append('Count milestones using ismilestone = 1 inside that count only. Preserve zero counts for each project.')
    if 'project manager' in q:
        intent.notes.append('Marked as project manager means projectresources.isprojectmanager = 1, not designation.')
    return intent


def build_prompt(state, action):
    from app.alpha_sql.action_executor import (
        build_guidance_notes_prompt,
        build_reasoning_path_prompt,
        get_state_semantic_contract,
        get_value_retrieval_context,
    )
    from app.alpha_sql.actions import ActionType
    from app.alpha_sql.prompts import get_action_prompt
    from app.alpha_sql.rollout_memory import get_previous_rollouts_prompt
    retrieval_context = get_value_retrieval_context(state)
    # Earlier rollouts and recovery/diversity guidance reach the SQL writer.
    context_blocks = [build_guidance_notes_prompt(state)]
    if action == ActionType.SQL_GENERATION:
        context_blocks.append(get_previous_rollouts_prompt())
    extra_context = ''.join(f'{block}\n\n' for block in context_blocks if block)
    return f'''ORIGINAL USER QUESTION:
{state.question}

A1 REPHRASED QUESTION:
{state.rephrased_question or 'Not used on this path.'}

{build_reasoning_path_prompt(state, include_outputs=False)}

DATABASE SCHEMA:
{state.database_schema}

QUESTION INTENT CONSTRAINTS:
{get_state_semantic_contract(state).to_prompt()}

A2 SELECTED SCHEMA:
{state.selected_schema or 'Use the live schema.'}
RETRIEVED DATABASE VALUES:
{retrieval_context}
A3 REQUIRED FILTERS:
{state.identified_values or 'None identified.'}
A4 REQUIRED OPERATIONS:
{state.identified_functions or 'None identified.'}
CURRENT SQL:
{state.current_sql() or 'None'}
EXECUTION FEEDBACK:
{state.execution_error or (state.execution_result or {}).get('semantic_warnings') or 'None'}

{extra_context}CURRENT ACTION: {action.value}
{get_action_prompt(action)}
Preserve all user conditions, output fields, grouping, ordering and limits.
Never add unrequested filters, ordering or limits. Preserve the required filter
values in QUESTION INTENT CONSTRAINTS, including any pre-MCTS case/spelling
resolution. An unresolved literal remains mandatory even if it has no matches.
Do not replace it with an arbitrary retrieval suggestion. If clarification is
required, do not silently select one of the alternatives.
For column-count requests, select the requested columns without imposing a row limit.
Do not change user intent to make a query succeed.
Use only SELECT/WITH SQL. No writes, placeholders, or multiple statements.
'''


def validate(sql, question, identified_values, intent):
    from app.alpha_sql import semantic_validator as sv
    from app.alpha_sql.structural_validator import validate_structure
    errors = list(intent.contract_errors)
    errors += sv.validate_select_clause(sql)
    errors += sv.validate_required_filters(sql, identified_values, intent.required_filters)
    errors += sv.validate_tautological_column_comparisons(sql)
    errors += validate_structure(sql, intent)
    import sqlglot
    from sqlglot import exp
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError as error:
        return sv.SQLSemanticValidationResult(is_valid=False, errors=[str(error)], warnings=[], quality_score=0.0)
    errors += _contradictory_equalities(tree)
    ctes = {c.alias_or_name.casefold() for c in tree.find_all(exp.CTE)}
    actual = {t.name.casefold() for t in tree.find_all(exp.Table)} - ctes
    missing = intent.required_endpoints - actual
    if missing:
        errors.append('Missing requested Wrench table(s): ' + ', '.join(sorted(missing)))
    if intent.require_full_row_wildcard and not sv.selects_required_wildcards(sql, intent.required_full_row_tables or actual):
        errors.append('Return complete rows for each requested table.')
    if intent.require_database_table_listing:
        if not re.search(r'\bsqlite_(?:master|schema)\b', sql, re.I) or not re.search(r"type\s*=\s*'table'", sql, re.I) or not re.search(r"name\s+NOT\s+LIKE\s+'sqlite_%'", sql, re.I):
            errors.append('List user tables from SQLite metadata and exclude sqlite_% internal tables.')
    q = question.casefold()
    from app.alpha_sql.structural_validator import SQLStructure
    structure = SQLStructure(sql)
    # "Entire row" asks for all COLUMNS. It forbids a WHERE only when the
    # question names no value at all (no filter, entity, lookup or pattern).
    from app.alpha_sql.wrench_runtime import lookup_phrase, requested_text_patterns
    names_a_value = bool(intent.required_filters or intent.entity_filters
                         or lookup_phrase(question) or requested_text_patterns(question))
    if intent.require_full_row_wildcard and not names_a_value:
        if any(scope.expression.args.get('where') or scope.expression.args.get('having') for scope in structure.scopes):
            errors.append('An unfiltered all-records request must not acquire an unrequested row filter.')
    if re.search(r'\b(?:first|last)\s+\d+\s+(?:column|field)s?\b', q) and intent.requested_output_order:
        root = structure.scopes[-1]
        actual_order = [structure.origins(p, root) for p in root.expression.selects]
        expected_order = [{(intent.column_owners[c], c)} for c in intent.requested_output_order]
        if actual_order != expected_order:
            errors.append('Preserve schema column order: ' + ', '.join(intent.requested_output_order))
    # Do not award a count/summary request to a query that merely lists rows.
    for pattern, function in [(r'\b(count|number of|how many)\b', exp.Count),
                              (r'\b(average|avg)\b', exp.Avg),
                              (r'\bsum\b', exp.Sum)]:
        if re.search(pattern, q) and not any(tree.find_all(function)):
            errors.append(f'The question requires {function.__name__.upper()} aggregation.')
    if intent.order_by:
        from app.alpha_sql.structural_validator import SQLStructure
        structure = SQLStructure(sql)
        order = tree.args.get('order')
        owner, column = intent.order_by.split('.', 1)
        if not order or not any((owner, column) in structure.origins(item.this, structure.scopes[-1])
                                and bool(item.args.get('desc')) == (intent.order_direction == 'DESC')
                                for item in order.expressions):
            errors.append(f'The final query must order by {intent.order_by} {intent.order_direction}.')
    if intent.limit is not None:
        limit = tree.args.get('limit')
        if limit is None or str(limit.expression) != str(intent.limit):
            errors.append(f'The final query must use LIMIT {intent.limit}.')
    from app.alpha_sql.wrench_runtime import validate_wrench_meaning
    errors += validate_wrench_meaning(sql, question, intent)
    errors = list(dict.fromkeys(errors))
    if errors:
        return sv.SQLSemanticValidationResult(is_valid=False, errors=errors, warnings=[], quality_score=0.0)
    score, warnings = quality_score(sql, question, intent)
    # Values a parser only guessed (not quoted, not "field = value") cost
    # score when the SQL ignores them, instead of rejecting the SQL outright.
    unconfirmed = sv.unconfirmed_entity_warnings(sql, getattr(intent, 'entity_filters', ()))
    if unconfirmed:
        score -= min(UNCONFIRMED_VALUE_PENALTY * len(unconfirmed), UNCONFIRMED_VALUE_MAX)
        warnings = warnings + unconfirmed
    # One value OR-ed across columns of different tables mixes two readings
    # ("task named X" or "document described as X") into one answer.
    split = _value_split_across_tables(sql)
    if split:
        score -= VALUE_SPLIT_PENALTY
        warnings = warnings + split
    if unconfirmed or split:
        score = round(min(max(score, VALID_SQL_MIN_SCORE), 1.0), 6)
    return sv.SQLSemanticValidationResult(is_valid=True, errors=[], warnings=warnings, quality_score=score)


# SemanticScore soft penalties (notes 9.1). Hard errors already scored 0.0.
EXTRA_COLUMN_PENALTY, EXTRA_COLUMN_MAX = 0.12, 0.36
EXTRA_DERIVED_PENALTY, EXTRA_DERIVED_MAX = 0.12, 0.36
UNREQUESTED_ORDER_PENALTY = 0.12
UNGROUPED_FIELD_PENALTY, UNGROUPED_FIELD_MAX = 0.05, 0.15
DUPLICATE_GROUP_PENALTY, DUPLICATE_GROUP_MAX = 0.02, 0.15
# Penalties can total 1.14. A valid SQL never drops to 0.0, which the reward
# treats as invalid; only hard errors score 0.0.
VALID_SQL_MIN_SCORE = 0.10
# A value guessed from loose wording that the SQL does not use (or that could
# not be confirmed in the database). Soft: the candidate stays valid.
UNCONFIRMED_VALUE_PENALTY, UNCONFIRMED_VALUE_MAX = 0.25, 0.50
# The same literal OR-ed across columns of different tables.
VALUE_SPLIT_PENALTY = 0.25


def _value_split_across_tables(sql):
    """Warnings for a literal compared, inside one OR, with columns of 2+ tables."""
    import sqlglot
    from sqlglot import exp
    from app.alpha_sql.action_executor import _extract_base_table_aliases
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError:
        return []
    aliases = {str(k).casefold(): str(v).casefold() for k, v in _extract_base_table_aliases(sql).items()}
    warnings = []
    for or_node in tree.find_all(exp.Or):
        if isinstance(or_node.parent, exp.Or):
            continue  # Only the outermost OR of a chain.
        tables_by_value = {}
        for eq in or_node.find_all(exp.EQ):
            column, literal = eq.this, eq.expression
            if isinstance(column, exp.Literal) and isinstance(literal, exp.Column):
                column, literal = literal, column
            if not (isinstance(column, exp.Column) and isinstance(literal, exp.Literal) and literal.is_string):
                continue
            if column.table:
                table = aliases.get(column.table.casefold(), column.table.casefold())
                tables_by_value.setdefault(literal.this.casefold(), set()).add(table)
        for value, tables in tables_by_value.items():
            if len(tables) > 1:
                warnings.append(
                    f'The value {value!r} is OR-ed across tables ({", ".join(sorted(tables))}); '
                    'this mixes two readings. Answer from one table per candidate.')
    return warnings
ORDER_WORDS = r'\b(order(?:ed)?|sort(?:ed)?|rank(?:ed|ing)?|highest|lowest|largest|smallest|top|bottom|latest|earliest|newest|oldest|most|least)\b'


def quality_score(sql, question, intent):
    """Start at 1.0 and deduct the soft quality penalties from notes 9.1."""
    from app.alpha_sql import semantic_validator as sv
    score, warnings = 1.0, []
    requested = {c.casefold() for c in intent.required_output_columns}
    # Output checks apply only when the user named the fields they want.
    if requested and not intent.require_full_row_wildcard:
        allowed = set(requested)
        if not intent.require_exact_direct_projection:
            allowed |= {f.column.split('.')[-1].casefold() for f in intent.required_filters}
        extra = [c for c in sv.extract_simple_selected_columns(sql) if c != '*' and c not in allowed]
        if extra:
            score -= min(EXTRA_COLUMN_PENALTY * len(extra), EXTRA_COLUMN_MAX)
            warnings.append('The query selects unrequested column(s): ' + ', '.join(extra) + '.')
        derived = [a for a in sv.extract_derived_selected_output_aliases(sql) if a not in requested]
        if derived:
            score -= min(EXTRA_DERIVED_PENALTY * len(derived), EXTRA_DERIVED_MAX)
            warnings.append('The query exposes unrequested calculated output(s): ' + ', '.join(derived) + '.')

    ordering_requested = (intent.order_by or intent.ordering is not None or intent.limit is not None
                          or re.search(ORDER_WORDS, question.casefold()))
    if not ordering_requested and sv.extract_order_by_clause(sql).strip():
        score -= UNREQUESTED_ORDER_PENALTY
        warnings.append('The query adds ORDER BY even though the user did not request sorting.')

    select_expressions = sv.split_select_expressions(sv.extract_select_clause(sql))
    group_expressions = [sv.normalize_select_expression(e) for e in sv.split_select_expressions(sv.extract_group_by_clause(sql))]
    has_aggregate = any(re.search(r'\b(?:count|sum|avg|min|max|group_concat|total)\s*\(', e, re.I) for e in select_expressions)
    if has_aggregate and group_expressions:
        duplicates = len(group_expressions) - len(set(group_expressions))
        if duplicates:
            score -= min(DUPLICATE_GROUP_PENALTY * duplicates, DUPLICATE_GROUP_MAX)
            warnings.append('The GROUP BY clause repeats an expression that is already grouped.')
        grouped = set(group_expressions) | {sv.strip_table_qualifier(e) for e in group_expressions}
        ungrouped = set()
        for expression in select_expressions:
            column = re.sub(r'^distinct\s+', '', sv.normalize_select_expression(expression)).strip()
            if re.fullmatch(r'(?:[a-z_][a-z0-9_]*\.)?[a-z_][a-z0-9_]*', column) and column not in grouped \
                    and sv.strip_table_qualifier(column) not in grouped:
                ungrouped.add(sv.strip_table_qualifier(column))
        if ungrouped:
            score -= min(UNGROUPED_FIELD_PENALTY * len(ungrouped), UNGROUPED_FIELD_MAX)
            warnings.append('The aggregate query selects raw field(s) without grouping them: ' + ', '.join(sorted(ungrouped)) + '.')

    return round(min(max(score, VALID_SQL_MIN_SCORE), 1.0), 6), warnings

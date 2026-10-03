"""Wrench value binding and semantic checks; never generates SQL or answers."""
from functools import lru_cache
import re
import sqlglot
from sqlglot import exp
from app.database.connection import get_connection


from app.database.version import database_version


def normalize(text):
    return ' '.join(text.casefold().replace('’', "'").replace('‑', '-').split()).rstrip('.?!')


def literal(value):
    return "'" + value.replace("'", "''") + "'"


# "<request> [all/the] [entire/complete] rows|records|details <connector> X":
# X is the value to look up, whatever characters it starts with ("132kv-...").
# The request verb is any "<word> me" ("show me", a typo like "shhow me",
# "tell me") or a bare listing verb; the connector is a preposition ("of",
# "inside") or a containment clause ("which contains", "containing").
_LOOKUP_REQUEST = re.compile(
    r'(?:(?:please|kindly)\s+)?(?:(?:can|could|would)\s+you\s+)?'
    r'(?:[a-z]+\s+me|give|show|list|display|find|get|fetch|search)\s+'
    r'(?:(?:all|the|every|each|any)\s+)*'
    r'(?:(?:entire|complete|full|whole)\s+)?'
    r'(?:details|values|information|info|data|records?|rows?|entries|entry)\s+'
    r'(?:(?:which|that)\s+(?:contains?|includes?|mentions?|match(?:es)?)'
    r'|containing|including|mentioning|matching'
    r'|of|for|inside|in|within|about|on|related to)\s+'
    r'(.+?)[.?!]?',
    re.I,
)


def _strip_value_noun(text):
    """'the value X' / 'code X' -> 'X': the noun describes X, it is not part of it."""
    return re.sub(r'^(?:the\s+)?(?:value|text|code|string|number)\s+(?=\S)', '', text, flags=re.I).strip("'\"")


def lookup_phrase(question):
    m = _LOOKUP_REQUEST.fullmatch(question.strip())
    if not m:
        return None
    from app.alpha_sql.schema_resolution import resolve_table_label, trim_scope
    # Scope phrases ("inside my database", "in the X table") are not the value,
    # and neither is a describing noun ("contains the value X").
    raw = trim_scope(m[1].strip().rstrip('.?!')).strip().strip("'\"")
    raw = _strip_value_noun(raw)
    if not raw or re.match(r"(?:(?:the|my)\s+)?table\b", raw, re.I):
        return None
    from app.database.project_profile import mentioned_tables
    # A table name, including a misspelled one, asks for the table, not a value.
    if (mentioned_tables(raw) or resolve_table_label(raw) is not None
            or re.search(r'\b(where|with|and|above|below)\b|[<>=]', raw, re.I)):
        return None
    return raw


@lru_cache(maxsize=8)
def _text_values(version):
    from app.database.schema_reader import read_database_schema, quote_identifier
    schema = read_database_schema()
    values = []
    connection = get_connection()
    try:
        for table, info in schema['tables'].items():
            for col in info['columns']:
                if 'TEXT' not in col['data_type'].upper():
                    continue
                column = col['column_name']
                rows = connection.execute(f'SELECT DISTINCT {quote_identifier(column)} FROM {quote_identifier(table)} WHERE {quote_identifier(column)} IS NOT NULL')
                values.extend((table, column, str(row[0])) for row in rows)
    finally:
        connection.close()
    return tuple(values)


_NUMBER = re.compile(r'[+-]?\d+(?:\.\d+)?')
_NUMERIC_TYPE = re.compile(r'INT|REAL|NUM|FLOAT|DOUBLE|DEC', re.I)


@lru_cache(maxsize=64)
def _numeric_matches(version, raw):
    """(table, column, raw) for each numeric column holding exactly this number.

    _text_values covers TEXT columns only, so a number such as a document key
    ("108271") was never found by the exact lookup. Numbers are compared as
    numbers, so 108271 also matches a REAL 108271.0; non-numbers never match.
    """
    if not _NUMBER.fullmatch(raw):
        return ()
    from app.database.schema_reader import read_database_schema, quote_identifier
    number = float(raw) if '.' in raw else int(raw)
    found = []
    connection = get_connection()
    try:
        for table, info in read_database_schema()['tables'].items():
            for col in info['columns']:
                if not _NUMERIC_TYPE.search(col['data_type']):
                    continue
                column = col['column_name']
                hit = connection.execute(
                    f'SELECT 1 FROM {quote_identifier(table)} WHERE {quote_identifier(column)} = ? LIMIT 1',
                    (number,)).fetchone()
                if hit:
                    found.append((table, column, raw))
    finally:
        connection.close()
    return tuple(found)


class LookupValueNotFound(ValueError):
    """The lookup phrase is not an exact stored value.

    Not final at parse time: value retrieval and literal binding may still
    resolve it (case, prefix or spelling) before MCTS.
    """


def resolve_lookup(question):
    raw = lookup_phrase(question)
    if raw is None:
        return None
    matches = [(t, c, v) for t, c, v in _text_values(database_version()) if normalize(v) == normalize(raw)]
    # A number can be stored in INTEGER/REAL columns too (keys, quantities).
    matches += list(_numeric_matches(database_version(), raw.strip()))
    if not matches:
        from difflib import SequenceMatcher
        suggestions = sorted({v for _, _, v in _text_values(database_version()) if SequenceMatcher(None, normalize(raw), normalize(v)).ratio() >= .85})[:3]
        hint = (' Possible spelling matches (please confirm): ' + ', '.join(suggestions)) if suggestions else ''
        raise LookupValueNotFound(f'No exact match for "{raw}" was found in the current database. Check the spelling or specify the table and field; unrelated similar values were not substituted.' + hint)
    by_field = {}
    for table, column, value in matches:
        by_field.setdefault((table, column), value)
    if len(by_field) != 1:
        raise LookupValueAmbiguous(raw, tuple((t, c, v) for (t, c), v in sorted(by_field.items())))
    (table, column), value = next(iter(by_field.items()))
    return table, column, value


class LookupValueAmbiguous(ValueError):
    """The exact lookup value is stored in several fields.

    Not an error by itself: each field is a valid reading, so candidates per
    field go to human review instead of the search being blocked.
    """

    def __init__(self, raw, owners):
        self.raw = raw
        self.owners = owners
        fields = ', '.join(f'{t}.{c}' for t, c, _ in owners)
        super().__init__(f'"{raw}" matches multiple fields ({fields}). Specify which table and field you want.')


def _output_aggregates(structure):
    """Follow projected expressions through CTEs and scalar subqueries.

    A count in an unused CTE or WHERE subquery is not evidence that the
    requested count was returned to the user.
    """
    from sqlglot.optimizer.scope import Scope
    seen = set()
    def visit(node, scope):
        key = (id(node), id(scope))
        if key in seen:
            return
        seen.add(key)
        if isinstance(node, (exp.Count, exp.Sum)):
            yield node, scope
            return
        if isinstance(node, exp.Column):
            for alias, (_, source) in scope.selected_sources.items():
                if node.table and alias != node.table:
                    continue
                if isinstance(source, Scope):
                    for projection in source.expression.selects:
                        if projection.alias_or_name == node.name:
                            value = projection.this if isinstance(projection, exp.Alias) else projection
                            yield from visit(value, source)
            return
        if isinstance(node, exp.Subquery):
            child = structure.by_expression.get(id(node.this))
            if child:
                for projection in child.expression.selects:
                    yield from visit(projection, child)
            return
        for child in node.iter_expressions():
            yield from visit(child, scope)
    root = structure.scopes[-1]
    for projection in root.expression.selects:
        yield from visit(projection, root)


def _conditional_predicates(aggregate, scope, structure):
    from app.alpha_sql.structural_validator import mandatory_atoms
    case = aggregate.this
    if not isinstance(case, exp.Case) or case.this is not None or len(case.args.get('ifs', [])) != 1:
        return []
    branch = case.args['ifs'][0]
    default = case.args.get('default')
    if isinstance(aggregate, exp.Count):
        if default is not None and not isinstance(default, exp.Null):
            return []  # COUNT(CASE ... ELSE 0) counts every row.
        if isinstance(branch.args.get('true'), exp.Null):
            return []
    elif branch.args.get('true').sql() != '1' or default is None or default.sql() != '0':
        return []
    result = []
    for atom in mandatory_atoms(branch.this):
        if isinstance(atom, exp.EQ) and isinstance(atom.left, exp.Column) and isinstance(atom.right, exp.Literal):
            result.extend((t,c,'=',atom.right.this) for t,c in structure.origins(atom.left,scope))
    return result


def validate_wrench_meaning(sql, question, intent):
    from app.alpha_sql.structural_validator import SQLStructure
    errors = []
    structure = SQLStructure(sql)
    if not structure.scopes:
        return errors
    root = structure.scopes[-1]
    tree = root.expression
    q = normalize(question)
    aggregate_request = bool(re.search(r'\b(count|number of|how many|total)\b', q))
    if aggregate_request:
        # These are schema/business meanings, not question templates. No SQL
        # shape is prescribed: CTEs, scalar counts and conditional counts work.
        scoped = []
        if re.search(r'\bmilestones?\b', q):
            scoped.append(('wbstaskdetails', 'ismilestone', '=', '1'))
        if re.search(r'(?:marked|flagged|designated) as (?:a )?project managers?|project.manager.flag', q):
            scoped.append(('projectresources', 'isprojectmanager', '=', '1'))
        if re.search(r'approved documents?|documents? (?:that are |is |are )?approved', q):
            scoped.append(('documenttaskdetails','status','=','Approved'))
        if re.search(r'pending(?:-| )for(?:-| )approval', q) and 'document' in q:
            scoped.append(('documenttaskdetails','status','=','Pending for Approval'))
        evidence = list(_output_aggregates(structure))
        if re.search(r'\b(count|number of|how many)\b', q) and not evidence:
            errors.append('Return the requested count, not an unused aggregate or constant placeholder.')
        for aggregate, scope in evidence:
            detail_sources = {t.name for _,t in scope.selected_sources.values() if isinstance(t,exp.Table)} & {'documenttaskdetails','wbstaskdetails','projectresources'}
            if isinstance(aggregate,exp.Count) and isinstance(aggregate.this,exp.Star) and len(detail_sources)>1:
                errors.append('COUNT(*) across sibling detail tables multiplies rows; count each requested source at its own grain.')
        for predicate in scoped:
            valid = False
            for aggregate, scope in evidence:
                sources = {t.name for t in scope.expression.find_all(exp.Table)}
                predicates = structure.guaranteed_predicates(scope) + _conditional_predicates(aggregate, scope, structure)
                if predicate[0] in sources and predicate in predicates:
                    valid = True
            if not valid:
                errors.append('A returned count must apply its own filter: ' + '.'.join(predicate[:2]) + ' = ' + predicate[3])
        all_projects = bool(re.search(r'\b(?:each|every|all) projects?\b|\bper project\b',q))
        explicit_restriction = bool(re.search(r'\b(?:at least|only|having|that have|with at least|more than|fewer than)\b',q))
        if all_projects and not explicit_restriction:
            child_tables = {'documenttaskdetails','wbstaskdetails','projectresources'}
            where = tree.args.get('where')
            if where and (any(t in child_tables for t, _ in structure.origins(where, root)) or any(t.name in child_tables for t in where.find_all(exp.Table))):
                errors.append('Do not exclude projects through child-record filters when counting for each project.')
            for join in tree.args.get('joins',[]):
                source = root.selected_sources.get(join.this.alias_or_name, (None,None))[1]
                tables = {source.name} if isinstance(source,exp.Table) else {t.name for t in source.expression.find_all(exp.Table)} if source else set()
                if tables & child_tables and join.side.upper() != 'LEFT':
                    errors.append('Preserve zero-count projects when joining their detail records or grouped counts.')
            from_clause = tree.args.get('from_')
            if from_clause and isinstance(from_clause.this,exp.Table) and from_clause.this.name in child_tables:
                errors.append('A detail-table root can omit projects with no records; preserve all requested projects.')
    raw = lookup_phrase(question)
    if raw and not intent.required_filters:
        try:
            table,column,value = resolve_lookup(question)
        except LookupValueAmbiguous:
            pass  # One value in several fields: checked per candidate as an entity.
        except LookupValueNotFound:
            # Settled before MCTS: literal binding resolved it (case/prefix/
            # spelling), or it is already a contract error. Re-raising it per
            # candidate would reject SQL that uses the bound value.
            pass
        except ValueError as error:
            errors.append(str(error))
        else:
            if (table,column,'=',value) not in structure.guaranteed_predicates(root):
                errors.append('Preserve the requested entity and its resolved field; never replace it with a retrieval suggestion.')
    return errors


# Pattern requests in natural language, any verb form: "end with 5",
# "ending in 5", "ends with 5", "starting with VE", "that contain pump".
from app.alpha_sql.schema_resolution import PATTERN_VERB, pattern_verb_kind

_PATTERN_REQUEST = re.compile(
    r"\b" + PATTERN_VERB
    + r"\s+['\"]?(?P<text>[^'\",;?!]+?)['\"]?(?=\s*(?:$|[,;?!.]|\s+(?:and|or|order|sort|group|limit)\b))",
    re.I,
)


def requested_text_patterns(question):
    """Return (kind, text) for each pattern match the question asks for."""
    from app.alpha_sql.schema_resolution import trim_scope
    found = []
    for match in _PATTERN_REQUEST.finditer(question):
        kind = pattern_verb_kind(match)
        # "contains X inside database": the scope phrase is not part of X.
        text = _strip_value_noun(trim_scope(match.group("text")).strip().strip("'\""))
        if text:
            found.append((kind, text))
    return found


def _like_shape(pattern):
    """('start'|'end'|'contain'|None, core text) for a SQL LIKE pattern."""
    leading, trailing = pattern.startswith("%"), pattern.endswith("%")
    core = pattern.strip("%")
    if "%" in core or "_" in core:
        return None, core
    if leading and trailing:
        return "contain", core
    if trailing:
        return "start", core
    if leading:
        return "end", core
    return None, core


def like_matches_request(pattern, question):
    """
    True when a LIKE pattern is what the question asked for: the right shape
    (starts / ends / contains) around the same text. "end with 5" accepts
    LIKE '%5' but not LIKE '5%'. An explicit "like" or "substring" in the
    question leaves the exact pattern to the SQL.
    """
    if re.search(r"\b(?:like|substring|pattern|wildcard)\b", question, re.I):
        return True
    kind, core = _like_shape(pattern)
    for requested_kind, text in requested_text_patterns(question):
        if requested_kind == kind and normalize(text) == normalize(core):
            return True
    return False


PATTERN_LABELS = {"start": "starts with", "end": "ends with", "contain": "contains"}


def validate_grounding(state, sql):
    """User literals are authoritative, including legitimate no-match filters."""
    from app.alpha_sql.structural_validator import SQLStructure
    try:
        structure = SQLStructure(sql)
    except Exception:
        return ['Cannot validate literals in unparseable SQL.']
    q = normalize(state.question).replace('-', ' ')
    errors = []
    for scope in structure.scopes:
        for node in scope.expression.find_all(exp.EQ, exp.Like, exp.In):
            if node.find_ancestor(exp.Select) is not scope.expression:
                continue
            column = node.this
            if not structure.origins(column, scope):
                continue
            vals = node.expressions if isinstance(node, exp.In) else [node.expression]
            for value in vals:
                if not isinstance(value, exp.Literal) or not value.is_string:
                    continue
                v = normalize(value.this).replace('-', ' ')
                if isinstance(node, exp.Like):
                    snapshot = getattr(state, 'retrieval_snapshot', None)
                    if any(r.status == 'prefix' and r.operator == 'LIKE' and r.value == value.this
                           and tuple(r.column.split('.', 1)) in structure.origins(column, scope)
                           for r in getattr(snapshot, 'resolutions', ())):
                        continue
                    if not like_matches_request(value.this, state.question):
                        requested = requested_text_patterns(state.question)
                        if requested:
                            wanted = ", ".join(f"{PATTERN_LABELS[kind]} {text!r}" for kind, text in requested)
                            errors.append(f'LIKE {value.this!r} does not match the requested pattern ({wanted}).')
                        else:
                            errors.append('Substring matching was not requested; preserve the exact user value.')
                    v = v.strip('%_')
                # Text copied from the question counts as the user's value,
                # unless it starts with focus/possessive words ("only its
                # project manager"): those are grammar around a value.
                from app.alpha_sql.entity_contract import _LEADING_FILLER
                if _LEADING_FILLER.match(value.this.strip()):
                    errors.append(
                        f'Literal {value.this!r} includes surrounding words; use only the value itself.'
                    )
                    continue
                if v and re.search(r'(?<!\w)' + re.escape(v) + r'(?!\w)', q):
                    continue
                origins = structure.origins(column, scope)
                # Only the column-specific resolution frozen before MCTS can
                # authorize a spelling correction absent from the raw question.
                snapshot = getattr(state, 'retrieval_snapshot', None)
                if isinstance(node, exp.EQ) and any(
                    r.status in ('case', 'spelling') and r.value.casefold() == value.this.casefold()
                    and tuple(r.column.split('.', 1)) in origins
                    for r in getattr(snapshot, 'resolutions', ())
                ):
                    continue
                # A prefix with exactly one stored completion: "= completion"
                # returns the same rows as the resolved LIKE 'prefix%'.
                if isinstance(node, exp.EQ) and any(
                    r.status == 'prefix' and len({a.casefold() for a in r.alternatives}) == 1
                    and r.alternatives[0].casefold() == value.this.casefold()
                    and tuple(r.column.split('.', 1)) in origins
                    for r in getattr(snapshot, 'resolutions', ())
                ):
                    continue
                if value.this in ('0','1','-1') and origins & {('wbstaskdetails','ismilestone'),('projectresources','isprojectmanager')}:
                    continue
                errors.append(f'Literal {value.this!r} for {column.sql()} was not requested. Do not replace the user value with an unrelated retrieval suggestion.')
    return errors

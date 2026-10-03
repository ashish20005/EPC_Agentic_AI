"""Resolve field labels in grammatical positions without rewriting user values."""
import re
from rapidfuzz.distance import DamerauLevenshtein
from app.database.project_profile import projection_registry, TABLE_ALIASES
from app.alpha_sql.schema_spelling import normalize_projection



def _compact_table_label(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def resolve_table_label(label, schema=None):
    """Resolve a table label or a conservative typo from live table metadata."""
    from rapidfuzz.distance import DamerauLevenshtein

    aliases = {table: {table, *names} for table, names in TABLE_ALIASES.items()}
    if schema is not None:
        for table in schema.get("tables", {}):
            aliases.setdefault(table, {table})
            aliases[table].add(table)

    compact = _compact_table_label(label)
    if not compact:
        return None

    exact = {table for table, names in aliases.items()
             if any(compact == _compact_table_label(name) for name in names)}
    if len(exact) == 1:
        return next(iter(exact))
    if exact:
        return None

    if len(compact) < 7:
        return None
    ranked = []
    for table, names in aliases.items():
        best = 0.0
        for name in names:
            target = _compact_table_label(name)
            distance = DamerauLevenshtein.distance(compact, target)
            allowed_distance = 1 if max(len(compact), len(target)) < 12 else 2
            similarity = 1.0 - distance / max(len(compact), len(target), 1)
            if distance <= allowed_distance and similarity >= 0.87:
                best = max(best, similarity)
        if best:
            ranked.append((best, table))

    ranked.sort(reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.06):
        return None
    return ranked[0][1]


_TABLE_REFERENCE_CUE = re.compile(
    r"\b(?P<prefix>(?:table\s+|for\s+(?:(?:the|my)\s+)?table\s+|"
    r"(?:from|inside|within|in)\s+(?:(?:the|my)\s+)?(?:table\s+)?))"
    r"(?P<label>[A-Za-z][A-Za-z0-9_]*(?:[ \t]+[A-Za-z][A-Za-z0-9_]*){0,3}?)"
    # A relative clause ("in documenttaskdetails that end with 5") ends the
    # table label; it describes rows of the table, it is not part of its name.
    r"(?=\s+(?:table|where|with|whose|having|and|or|inside|from|in|database|including|that|which|who)\b|[?.!,;]|$)",
    re.I,
)


def unresolved_table_references(question, schema=None):
    """Return explicit table labels that cannot be safely mapped to the schema."""
    unresolved = []
    for match in _TABLE_REFERENCE_CUE.finditer(question):
        raw = re.sub(r"\s+table\s*$", "", match.group("label").strip(), flags=re.I)
        if (raw.casefold() in {"name", "names", "table", "tables", "database", "db"}
                or re.match(r"^(?:where|with|whose|having|and|or|order|group)\b", raw, re.I)
                # "from the above table": a back-reference, not a table name.
                or is_referential_label(raw)):
            continue
        if resolve_table_label(raw, schema) is None and not _starts_with_table(raw, schema):
            unresolved.append(raw)
    return tuple(dict.fromkeys(unresolved))


def _starts_with_table(label, schema=None):
    """True when the label's leading words name a table ("projects having ...")."""
    words = label.split()
    return any(
        resolve_table_label(" ".join(words[:count]), schema) is not None
        for count in range(1, len(words))
    )


def normalize_table_references(question, schema=None):
    """Correct only table labels in explicit table-reference grammar."""
    changes = []
    normalized = question
    for match in reversed(list(_TABLE_REFERENCE_CUE.finditer(question))):
        raw = match.group("label").strip()
        table = resolve_table_label(raw, schema)
        if not table:
            continue
        # Preserve known aliases as the user wrote them; rewrite only a typo.
        known_alias = any(
            _compact_table_label(raw) == _compact_table_label(alias)
            for alias in {table, *TABLE_ALIASES.get(table, ())}
        )
        if known_alias:
            continue
        start, end = match.span("label")
        normalized = normalized[:start] + table + normalized[end:]
        changes.append(f"Interpreted table label {raw!r} as {table!r}.")
    changes.reverse()

    # Table names outside the explicit grammar above: typos anywhere in the
    # question ("values of wbtaskdetails") and names glued to another word.
    token_changes = []
    for start, end, table, replacement in reversed(find_table_tokens(normalized, schema)):
        raw = normalized[start:end]
        normalized = normalized[:start] + replacement + normalized[end:]
        token_changes.append(f"Interpreted {raw!r} as table {table!r}.")
    return normalized, changes + list(reversed(token_changes))

def unquoted_text(text):
    result=[];quote=None
    for char in text:
        if quote is not None:
            result.append(' ')
            if char==quote:quote=None
        elif char in (chr(39),chr(34)):
            quote=char;result.append(' ')
        else:result.append(char)
    return ''.join(result)


def explicit_tables(question):
    question=unquoted_text(question)
    result=set()
    aliases=sorted(((a,t) for t,aa in TABLE_ALIASES.items() for a in (t,*aa)),key=lambda item:-len(item[0]))
    for match in re.finditer(r'\b(?:from|in|inside)\s+(?:(?:the|my)\s+)?(?:table\s+)?',question,re.I):
        tail=question[match.end():]
        for alias,table in aliases:
            if re.match(re.escape(alias)+r'\b',tail,re.I):
                result.add(table)
                break
    return result



# Words that point back to something already said ("the above table", "that
# project", "these records"). A grammatical closed class, not database data.
# "last", "first" and "current" are excluded on purpose: "the last 5 tasks"
# asks for an ordering, not for an earlier answer.
REFERENTIAL_WORDS = frozenset({
    "above", "previous", "prior", "earlier", "same", "said", "aforementioned",
    "that", "this", "these", "those",
})

# Generic nouns that name a result or table rather than a value.
_GENERIC_SCHEMA_NOUNS = (
    "table", "tables", "record", "records", "row", "rows", "result", "results",
    "data", "output", "list", "query", "entry", "entries",
)


def is_referential_label(label):
    """True when a label is made only of referring words ("above", "that")."""
    tokens = str(label).casefold().split()
    return bool(tokens) and all(token in REFERENTIAL_WORDS for token in tokens)


def mentions_back_reference(text, schema=None):
    """
    True when text points back to an earlier answer: a referring word followed
    by a schema noun ("the above table", "that project", "those records").

    Nouns come from the live table names and their aliases, plus generic
    result nouns, so the rule follows the schema instead of a fixed list.
    """
    nouns = set(_GENERIC_SCHEMA_NOUNS)
    tables = set(TABLE_ALIASES)
    if schema is not None:
        tables.update(schema.get("tables", {}))
    for table in tables:
        nouns.add(table)
        nouns.update(TABLE_ALIASES.get(table, ()))
    noun_pattern = "|".join(
        re.escape(noun).replace(r"\ ", r"\s+")
        for noun in sorted(nouns, key=len, reverse=True)
    )
    referring = "|".join(sorted(REFERENTIAL_WORDS))
    return bool(re.search(
        rf"\b(?:{referring})\s+(?:{noun_pattern})\b",
        unquoted_text(text),
        re.I,
    ))


# A text-pattern request in any verb form: "starts with", "is starting with",
# "begins with", "end with", "ending in", "contains", "including". Shared by
# the intent parser, the entity detector and the SQL literal validator so the
# three never disagree about what counts as a pattern request.
PATTERN_VERB = (
    r"(?:(?P<pattern_start>(?:start|begin)(?:s|ning|ing|ed)?\s+(?:with|by))"
    r"|(?P<pattern_end>end(?:s|ing|ed)?\s+(?:with|in))"
    r"|(?P<pattern_contain>(?:contain|include)(?:s|ing|ed)?))"
)


def pattern_verb_kind(match):
    """'start' | 'end' | 'contain' for a match of PATTERN_VERB."""
    for kind in ("start", "end", "contain"):
        if match.group(f"pattern_{kind}"):
            return kind
    return None


SCOPE_PREPOSITION = r"(?:in|inside|within|from)"

# A trailing scope phrase names WHERE to look, never WHAT to look for:
# "in the table", "inside my database", "in the ProjectDetails table",
# "within this db". An optional single word (usually a table name) may sit
# between the determiner and table/database.
SCOPE_SUFFIX_PATTERN = (
    r"\s+" + SCOPE_PREPOSITION + r"\s+"
    r"(?:(?:the|my|this|that|our|your)\s+)?"
    r"(?:[A-Za-z_][A-Za-z0-9_]*\s+)?"
    r"(?:table|database|db)\b"
)


def _names_physical_table(label, schema=None):
    """True when label is a physical table name or a close typo of one."""
    table = resolve_table_label(label, schema)
    if table is None:
        return False
    compact = _compact_table_label(label)
    return DamerauLevenshtein.distance(compact, _compact_table_label(table)) <= 2


def trim_scope(value, schema=None):
    # These are grammatical suffixes, not part of an unquoted literal.
    if value.lstrip().startswith(('"', "'")):
        return value.strip().strip('"'+"'")
    value = re.split(SCOPE_SUFFIX_PATTERN, value, maxsplit=1, flags=re.I)[0]
    # "... in wbstaskdetails": a trailing preposition + physical table name is
    # also scope. Plain words ("delays in tasks") are kept as part of values.
    trailing = re.search(
        r"\s+" + SCOPE_PREPOSITION + r"\s+(?:(?:the|my)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*$",
        value,
        re.I,
    )
    if trailing and _names_physical_table(trailing.group(1), schema):
        value = value[:trailing.start()]
    return value.strip()


# Longest leftover allowed around a table name glued to another word, e.g.
# "insideprojectdetails" or "projectdetailstable".
_MAX_GLUED_REMAINDER = 10


def find_table_tokens(text, schema=None):
    """
    Find table references that exact alias matching misses.

    Returns (start, end, table, replacement) for each word that is either
    - a close typo of a physical table name ("wbtaskdetails"), or
    - a physical table name glued to another word ("insideprojectdetails").
    Quoted text is ignored; exact aliases are left to exact matching.

    Aliases are ordinary English words ("resources", "tasks"), so a typo of
    an alias outside explicit table grammar is treated as a normal word; it
    may be part of a filter value ("username is praject resouces").
    """

    tables = set(TABLE_ALIASES)
    if schema is not None:
        tables.update(schema.get("tables", {}))
    exact_labels = {
        _compact_table_label(name)
        for table in tables
        for name in (table, *TABLE_ALIASES.get(table, ()))
    }
    physical = sorted(
        (_compact_table_label(table), table) for table in tables
    )
    physical.sort(key=lambda item: -len(item[0]))

    found = []
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9_]*", unquoted_text(text)):
        token = match.group(0)
        compact = _compact_table_label(token)
        if compact in exact_labels:
            continue

        if _names_physical_table(token, schema):
            table = resolve_table_label(token, schema)
            found.append((match.start(), match.end(), table, table))
            continue

        for name, table in physical:
            if len(name) < 7 or name not in compact:
                continue
            prefix, _, suffix = compact.partition(name)
            if (prefix + suffix).isalpha() and len(prefix + suffix) <= _MAX_GLUED_REMAINDER:
                replacement = " ".join(part for part in (prefix, table, suffix) if part)
                found.append((match.start(), match.end(), table, replacement))
                break

    return found


def normalize_schema_labels(question,schema):
    question,table_notes=normalize_table_references(question,schema)
    question,notes=normalize_projection(question,schema)
    notes[:0]=table_notes
    pattern=r'\b(where|for|with|whose|having|and|or)\s+((?:(?:the|my|its|their)\s+)?(?:column\s+)?)([a-z_]+(?:\s+(?!(?:where|for|with|whose|having|and|or)\b)[a-z_]+){0,3}?)(?=\s+(?:is|equals|contains|starts with|ends with)\b|\s*=)'
    def correct(match):
        if not unquoted_text(question)[match.start():match.end()].strip():return match[0]
        label=match[3]
        revised,changes=normalize_projection(
            'show '+label, schema, allow_short_filter_label_typo=True
        )
        notes.extend(changes)
        return match[1]+' '+match[2]+revised[5:]
    question=re.sub(pattern,correct,question,flags=re.I)
    boundary=re.search(r'\b(?:where|for|with|whose|having)\b',question,re.I)
    end=boundary.start() if boundary else len(question)
    head=question[:end]
    labels=head+' '+' '.join(m[3] for m in re.finditer(pattern,unquoted_text(question),re.I))
    labels+=' '+' '.join(m[1] for m in re.finditer(r'\b(?:where|for|with|whose|having)\s+(?:(?:the|my|its|their)\s+)?(?:column\s+)?([a-z_]+)',question,re.I))
    scoped=explicit_tables(question)
    if not scoped and not re.search(r'\b(count|number of|how many|sum|total|average)\b',question,re.I):
        spans={}
        for aliases,column in projection_registry(schema):
            if column in {'key','id'}:continue
            owners={t for t,info in schema['tables'].items() if any(c['column_name']==column for c in info['columns'])}
            for alias in aliases:
                for match in re.finditer(r'\b'+re.escape(alias)+r'\b',labels,re.I):
                    spans.setdefault(match.span(),set()).update(owners)
        inferred=set();used=[]
        for (a,b),owners in sorted(spans.items(),key=lambda item:-(item[0][1]-item[0][0])):
            if any(a<d and c<b for c,d in used):continue
            used.append((a,b))
            if len(owners)==1:inferred.update(owners)
        scoped=inferred if len(inferred)==1 else set()
    if len(scoped)==1:
        table=next(iter(scoped))
        columns=[c['column_name'] for c in schema['tables'][table]['columns']]
        # Packed and underscored spellings refer to the same field only within
        # the selected table. Do not invent a cross-table output obligation.
        for column in columns:
            packed=column.replace('_','')
            if packed!=column:
                head=re.sub(r'\b'+re.escape(packed)+r'\b',column,head,flags=re.I)
    def language(match):
        token=match[1]
        words=['values','details','information','rows']
        choices=[w for w in words if DamerauLevenshtein.distance(token.casefold(),w)==1]
        return 'all '+choices[0] if len(choices)==1 else match[0]
    head=re.sub(r'\ball\s+(\w+)\b',language,head,flags=re.I)
    return head+question[end:],notes,scoped


def unknown_filter_labels(question,schema):
    question=unquoted_text(question)
    known={a.casefold() for aliases,_ in projection_registry(schema) for a in aliases}
    issues=[]
    for m in re.finditer(r'\b(?:where|for|with|whose|having)\s+(?:(?:the|my|its|their)\s+)?(?:column\s+)?([a-z_]+(?:\s+(?!(?:where|for|with|whose|having|and|or)\b)[a-z_]+){0,2}?)(?=\s+(?:is|equals)\b|\s*=)',question,re.I):
        if m[1].casefold() not in known:
            issues.append(f'Unrecognized filter field {m[1]!r}. Specify the field; this condition cannot be silently dropped.')
    return issues

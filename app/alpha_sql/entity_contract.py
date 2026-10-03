"""Canonical entity bindings. Only this upstream module interprets entity ownership."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from rapidfuzz.distance import Levenshtein
from app.database.schema_reader import read_database_schema, quote_identifier
from app.database.connection import get_connection


@dataclass(frozen=True)
class EntityFilter:
    raw_text: str
    table: str | None
    column: str | None
    operator: str = "="
    canonical_value: str | None = None
    grounding_status: str = "unresolved"
    # Values whose equality returns exactly the same rows as the canonical
    # predicate, e.g. the single stored completion of a LIKE 'prefix%'.
    equivalent_values: tuple[str, ...] = ()
    # False only when a parser guessed the value from loose wording ("details
    # of X", "inside X"). Explicit values (quoted, "client is X", exact
    # lookups, and any entity built without saying otherwise) are hard
    # requirements; guessed ones only lower the SQL's score when it ignores
    # them, so a wrong guess cannot reject every candidate.
    explicit: bool = True
    # Other (table, column, value) owners of the same exact value. A SQL that
    # filters any one of them satisfies this entity.
    alternative_columns: tuple[tuple[str, str, str], ...] = ()

    @property
    def qualified_column(self):
        return f"{self.table}.{self.column}" if self.table and self.column else "<unresolved owner>"

    def to_prompt(self):
        value = self.canonical_value if self.canonical_value is not None else self.raw_text
        return f"{self.qualified_column} {self.operator} {value!r} [{self.grounding_status}; original={self.raw_text!r}]"


def _normalize(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


@lru_cache(maxsize=1)
def entity_catalog():
    """Discover name-bearing relations from live schema, never from example names."""

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        return (('projectdetails', 'projectdescription'), ('projectdetails', 'projectid'),
                ('projectdetails', 'client'), ('wbstaskdetails', 'name'),
                ('documenttaskdetails', 'number'), ('documenttaskdetails', 'description'),
                ('projectresources', 'username'), ('projectresources', 'loginname'))

    schema = read_database_schema()["tables"]
    return tuple((table, col["column_name"]) for table, info in schema.items()
                 for col in info["columns"] if col["column_name"].endswith("_name"))


@lru_cache(maxsize=1)
def entity_values():
    connection = get_connection()
    try:
        return tuple((table, column, str(row[0]))
                     for table, column in entity_catalog()
                     for row in connection.execute(
                         f"SELECT DISTINCT {quote_identifier(column)} FROM {quote_identifier(table)} "
                         f"WHERE {quote_identifier(column)} IS NOT NULL"))
    finally:
        connection.close()


@lru_cache(maxsize=1)
def _non_name_column_labels():
    """Live column names that are not entity names, e.g. ``project id``."""
    schema = read_database_schema()["tables"]
    return frozenset(_normalize(col["column_name"].replace("_", " "))
                     for info in schema.values() for col in info["columns"]
                     if not col["column_name"].endswith("_name"))


def _is_column_predicate(raw):
    """True for ``project_id 2`` / ``expense date 2024``: a column plus a value."""
    text = _normalize(raw.replace("_", " "))
    return any(text == label or text.startswith(label + " ") for label in _non_name_column_labels())


def _type_from_value(raw):
    """Value evidence can type an unlabeled name only with a unique strong owner."""
    scored = sorted(((Levenshtein.normalized_similarity(_normalize(raw), _normalize(value)), table, column)
                     for table, column, value in entity_values()), reverse=True)
    if not scored or scored[0][0] < .78:
        return None
    best = scored[0]
    rivals = [score for score, table, column in scored if (table, column) != best[1:]]
    if rivals and best[0] - max(rivals) < .08:
        return None
    return best[1:]


def _is_explicit_table_span(raw):
    """Schema table references are not row-value/entity mentions."""
    from app.alpha_sql.schema_resolution import resolve_table_label, trim_scope
    if re.match(r"\s*(?:(?:the|my)\s+)?table\s+", raw, re.I):
        label = re.sub(r"^\s*(?:(?:the|my)\s+)?table\s+", "", raw, flags=re.I)
        label = re.sub(r"\s+table\s*$", "", label, flags=re.I).strip()
        # Even an unresolved explicit table label must not be searched as a cell value.
        return True if label else False
    # Without the word "table": a span that is itself a table name, possibly
    # misspelled or followed by a scope phrase, is still not a row value.
    label = trim_scope(re.sub(r"^\s*(?:the|my)\s+", "", raw, flags=re.I))
    label = re.sub(r"\s+table\s*$", "", label, flags=re.I).strip()
    return bool(label) and resolve_table_label(label) is not None


# Focus words and possessive determiners at the start of an unquoted value
# span ("only its project manager", "just their client"). Grammar, never data.
_LEADING_FILLER = re.compile(
    r"^(?:(?:only|just|solely|merely|its|his|her|their|our|your|my)\s+)+",
    re.I,
)


def _quoted_value_in_span(question, start, end):
    """
    Return the text of a quoted literal that opens inside question[start:end].

    The quote may close after the span ends (a scope phrase such as "inside
    the database" can end the span right after the value), so the closing
    quote is looked up in the full question.
    """
    for index in range(start, end):
        quote = question[index]
        if quote not in ("'", '"'):
            continue
        # An apostrophe inside a word ("vendor's") is not an opening quote.
        if quote == "'" and index > 0 and question[index - 1].isalnum():
            continue
        closing = question.find(quote, index + 1)
        if closing == -1:
            return None
        value = question[index + 1:closing].strip()
        return value or None
    return None


def _is_column_labeled_filter_span(raw, requirements):
    """Avoid duplicating a typed filter as a wider, ownerless entity phrase."""
    raw_tokens = _normalize(raw).split()
    wrappers = {"the", "my", "its", "their", "column", "field", "is", "equals"}
    for requirement in requirements:
        if not getattr(requirement, "value_is_text", False):
            continue
        value_tokens = _normalize(requirement.value).split()
        if not value_tokens or raw_tokens[-len(value_tokens):] != value_tokens:
            continue
        prefix = raw_tokens[:-len(value_tokens)]
        if not prefix:
            continue
        column = requirement.column.split(".")[-1]
        labels = {tuple(_normalize(column).split())}
        try:
            from app.alpha_sql.table_contract import contract_schema
            from app.database.project_profile import projection_registry
            labels.update(tuple(_normalize(alias).split())
                          for aliases, name in projection_registry(contract_schema())
                          if name == column for alias in aliases)
        except Exception:
            pass
        for label_tokens in labels:
            if (label_tokens and len(prefix) >= len(label_tokens)
                    and tuple(prefix[-len(label_tokens):]) == label_tokens
                    and all(token in wrappers for token in prefix[:-len(label_tokens)])):
                return True
    return False


def extract_entity_filters(question, requirements=(), output_columns=()):
    return _extract_entity_filters(
        question,
        tuple(requirements),
        tuple(sorted(c.casefold() for c in output_columns)),
    )


@lru_cache(maxsize=512)
def _extract_entity_filters(question, requirements=(), output_columns=()):
    """Bind explicit literals once, using local labels or unique schema-value evidence.

    Output labels elsewhere in the question are never a nearest-owner fallback.
    Unknown literal owners are retained as unresolved obligations.
    """
    catalog = entity_catalog()
    results = []
    seen = set()
    def add(raw, owner=None, explicit=False):
        raw = raw.strip(" '\".?!")
        if not raw or _normalize(raw) in seen:
            return
        owner = owner or _type_from_value(raw)
        results.append(EntityFilter(raw, *(owner or (None, None)),
                                    grounding_status="typed" if owner else "unresolved",
                                    explicit=explicit))
        seen.add(_normalize(raw))

    for item in requirements:
        owners = [(t, c) for t, c in catalog if c == item.column.split(".")[-1]]
        if item.value_is_text and item.operator == "=" and len(owners) == 1:
            original = re.search(re.escape(item.value), question, re.I)
            # A parsed field filter ("client is X") is an explicit statement.
            add(original.group() if original else item.value, owners[0], explicit=True)

    from app.alpha_sql.schema_resolution import SCOPE_SUFFIX_PATTERN
    # A scope phrase ("inside my database", "in the X table") ends a value span.
    boundary = (
        # A relative clause (that/which/who/whose) starts a condition; it is
        # never part of the value before it.
        r"(?=,|;|\s+(?:and|then|with|where|including|along|from|that|which|who|whose)\b"
        r"|\s+(?:in\s+)?my database\b|" + SCOPE_SUFFIX_PATTERN + r"|$)"
    )
    patterns = (
        r"\bfind\s+(.+?)" + boundary,
        r"\b(?:named|called|name\s+is)\s+(.+?)" + boundary,
        r"\b(?:of|for)\s+(.+?)" + boundary,
        r"\b(?:supplied\s+by|handled\s+by|containing)\s+(.+?)" + boundary,
    )
    generic = set("all any each every the a an those their same previous details values information status names name id ids column columns field fields database projects project materials material vendors vendor contractors contractor activities activity milestones milestone".split())
    for pattern in patterns:
        for match in re.finditer(pattern, question, re.I):
            raw = match.group(1).strip().rstrip(".?!")
            quoted = _quoted_value_in_span(question, match.start(1), match.end(1))
            if quoted is not None:
                # Quotes mark the exact value; words around them in the span
                # ("the projectdetails entry") are schema wording, not value.
                raw = quoted
            else:
                # "details of only its project manager": focus words and
                # possessives in front of a value are grammar, not the value.
                raw = _LEADING_FILLER.sub("", raw).strip()
            # Quoted text and "named/called X" state the value explicitly.
            explicit = quoted is not None or bool(
                re.match(r"(?:named|called|name\s+is)\b", match.group(0), re.I)
            )
            if not raw:
                continue
            if _is_explicit_table_span(raw) or _is_column_labeled_filter_span(raw, requirements):
                continue
            # "name is starting with X": the span is a pattern condition (the
            # intent parser turns it into LIKE), not a value called "starting".
            from app.alpha_sql.schema_resolution import PATTERN_VERB
            if re.match(r"\s*(?:" + PATTERN_VERB + r"|starting|beginning|ending|containing|including)\b",
                        question[match.start(1):], re.I):
                continue
            tokens = _normalize(raw).split()
            if not tokens or not re.search(r"[A-Za-z]", raw) or len(tokens) > 8 or set(tokens) <= generic:
                continue
            if re.search(r"[=<>]|\b(?:is|above|below|greater|less|supplied|handled|show|give|list|working)\b", raw, re.I):
                continue
            if _is_column_predicate(raw):
                continue
            # Ordinary schema predicates and generic noun phrases are not names.
            if tokens[0] in {"completion", "performance", "approved", "standard", "location", "expense", "status", "order", "delayed", "active"}:
                continue
            owner = None
            prefix = question[max(0, match.start()-50):match.start()]
            local = prefix + " " + raw
            matches = []
            for table, column in catalog:
                label = column.removesuffix("_name").replace("_", " ")
                first = tokens[0]
                if len(label.split()) == 1 and Levenshtein.distance(first, label) <= (1 if len(label) >= 5 else 0) and len(tokens) > 1:
                    matches.append((table, column))
                elif (
                    re.search(r"\b" + re.escape(label) + r"(?:\s+(?:id|name))?\s*$", prefix, re.I)
                    # "show the client for X": client is the requested output,
                    # not the field that holds X.
                    and column.casefold() not in output_columns
                ):
                    matches.append((table, column))
            if not matches and match.group(0).lower().startswith("find "):
                referent = re.search(r"\b(?:show|give|list)\s+(?:its|their)\s+([a-z]+)\s+(?:id|name)", question[match.end():], re.I)
                if referent:
                    matches = [(t, c) for t, c in catalog if c == referent.group(1).lower() + "_name"]
            if len(set(matches)) == 1:
                owner = matches[0]
            # An explicit named-value introducer is evidence even when the
            # value is misspelled or lower-case. Exact schema labels and table
            # aliases are still treated as schema wording, not row values.
            typed_value = _type_from_value(raw) if owner is None else owner
            label = _normalize(raw)
            known_schema_label = False
            if label:
                from app.alpha_sql.table_contract import contract_schema
                schema = contract_schema()
                schema_labels = { _normalize(table) for table in schema['tables'] }
                schema_labels.update(_normalize(col['column_name'].replace('_', ' '))
                                     for info in schema['tables'].values() for col in info['columns'])
                from app.database.project_profile import is_wrench_schema, projection_registry, TABLE_ALIASES
                if is_wrench_schema(schema):
                    schema_labels.update(_normalize(alias) for aliases, _column in projection_registry(schema) for alias in aliases)
                    schema_labels.update(_normalize(alias) for aliases in TABLE_ALIASES.values() for alias in aliases)
                schema_words = {word for phrase in schema_labels for word in phrase.split()}
                known_schema_label = label in schema_labels or all(
                    token in generic or token in schema_words for token in tokens
                )
            if not known_schema_label:
                add(raw, owner, explicit=explicit)
    return tuple(results)


def entity_lexical_similarity(raw, value):
    left=_normalize(raw).split(); right=_normalize(value).split()
    whole=Levenshtein.normalized_similarity(_normalize(raw),_normalize(value))
    # Preserve abbreviated trailing names only when each supplied token aligns
    # in order with a strong match. Ownership and ambiguity checks still apply.
    if len(left)>=2 and len(left)<=len(right):
        scores=[Levenshtein.normalized_similarity(a,b) for a,b in zip(left,right)]
        if min(scores)>=.70:
            return max(whole,sum(scores)/len(scores)-.02*(len(right)-len(left)))
    return whole


def ground_entity_filters(filters, candidates, strong_candidate):
    grounded = []
    for item in filters:
        # Already matched exactly against live values before MCTS: retrieval
        # similarity must not downgrade an exact database match.
        if not item.table or not item.column or item.grounding_status == "grounded":
            grounded.append(item)
            continue
        eligible = [c for c in candidates if c.table_name == item.table and c.column_name == item.column
                    and strong_candidate(c)
                    and entity_lexical_similarity(item.raw_text,c.value) >= .70]
        eligible.sort(key=lambda c: entity_lexical_similarity(item.raw_text,c.value), reverse=True)
        if eligible:
            score = lambda c: entity_lexical_similarity(item.raw_text,c.value)
            if len(eligible) > 1 and str(eligible[0].value) != str(eligible[1].value) and score(eligible[0])-score(eligible[1]) < .05:
                grounded.append(replace(item, grounding_status="ambiguous"))
            else:
                grounded.append(replace(item, canonical_value=str(eligible[0].value), grounding_status="grounded"))
        else:
            grounded.append(replace(item, grounding_status="unresolved"))
    return tuple(grounded)


def entity_contract_prompt(filters):
    if not filters:
        return ""
    return "CANONICAL ENTITY FILTERS (mandatory; never change owner or drop a predicate):\n" + "\n".join(
        "- " + item.to_prompt() for item in filters)

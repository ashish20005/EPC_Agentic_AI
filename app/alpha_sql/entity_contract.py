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


def extract_entity_filters(question, requirements=()):
    return _extract_entity_filters(question, tuple(requirements))


@lru_cache(maxsize=512)
def _extract_entity_filters(question, requirements=()):
    """Bind explicit literals once, using local labels or unique schema-value evidence.

    Output labels elsewhere in the question are never a nearest-owner fallback.
    Unknown literal owners are retained as unresolved obligations.
    """
    catalog = entity_catalog()
    results = []
    seen = set()
    def add(raw, owner=None):
        raw = raw.strip(" '\".?!")
        if not raw or _normalize(raw) in seen:
            return
        owner = owner or _type_from_value(raw)
        results.append(EntityFilter(raw, *(owner or (None, None)),
                                    grounding_status="typed" if owner else "unresolved"))
        seen.add(_normalize(raw))

    for item in requirements:
        owners = [(t, c) for t, c in catalog if c == item.column.split(".")[-1]]
        if item.value_is_text and item.operator == "=" and len(owners) == 1:
            original = re.search(re.escape(item.value), question, re.I)
            add(original.group() if original else item.value, owners[0])

    boundary = r"(?=,|;|\s+(?:and|then|with|where|including|along)\b|$)"
    patterns = (
        r"\bfind\s+(.+?)" + boundary,
        r"\b(?:named|called|name\s+is)\s+(.+?)" + boundary,
        r"\b(?:of|for)\s+(.+?)" + boundary,
        r"\b(?:supplied\s+by|handled\s+by|containing)\s+(.+?)" + boundary,
    )
    generic = set("all any each every the a an those their same previous details values information status names name id ids projects project materials material vendors vendor contractors contractor activities activity milestones milestone".split())
    for pattern in patterns:
        for match in re.finditer(pattern, question, re.I):
            raw = match.group(1).strip().rstrip(".?!")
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
                elif re.search(r"\b" + re.escape(label) + r"(?:\s+(?:id|name))?\s*$", prefix, re.I):
                    matches.append((table, column))
            if not matches and match.group(0).lower().startswith("find "):
                referent = re.search(r"\b(?:show|give|list)\s+(?:its|their)\s+([a-z]+)\s+(?:id|name)", question[match.end():], re.I)
                if referent:
                    matches = [(t, c) for t, c in catalog if c == referent.group(1).lower() + "_name"]
            if len(set(matches)) == 1:
                owner = matches[0]
            # Untyped phrases require proper-name evidence, not arbitrary output text.
            if owner or _type_from_value(raw) or (all(t[:1].isupper() for t in raw.split()) and len(tokens) > 1):
                add(raw, owner)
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
        if not item.table or not item.column:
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

"""Structured semantic obligations, independent of SQL rendering."""
from dataclasses import dataclass

@dataclass(frozen=True)
class OutputColumn:
    column: str

@dataclass(frozen=True)
class FilterPredicate:
    column: str
    operator: str
    value: str
    value_is_text: bool = True

@dataclass(frozen=True)
class RelationshipCondition:
    endpoints: tuple[str, ...]
    kind: str = "exists"

@dataclass(frozen=True)
class OrderSpec:
    expression: str
    direction: str
    limit: int | None = None

@dataclass(frozen=True)
class GroupSpec:
    columns: tuple[str, ...]

@dataclass(frozen=True)
class AggregateSpec:
    function: str
    column: str
    grain: tuple[str, ...]

@dataclass(frozen=True)
class DerivedOutput:
    alias: str
    expression: str
    grain: tuple[str, ...]
    source_columns: tuple[str, ...]

@dataclass(frozen=True)
class NegatedOutput:
    column: str

def populate_structured_contract(intent):
    """Adapt parsed obligations once; a mention alone is never a predicate."""
    intent.outputs = tuple(OutputColumn(c) for c in sorted(intent.required_output_columns))
    predicates = [FilterPredicate(f.column,f.operator,f.value,f.value_is_text)
                  for f in intent.required_filters]
    predicates.extend(intent.categorical_predicates)
    for entity in intent.entity_filters:
        if entity.table and entity.column:
            predicates = [p for p in predicates if p.column.split('.')[-1] != entity.column]
            predicates.append(FilterPredicate(entity.qualified_column, entity.operator,
                              entity.canonical_value or entity.raw_text))
    intent.predicates = tuple(predicates)
    intent.ordering = OrderSpec(intent.order_by,intent.order_direction or 'ASC',intent.limit) if intent.order_by else None
    if intent.ordering is None and intent.require_aggregate_ranking:
        intent.ordering=OrderSpec(f"{intent.aggregate_rank_function}({intent.aggregate_rank_source_table}.{intent.aggregate_rank_column})",intent.aggregate_rank_direction or 'DESC',intent.limit)
    intent.negated_outputs = tuple(NegatedOutput(c) for c in sorted(intent.negated_output_columns))
    roles = {}
    def role(column, name):
        roles.setdefault(column.split('.')[-1],set()).add(name)
    for item in intent.outputs: role(item.column,'OUTPUT')
    for item in intent.predicates: role(item.column,'FILTER')
    if intent.ordering: role(intent.ordering.expression,'ORDER')
    for item in intent.grouping:
        for column in item.columns: role(column,'GROUP')
    for item in intent.negated_outputs: role(item.column,'NEGATED_OUTPUT')
    intent.column_roles = roles
    return intent

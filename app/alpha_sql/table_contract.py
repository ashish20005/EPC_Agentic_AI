"""Derive the required schema subgraph from semantic obligations."""
from functools import lru_cache
from itertools import combinations
import re
from app.database.schema_reader import read_database_schema, build_relationship_graph


@lru_cache(maxsize=4)
def _contract_schema(version):
    return read_database_schema()


def contract_schema():
    from app.database.version import database_version
    return _contract_schema(database_version())


contract_schema.cache_clear = _contract_schema.cache_clear


def minimum_fk_closure(endpoints, schema):
    """Exact minimum connecting vertex set, deterministic on equal-cost paths.

    EPC schemas are small. Enumerating optional vertices avoids greedy shortest
    paths that silently introduce unnecessary tables. Disconnected endpoints
    are reported, never connected by a fabricated relationship.
    """
    graph = build_relationship_graph(schema)
    endpoints = set(endpoints)
    if not endpoints:
        return set()
    if not endpoints <= graph.keys():
        raise ValueError("Unknown semantic table owner")
    optional = sorted(set(graph)-endpoints)
    for count in range(len(optional)+1):
        for extras in combinations(optional, count):
            allowed = endpoints | set(extras)
            visited = set()
            pending = [min(endpoints)]
            while pending:
                node = pending.pop()
                if node in visited:
                    continue
                visited.add(node)
                pending.extend((graph[node] & allowed)-visited)
            if endpoints <= visited:
                return visited
    raise ValueError("Semantic owners have no connecting foreign-key path")


def derive_table_contract(intent, schema=None):
    from app.alpha_sql.question_intent import _resolve_direct_column_owner_table, _normalize
    schema = schema or contract_schema()
    tables = schema['tables']
    owners = {}
    for table, info in tables.items():
        for column in info['columns']:
            owners.setdefault(column['column_name'], set()).add(table)
    endpoints = set()
    bindings = {}
    errors = []
    # Named entity owners are already resolved upstream.
    endpoints.update(e.table for e in intent.entity_filters if e.table)
    endpoints.update(intent.required_full_row_tables)
    if intent.required_full_row_table:
        endpoints.add(intent.required_full_row_table)

    def bind(column, required=True):
        if not column:
            return
        if '.' in column and '(' not in column:
            table, bare = column.split('.',1)
            if table in owners.get(bare,set()):
                bindings[column] = table
                endpoints.add(table)
                return
        choices = owners.get(column,set())
        if len(choices) == 1:
            table = next(iter(choices))
        elif choices:
            local = choices & endpoints
            table = next(iter(local)) if len(local) == 1 else _resolve_direct_column_owner_table(
                column, _normalize(intent.question), intent.required_output_columns)
            if table not in choices:
                # A primary-key owner is authoritative for a bare entity ID.
                primary = {t for t in choices if any(c['column_name']==column and c['primary_key'] for c in tables[t]['columns'])}
                table = next(iter(primary)) if len(primary)==1 else None
        else:
            return # Derived expressions are resolved below, not physical fields.
        if table:
            endpoints.add(table)
            bindings[column] = table
        elif required:
            errors.append(f"Ambiguous column owner: {column}")

    # Bind unambiguous outputs first so shared columns use co-requested owners.
    for column in sorted(intent.required_output_columns, key=lambda c: len(owners.get(c,()))):
        bind(column)
    for item in intent.predicates:
        bind(item.column)
    for output in intent.derived_outputs:
        for column in output.source_columns + output.grain:
            bind(column)
    bind(intent.order_by)
    bind(intent.required_temporal_column)
    if intent.aggregate_rank_source_table:
        endpoints.add(intent.aggregate_rank_source_table)
    bind(intent.aggregate_rank_column)

    # Adapt existing semantic aggregate flags into expression owners; no old
    # required_tables guess is carried forward.
    if (intent.require_sum_expenses or intent.require_remaining_budget
            or intent.require_budget_percentage_output or intent.rank_by_budget_percentage
            or intent.require_separate_po_expense_preaggregation
            or intent.require_top_expense_categories):
        bind('amount')
        if intent.require_group_by_project:
            bind('project_name')
    if intent.require_separate_po_expense_preaggregation:
        bind('total_amount')
    if intent.require_delivery_quantity_aggregation or intent.require_material_delivery_balance or intent.require_current_delivery_problem:
        bind('delivered_quantity')
        bind('ordered_quantity')
    if intent.require_schema_wide_column_lookup:
        endpoints.update(owners.get(intent.schema_wide_lookup_column,set()))
    if intent.require_project_expense_rows:
        bind('expense_id')
    intent.column_owners = bindings
    intent.required_endpoints = endpoints
    from app.alpha_sql.semantic_contract import RelationshipCondition
    intent.relationship_conditions = (RelationshipCondition(tuple(sorted(endpoints)), "connected"),) if len(endpoints)>1 else ()
    if intent.require_schema_wide_column_lookup:
        closure = endpoints # Independent heterogeneous rows, not a joined query.
    else:
        try:
            closure = minimum_fk_closure(endpoints,schema)
        except ValueError as error:
            errors.append(str(error))
            closure = endpoints
    intent.required_tables = set(closure)
    intent.allowed_tables = set(closure) if closure else None
    intent.contract_errors = errors
    return intent

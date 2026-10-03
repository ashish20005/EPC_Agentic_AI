"""Explicit column units; never infer percent scales from a value's magnitude."""
import json
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

_UNITS = ContextVar('answer_column_units', default={})


def units_for_sql(sql, columns):
    from app.alpha_sql.structural_validator import SQLStructure
    registry = json.loads(Path(__file__).with_name('column_units.json').read_text(encoding='utf-8'))
    result = {c: 'unknown' for c in columns if 'percent' in c.casefold()}
    try:
        structure = SQLStructure(sql)
        root = structure.scopes[-1]
        for projection in root.expression.selects:
            origins = structure.origins(projection, root)
            if projection.is_star:
                for _, source in root.selected_sources.values():
                    table = getattr(source, 'name', None)
                    for column in columns:
                        if column in result:
                            result[column] = registry.get(f'{table}.{column}', 'unknown')
                continue
            name = projection.alias_or_name
            percentage_origins = [(t, c) for t, c in origins if 'percent' in c.casefold()]
            if percentage_origins:
                # Only direct references retain the source scale; derived expressions are unknown.
                from sqlglot import exp
                expression = projection.this if isinstance(projection, exp.Alias) else projection
                key = '.'.join(percentage_origins[0])
                result[name] = registry.get(key, 'unknown') if isinstance(expression, exp.Column) and len(origins) == 1 else 'unknown'
    except Exception:
        pass
    return result


def with_result_units(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        payload = kwargs.get('execution_result') or {}
        columns = payload.get('columns', []) if isinstance(payload, dict) else []
        units = units_for_sql(kwargs.get('approved_sql', kwargs.get('sql', '')), columns)
        token = _UNITS.set(units)
        try:
            return function(*args, **kwargs)
        finally:
            _UNITS.reset(token)
    return wrapped


def format_percentage(column, value):
    unit = _UNITS.get().get(column)
    if unit is None and 'percent' not in column.casefold():
        return None
    if unit == 'fraction':
        return f'{float(value) * 100:,.2f}'.rstrip('0').rstrip('.') + '%'
    if unit == 'percent':
        return f'{float(value):,.2f}'.rstrip('0').rstrip('.') + '%'
    return f'{value} (unit unconfirmed)'

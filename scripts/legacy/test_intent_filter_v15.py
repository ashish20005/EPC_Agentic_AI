from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load_question_intent():
    path = BASE / 'question_intent.py'
    spec = importlib.util.spec_from_file_location('question_intent_v15_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_entity_helpers():
    source = (BASE / 'action_executor.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    constant_names = {
        'ENTITY_LOOKUP_COLUMN_PATTERNS',
        '_GENERIC_ENTITY_TARGET_WORDS',
        '_FILTER_PREDICATE_FIELD_WORDS',
        '_FILTER_PREDICATE_RELATION_WORDS',
    }
    function_names = {
        '_looks_like_filter_predicate',
        '_looks_like_explicit_entity_value',
        '_detect_explicit_named_entity_lookup',
    }
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node.target, ast.Name):
                targets = [node.target.id]
            if any(name in constant_names for name in targets):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in function_names:
            selected.append(node)

    namespace = {'re': re, 'detect_referenced_tables': lambda _q: set()}
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<entity-helpers>', 'exec'), namespace)
    return namespace


def main() -> None:
    qi = load_question_intent()
    question = (
        'show me activity name , completion percentage and delay reason '
        'for location kochi , kerala'
    )
    intent = qi.build_question_intent(question)

    assert qi._direct_output_scope(question) == (
        'show me activity name , completion percentage and delay reason'
    )
    assert qi.detect_direct_projection_columns(question) == [
        'activity_name', 'completion_percentage', 'delay_reason'
    ]
    assert intent.require_exact_direct_projection is True
    assert intent.exact_direct_output_columns == [
        'activity_name', 'completion_percentage', 'delay_reason'
    ]
    assert intent.required_output_columns == {
        'activity_name', 'completion_percentage', 'delay_reason'
    }
    assert {'construction_activities', 'projects'} <= intent.required_tables

    # Regression: V10 selective projection still works.
    old_query = 'give me order data , delivy date and po status of orded quantit is 20'
    old_intent = qi.build_question_intent(old_query)
    assert old_intent.exact_direct_output_columns == [
        'order_date', 'expected_delivery_date', 'po_status'
    ]
    assert any(
        item.column == 'ordered_quantity' and item.value == '20'
        for item in old_intent.required_filters
    )

    helpers = load_entity_helpers()
    detect = helpers['_detect_explicit_named_entity_lookup']
    assert helpers['_looks_like_filter_predicate']('location kochi') is True
    assert helpers['_looks_like_filter_predicate']('status Active') is True
    assert detect(question) is None

    # Regression: typoed named vendor is still eligible for typed fallback.
    helpers['detect_referenced_tables'] = lambda q: {'vendors'} if 'vender' in q.casefold() else set()
    detected_vendor = detect(
        'give me total amount and po statsu for vender nam Electrk sys inside database'
    )
    assert detected_vendor is not None
    assert detected_vendor[0] == 'vendor_name'

    action_source = (BASE / 'action_executor.py').read_text(encoding='utf-8')
    assert 'filter-vs-entity-disambiguation-v15 action_executor loaded' in action_source
    assert '[AlphaSQL A6] skipped: unresolved explicit entity' in action_source
    assert '"explicit entity lookup could not be grounded"' in action_source

    print('ALL INTENT/FILTER DISAMBIGUATION V15 TESTS PASSED')


if __name__ == '__main__':
    main()

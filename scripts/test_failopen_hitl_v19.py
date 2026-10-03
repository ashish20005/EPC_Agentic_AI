from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'app' / 'alpha_sql'
QI = ROOT / 'question_intent.py'
CTRL = ROOT / 'controller.py'

spec = importlib.util.spec_from_file_location('qi_v19_test', QI)
module = importlib.util.module_from_spec(spec)
sys.modules['qi_v19_test'] = module
assert spec.loader is not None
spec.loader.exec_module(module)

# Exact failing query from runtime: trailing UI role marker must not become data.
q = 'show me activity id and delay reason for expense catogry is labour U'
intent = module.build_question_intent(q)
assert intent.question.endswith('labour'), intent.question
assert intent.exact_direct_output_columns == ['activity_id', 'delay_reason'], intent.exact_direct_output_columns
assert {'construction_activities', 'project_expenses', 'projects'} <= intent.required_tables
assert any(
    f.column == 'expense_category'
    and f.operator == '='
    and f.value.casefold() == 'labour'
    for f in intent.required_filters
), [(f.column, f.operator, f.value) for f in intent.required_filters]
assert not any(f.value.casefold() == 'labour u' for f in intent.required_filters)

# V17 regression.
q2 = 'give me contrackot name and cpntack email for completion percentag 72 inside database'
i2 = module.build_question_intent(q2)
assert i2.exact_direct_output_columns == ['contractor_name', 'contact_email']
assert i2.required_tables == {'contractors', 'construction_activities'}
assert any(f.column == 'completion_percentage' and f.value == '72' for f in i2.required_filters)

# V15/V18 regression.
q3 = 'show me activity name , completion percentage and delay reason for location kochi , kerala'
i3 = module.build_question_intent(q3)
assert i3.exact_direct_output_columns == ['activity_name', 'completion_percentage', 'delay_reason']
assert {'construction_activities', 'projects'} <= i3.required_tables

source = CTRL.read_text(encoding='utf-8')
tree = ast.parse(source)
functions = {
    node.name: node
    for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
}

assert '[AlphaSQL patch] full-budget-hitl-fallback-v19 controller loaded' in source
assert 'rank_full_budget_hitl_candidates' in functions
rank_src = ast.get_source_segment(source, functions['rank_full_budget_hitl_candidates']) or ''
assert 'calculate_terminal_reward' in rank_src
assert 'is_valid_terminal_node(node)' in rank_src  # retained only as metadata, not a gate
assert 'if not is_valid_terminal_node(node)' not in rank_src
assert 'Prefer genuinely different SQL formulations first.' in rank_src
assert 'Guarantee three real attempt cards' in rank_src
assert 'full_fifteen_attempt_budget_finished' in source
assert 'semantic/value-grounding validity no longer blocks HITL display' in source
assert 'retained_for_hitl_fallback=True' in source
assert 'recovery_nodes.append(terminal_node)' in source

print('ALL TERMINAL-ROLE / FULL-BUDGET HITL V19 TESTS PASSED')

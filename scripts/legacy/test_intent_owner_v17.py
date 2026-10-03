from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

SOURCE = Path(__file__).with_name('question_intent.py')
spec = importlib.util.spec_from_file_location('question_intent_v17_testmod', SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
assert spec.loader is not None
spec.loader.exec_module(module)


def filt(intent):
    return {(f.column, f.operator, f.value) for f in intent.required_filters}


# Regression target: contractor/contact email with typoed shorthand filter.
q = 'give me contrackot name and cpntack email for completion percentag 72 inside database'
intent = module.build_question_intent(q)
assert intent.require_exact_direct_projection is True
assert intent.exact_direct_output_columns == ['contractor_name', 'contact_email']
assert intent.required_output_columns == {'contractor_name', 'contact_email'}
assert intent.required_tables == {'contractors', 'construction_activities'}
assert ('completion_percentage', '=', '72') in filt(intent)
assert 'vendors' not in intent.required_tables
assert 'purchase_orders' not in intent.required_tables
assert 'projects' not in intent.required_tables

# Ambiguous contact_email ownership follows the co-mentioned owner.
q2 = 'give me vendor name and contact email for performance rating 4.5'
intent2 = module.build_question_intent(q2)
assert intent2.required_tables == {'vendors'}
assert intent2.exact_direct_output_columns == ['vendor_name', 'contact_email']
assert ('performance_rating', '=', '4.5') in filt(intent2)

q3 = 'give me contact email for contrackot name VoltPro Contractors'
intent3 = module.build_question_intent(q3)
assert 'contractors' in intent3.required_tables
assert 'vendors' not in intent3.required_tables

# Preserve V10 typo selective projection behavior.
q4 = 'give me order data , delivy date and po status of orded quantit is 20'
intent4 = module.build_question_intent(q4)
assert intent4.exact_direct_output_columns == ['order_date', 'expected_delivery_date', 'po_status']
assert intent4.required_tables == {'purchase_orders', 'purchase_order_items'}
assert ('ordered_quantity', '=', '20') in filt(intent4)

# Preserve V15 location filter boundary and delay_reason output.
q5 = 'show me activity name , completion percentage and delay reason for location kochi , kerala'
intent5 = module.build_question_intent(q5)
assert intent5.exact_direct_output_columns == ['activity_name', 'completion_percentage', 'delay_reason']
assert intent5.required_tables == {'construction_activities', 'projects'}

print('ALL CONTEXTUAL OWNER / FILTER SHORTHAND V17 TESTS PASSED')

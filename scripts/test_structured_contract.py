from app.alpha_sql.question_intent import build_question_intent, QuestionIntent, FilterRequirement
from app.alpha_sql.semantic_contract import populate_structured_contract

def test_mention_without_predicate_has_no_filter_role():
    intent=build_question_intent('Show project name with approved budget.')
    assert 'FILTER' not in intent.column_roles.get('approved_budget',set())

def test_output_and_predicate_have_both_roles():
    intent=build_question_intent('Show ordered quantity where ordered quantity is 20.')
    assert intent.column_roles['ordered_quantity']=={'OUTPUT','FILTER'}
    assert any(p.column.split('.')[-1]=='ordered_quantity' and p.value=='20' for p in intent.predicates)

def test_negation_does_not_remove_predicate():
    intent=QuestionIntent(question='synthetic',required_output_columns={'amount'},
        required_filters=[FilterRequirement('amount','>','10',False)],negated_output_columns={'expense_id'})
    populate_structured_contract(intent)
    assert intent.column_roles['amount']=={'OUTPUT','FILTER'}
    assert intent.column_roles['expense_id']=={'NEGATED_OUTPUT'}

from app.alpha_sql.question_intent import build_question_intent, QuestionIntent
from app.alpha_sql.derived_contract import populate_derived_outputs

def test_expense_total_is_required_output():
    intent=build_question_intent('Show project name, activity name, and total project expenses.')
    output=next(o for o in intent.derived_outputs if o.alias=='total_project_expenses')
    assert output.expression=='SUM(project_expenses.amount)'
    assert output.grain==('project_expenses.project_id',)
    assert output.alias in intent.required_output_columns
    assert 'project_expenses' in intent.required_tables

def test_generic_schema_aggregate():
    schema={'tables':{'measurements':{'columns':[{'column_name':'reading','data_type':'REAL'}], 'foreign_keys':[]}}}
    intent=QuestionIntent(question='Show average reading.')
    populate_derived_outputs(intent,schema)
    assert intent.derived_outputs[0].expression=='AVG(measurements.reading)'

def test_missing_derived_projection_is_rejected():
    from app.alpha_sql.semantic_validator import validate_sql_semantics
    result=validate_sql_semantics(sql='SELECT p.project_name FROM projects p',question='Show project name and total project expenses.')
    assert not result.is_valid

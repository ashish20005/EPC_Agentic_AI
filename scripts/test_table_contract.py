from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.table_contract import minimum_fk_closure


def test_entity_owner_in_required_and_allowed_tables():
    intent=build_question_intent('For projects supplied by AquaPure Sytems and having construction work handled by FoundationWorks Inda, show project name and material name.')
    assert {'vendors','contractors','projects','materials'} <= intent.required_endpoints
    assert intent.allowed_tables == intent.required_tables
    assert {'purchase_orders','purchase_order_items','construction_activities'} <= intent.required_tables


def test_filter_owner_not_projected():
    intent=build_question_intent('Show contractor name and contact email where completion percentage = 72')
    assert intent.required_tables == {'contractors','construction_activities'}
    assert 'completion_percentage' not in intent.required_output_columns


def test_minimal_fk_graph_is_schema_driven():
    def table(*neighbors):
        return {'columns':[], 'foreign_keys':[{'referenced_table':n,'from_column':'id','referenced_column':'id'} for n in neighbors]}
    schema={'tables':{'a':table('bridge'), 'b':table('bridge'), 'bridge':table(), 'unused':table('a')}}
    assert minimum_fk_closure({'a','b'},schema) == {'a','b','bridge'}
    assert minimum_fk_closure({'a'},schema) == {'a'}

from dataclasses import replace
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_contract import populate_structured_contract
from app.alpha_sql.structural_validator import SQLStructure, validate_structure

def test_cte_key_lineage_and_disconnected_join():
    base='WITH dt AS (SELECT po_item_id,SUM(delivered_quantity) AS qty FROM material_deliveries GROUP BY po_item_id) SELECT p.ordered_quantity,dt.qty FROM purchase_order_items p LEFT JOIN dt ON '
    assert not SQLStructure(base+'dt.po_item_id=p.po_item_id').join_errors()
    assert SQLStructure(base+'dt.po_item_id IS NOT NULL').join_errors()
    assert SQLStructure(base+'dt.po_item_id=dt.po_item_id').join_errors()

def test_guaranteed_filters_ignore_or_bypass_and_unused_cte():
    q='Show vendor name where vendor id is 2.'
    intent=build_question_intent(q)
    assert not validate_structure('SELECT vendor_name FROM vendors WHERE vendor_id=2',intent)
    assert validate_structure('SELECT vendor_name FROM vendors WHERE vendor_id=2 OR 1=1',intent)
    assert validate_structure('WITH unused AS (SELECT * FROM vendors WHERE vendor_id=2) SELECT vendor_name FROM vendors',intent)

def test_correlated_exists_preserves_filter():
    query='SELECT p.project_name FROM projects p WHERE EXISTS (SELECT 1 FROM purchase_orders po JOIN vendors v ON v.vendor_id=po.vendor_id WHERE po.project_id=p.project_id AND v.vendor_id=2)'
    structure=SQLStructure(query)
    assert ('vendors','vendor_id','=','2') in structure.guaranteed_predicates(structure.scopes[-1])
    assert not structure.join_errors()

def test_existential_one_is_not_ranking():
    intent=build_question_intent('Which projects have at least one delayed construction activity? Show project name and total project expenses.')
    assert intent.limit is None and intent.order_by is None
    assert any('LIMIT' in e for e in validate_structure('SELECT project_name FROM projects LIMIT 1',intent))

def test_constant_alias_does_not_satisfy_output():
    intent=build_question_intent('Show ordered quantity.')
    assert any('source value' in e for e in validate_structure('SELECT NULL AS ordered_quantity FROM purchase_order_items',intent))

def test_derived_expression_and_grain():
    intent=build_question_intent('Show project name and total project expenses.')
    valid='SELECT p.project_name,SUM(pe.amount) AS total_project_expenses FROM projects p JOIN project_expenses pe ON pe.project_id=p.project_id GROUP BY p.project_id'
    assert not validate_structure(valid,intent)
    assert any('grain' in e for e in validate_structure(valid.split(' GROUP BY')[0],intent))
    bad=valid.replace('SUM(pe.amount)','NULL')
    assert any('expression' in e for e in validate_structure(bad,intent))

def test_sibling_fanout_is_rejected():
    intent=build_question_intent('Show project name and total project expenses.')
    query='SELECT p.project_name,SUM(pe.amount) AS total_project_expenses FROM projects p JOIN project_expenses pe ON pe.project_id=p.project_id JOIN construction_activities ca ON ca.project_id=p.project_id GROUP BY p.project_id'
    assert any('multiplied' in e for e in validate_structure(query,intent))

def test_later_output_clause_and_coordinated_statuses():
    intent=build_question_intent('Show purchase orders containing a material, along with vendor name, ordered quantity, delivered quantity, and delivery status.')
    assert {'ordered_quantity','delivered_quantity','delivery_status'}<=intent.required_output_columns
    intent=build_question_intent('Show construction activity names and statuses.')
    assert 'activity_status' in intent.required_output_columns


def test_a3_checks_outer_filters_after_cte_where():
    from app.alpha_sql.semantic_validator import validate_required_filters
    sql="WITH x AS (SELECT project_id FROM projects WHERE project_id=1) SELECT ca.activity_name FROM x JOIN construction_activities ca ON ca.project_id=x.project_id WHERE ca.activity_status='Delayed'"
    assert not validate_required_filters(sql,"FILTERS:\n- construction_activities.activity_status = 'Delayed'")
    assert validate_required_filters(sql.replace("ca.activity_status='Delayed'","1=1"),"FILTERS:\n- construction_activities.activity_status = 'Delayed'")


def test_metadata_a3_grounding_uses_system_schema():
    from app.alpha_sql.semantic_validator import validate_required_filters
    assert not validate_required_filters("SELECT name FROM sqlite_master WHERE type='table'", "FILTERS:\n- sqlite_master.type = 'table'")

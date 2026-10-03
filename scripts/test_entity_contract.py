from dataclasses import replace
from types import SimpleNamespace
from app.alpha_sql.entity_contract import extract_entity_filters, EntityFilter, ground_entity_filters
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import unconfirmed_entity_warnings, validate_canonical_entities
import app.alpha_sql.action_executor as ae
from app.alpha_sql.retrieval_snapshot import ValueRetrievalSnapshot


def test_output_labels_do_not_retype_filter():
    filters = extract_entity_filters('For Projec Alpha Refinary Expantion, show vendor name and material name.')
    assert len(filters) == 1
    assert (filters[0].table, filters[0].column) == ('projects', 'project_name')


def test_two_entities_are_preserved():
    filters = extract_entity_filters('For projects supplied by AquaPure Sytems and having construction work handled by FoundationWorks Inda, show project name.')
    assert {(f.table, f.column) for f in filters} == {('vendors','vendor_name'), ('contractors','contractor_name')}


def test_untyped_name_does_not_borrow_output_owner():
    filters = extract_entity_filters('For Unseen Entity, show project name and vendor name.')
    assert len(filters) == 1 and filters[0].table is None


def test_owner_comes_from_schema_not_example(monkeypatch):
    import app.alpha_sql.entity_contract as ec
    monkeypatch.setattr(ec, 'entity_catalog', lambda: (('laboratories','laboratory_name'),))
    monkeypatch.setattr(ec, 'entity_values', lambda: (('laboratories','laboratory_name','Northern Research'),))
    item, = ec.extract_entity_filters('For Northern Reserch, show location.')
    assert item.table == 'laboratories'


def test_all_entities_required_with_correct_owners():
    entities = (EntityFilter('North', 'vendors','vendor_name',canonical_value='North',grounding_status='grounded'),
                EntityFilter('South','contractors','contractor_name',canonical_value='South',grounding_status='grounded'))
    assert validate_canonical_entities("SELECT * FROM vendors v WHERE v.vendor_name='North'", entities)
    assert not validate_canonical_entities("SELECT * FROM vendors v JOIN contractors c ON 1=1 WHERE v.vendor_name='North' AND c.contractor_name='South'",entities)
    assert validate_canonical_entities("SELECT * FROM vendors v WHERE v.contractor_name='South' AND v.vendor_name='North'",entities)


def _state_with_snapshot(question, error=None):
    # Value retrieval runs once before MCTS; actions read this snapshot.
    snapshot = ValueRetrievalSnapshot(question, '', (), error=error)
    return SimpleNamespace(question=question, retrieval_snapshot=snapshot)


def test_retrieval_failure_fails_closed(monkeypatch):
    # A quoted value is explicit: an ungrounded one is a hard error.
    state = _state_with_snapshot("Show vendors for project 'Unknown Facility'", error='offline')
    assert ae.validate_required_retrieved_entity_filter(state, 'SELECT * FROM vendors')


def test_ungrounded_guessed_entity_is_a_soft_warning(monkeypatch):
    # A value only guessed from loose wording lowers the score instead.
    state = _state_with_snapshot('For Project Unknown Facility, show vendor name.', error='offline')
    assert not ae.validate_required_retrieved_entity_filter(state, 'SELECT * FROM vendors')
    entities = ae.get_state_semantic_contract(state).entity_filters
    assert unconfirmed_entity_warnings('SELECT * FROM vendors', entities)


def test_state_contract_is_reused(monkeypatch):
    state = _state_with_snapshot('For Project Unknown Facility, show vendor name.')
    first = ae.get_state_semantic_contract(state)
    monkeypatch.setattr(ae, 'build_question_intent', lambda q: (_ for _ in ()).throw(AssertionError('reparsed')))
    assert ae.get_state_semantic_contract(state) is first

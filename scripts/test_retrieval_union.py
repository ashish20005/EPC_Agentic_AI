from types import SimpleNamespace
from app.value_retrieval.models import DatabaseValue
import app.value_retrieval.retriever as r


def _index(values, lsh_hits):
    return SimpleNamespace(
        values_by_id={v.value_id: v for v in values},
        query=lambda phrase: lsh_hits,
    )


def test_only_lsh_candidates_are_scored(monkeypatch):
    values=[DatabaseValue('1','labs','lab_name','Northern Research','northern research'),
            DatabaseValue('2','labs','lab_name','Southern Research','southern research'),
            DatabaseValue('3','vendors','vendor_name','Northern Reserch','northern reserch')]
    monkeypatch.setattr(r,'get_value_index',lambda:_index(values,[values[0]]))
    embedded=[]
    def fake_embeddings(phrases,candidate_values):
        embedded.extend(value.value for value in candidate_values)
        return [0.99]*len(candidate_values)
    monkeypatch.setattr(r,'calculate_embedding_similarities',fake_embeddings)
    candidates,embedding_by_id=r.retrieve_lsh_scoring_pool('Northern Reserch',['Northern Reserch'],'labs.lab_name')
    # Southern Research is not an LSH hit, so edit distance / embeddings never see it.
    assert set(candidates)=={'1'}
    assert embedded==['Northern Research']
    assert set(embedding_by_id)=={'1'}


def test_lsh_miss_returns_nothing(monkeypatch):
    values=[DatabaseValue('1','labs','lab_name','Northern Research','northern research')]
    monkeypatch.setattr(r,'get_value_index',lambda:_index(values,[]))
    monkeypatch.setattr(r,'calculate_embedding_similarities',lambda phrases,candidate_values:[0.99]*len(candidate_values))
    candidates,_=r.retrieve_lsh_scoring_pool('Northern Reserch',['Northern Reserch'],'labs.lab_name')
    assert candidates=={}


def test_embedding_failure_preserves_typo_candidates(monkeypatch):
    value=DatabaseValue('1','labs','lab_name','Northern Research','northern research')
    monkeypatch.setattr(r,'get_value_index',lambda:_index([value],[value]))
    monkeypatch.setattr(r,'calculate_embedding_similarities',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('offline')))
    result=r.retrieve_relevant_values('Northern Reserch',expected_column='labs.lab_name',raw_phrase='Northern Reserch')
    assert result and result[0].value=='Northern Research'

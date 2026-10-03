import app.api.chat as chat
from app.api.chat import ChatHistoryItem

HISTORY=[ChatHistoryItem(role='user',content='Show all vendor details.')]

def test_self_contained_outputs_bypass_history(monkeypatch):
    def forbidden(**kw): raise AssertionError('self-contained request reached resolver')
    monkeypatch.setattr(chat,'generate_chat_completion',forbidden)
    message='Show project name and approved budget where project id is 2.'
    assert chat._resolve_message_with_history(message,HISTORY)==(message,False)

def test_history_cannot_add_output(monkeypatch):
    message='Show their vendor name.'
    monkeypatch.setattr(chat,'generate_chat_completion',lambda **kw:'Show vendor name and performance rating where vendor id is 2.')
    assert chat._resolve_message_with_history(message,HISTORY)==(message,False)

def test_pronoun_resolution_preserves_projection(monkeypatch):
    message='Show their vendor name.'
    resolved='Show vendor name where vendor id is 2.'
    monkeypatch.setattr(chat,'generate_chat_completion',lambda **kw:resolved)
    assert chat._resolve_message_with_history(message,HISTORY)==(resolved,True)

def test_explicit_inherited_details_are_allowed(monkeypatch):
    resolved='Show vendor name and performance rating where vendor id is 2.'
    monkeypatch.setattr(chat,'generate_chat_completion',lambda **kw:resolved)
    assert chat._resolve_message_with_history('Show the same details for vendor id 2.',HISTORY)==(resolved,True)

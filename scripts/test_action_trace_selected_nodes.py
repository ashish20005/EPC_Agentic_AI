from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

import pytest
from app.alpha_sql import action_trace as trace
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, 'TRACE_ENABLED', True)
    monkeypatch.setattr(trace, 'LATEST_TRACE_FILE', tmp_path/'latest.log')
    monkeypatch.setattr(trace, 'SESSION_TRACE_FILE', tmp_path/'all.log')
    trace.begin_query_trace('test query')
    yield tmp_path
    trace.clear_action_trace_context()


def child(parent, action, output):
    action = ActionType(action)
    state = deepcopy(parent.state)
    state.add_reasoning_step(action, action.value, output)
    if action.value == 'A5':
        state.generated_sql = output
    if action.value == 'A6':
        state.revised_sql = output
    if action.value == 'A7':
        state.is_terminal = True
    trace.trace_action_result(parent.state, state, action, .25)
    return parent.add_child(state=state, action=action)


def emit(node, label='R1', reward=.123456):
    trace.trace_rollout_summary(label=label, phase='MCTS',
        path=[a.value for a in node.get_path_actions()],
        sql=node.state.current_sql(), execution_result=None,
        execution_error=None, reward=reward, terminal_node=node)


def test_all_seven_actions_verbatim_and_console(logs, capsys):
    trace.set_action_trace_context(label='R1', phase='MCTS')
    node=MCTSNode(ReasoningState('test query',''))
    for i in range(1,8):
        node=child(node, f'A{i}', f'actual output {i}\nNone')
    emit(node)
    text=(logs/'latest.log').read_text()
    assert 'A1 -> A2 -> A3 -> A4 -> A5 -> A6 -> A7' in text
    for i in range(1,8):
        assert f'ACTION {i}: A{i}' in text
        assert f'actual output {i}\nNone' in text
    assert 'SQL BEFORE REVISION:\nactual output 5' in text
    assert 'FINAL SQL FOR R1:\nactual output 6' in text
    assert '0.123456' in text
    assert text.index('EXACT SELECTED PATH') < text.index('ACTION 1:') < text.index('FINAL SQL FOR')
    assert 'FINAL SQL FOR R1' in capsys.readouterr().out


def test_same_path_siblings_and_reused_ancestor(logs):
    trace.set_action_trace_context(label='R1', phase='MCTS')
    root=MCTSNode(ReasoningState('test query',''))
    ancestor=child(root,'A2','selected schema')
    chosen=child(ancestor,'A5','SELECT 1')
    child(ancestor,'A5','SELECT 999')
    trace.set_action_trace_context(label='R4',phase='MCTS')
    terminal=child(deepcopy(chosen),'A7','termination output')
    emit(terminal,'R4')
    text=(logs/'latest.log').read_text()
    assert 'SELECT 999' not in text
    assert 'SELECT 1' in text and 'selected schema' in text
    assert 'CAPTURED IN: MCTS/R1' in text
    assert 'NOT CAPTURED' not in text
    assert 'ACTION 1: A2' in text and 'ACTION 2: A5' in text


def test_full_sql_and_no_fabricated_reward(logs):
    trace.set_action_trace_context(label='R1',phase='MCTS')
    sql='SELECT 1 /*'+'x'*12000+'*/'
    node=child(MCTSNode(ReasoningState('test query','')),'A5',sql)
    emit(child(node,'A7','finished'),reward=None)
    text=(logs/'latest.log').read_text()
    assert sql in text and 'N/A (controller did not supply' in text
    assert 'omitted' not in text


def test_rollout_logs_include_token_usage(logs):
    trace.set_action_trace_context(label='R2',phase='MCTS')
    node=child(MCTSNode(ReasoningState('test query','')),'A5','SELECT 1')
    emit(child(node,'A7','finished'),'R2', reward=.5)
    text=(logs/'latest.log').read_text()
    assert 'LLM TOKEN USAGE FOR R2' in text
    assert 'input_tokens=' in text
    assert 'output_tokens=' in text


def test_parallel_rollouts_sorted_and_isolated(logs):
    def worker(n):
        trace.set_action_trace_context(label=f'R{n}',phase='MCTS')
        node=child(MCTSNode(ReasoningState('test query','')),'A5',f'SELECT {n}')
        emit(child(node,'A7',f'terminated {n}'),f'R{n}')
        trace.clear_action_trace_context()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,[3,1,2]))
    text=(logs/'latest.log').read_text()
    assert text.index('ROLLOUT R1') < text.index('ROLLOUT R2') < text.index('ROLLOUT R3')
    assert text.count('FINAL SQL FOR') == 3
    trace.begin_query_trace('test query')
    assert 'FINAL SQL FOR' not in (logs/'latest.log').read_text()


def test_action_failure_is_visible_without_terminal_claim(logs,capsys):
    trace.set_action_trace_context(label='R2',phase='MCTS')
    trace.trace_action_error(ReasoningState('test query',''),ActionType('A5'),.25,ValueError('actual error'))
    text=(logs/'all.log').read_text()
    assert 'ACTION FAILED: A5' in text and 'actual error' in text
    assert 'FINAL SQL FOR' not in text
    assert 'ACTION FAILED: A5' in capsys.readouterr().out

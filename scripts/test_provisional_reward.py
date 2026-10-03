from types import SimpleNamespace

import app.alpha_sql.reward as reward


def _node(answer):
    state = SimpleNamespace(
        answer=answer,
        execution_error=None,
        execution_result={"success": True},
        current_sql=lambda: "SELECT 1",
    )
    return SimpleNamespace(is_terminal=True, state=state)


def _patch(monkeypatch, semantic=1.0):
    monkeypatch.setattr(reward, "execution_result_is_valid", lambda result: True)
    monkeypatch.setattr(
        reward,
        "calculate_semantic_quality_score",
        lambda state: (semantic, []),
    )
    monkeypatch.setattr(
        reward,
        "get_result_fingerprint",
        lambda node: node.state.answer,
    )


def test_first_rollout_does_not_agree_with_itself(monkeypatch):
    _patch(monkeypatch)
    node = _node("A")
    score = reward.calculate_provisional_rollout_reward(node, [node])
    expected = reward.combine_runtime_reward(
        1.0, reward.PROVISIONAL_NO_PEER_CONSISTENCY
    )
    assert score == expected
    assert score < reward.combine_runtime_reward(1.0, 1.0)


def test_consistency_counts_other_rollouts_only(monkeypatch):
    _patch(monkeypatch)
    earlier = [_node("A"), _node("B"), _node("B")]
    node = _node("A")
    score = reward.calculate_provisional_rollout_reward(node, [*earlier, node])
    # One of three OTHER rollouts agrees -> C = 1/3 (self-inclusion gave 2/4).
    assert score == reward.combine_runtime_reward(1.0, 1 / 3)


def test_full_disagreement_scores_below_no_evidence(monkeypatch):
    _patch(monkeypatch)
    node = _node("A")
    alone = reward.calculate_provisional_rollout_reward(node, [node])
    outvoted = reward.calculate_provisional_rollout_reward(
        node, [_node("B"), _node("B"), node]
    )
    agreed = reward.calculate_provisional_rollout_reward(
        node, [_node("A"), _node("A"), node]
    )
    assert outvoted < alone < agreed

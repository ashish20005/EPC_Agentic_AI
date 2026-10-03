import unittest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.controller import is_valid_real_execution_result
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.reward import (
    calculate_provisional_rollout_reward,
    calculate_semantic_quality_score,
    execution_result_is_valid,
)
from app.alpha_sql.state import ReasoningState


def execution_result(grounding_status, grounding_success):
    return {
        "success": True,
        "semantic_success": True,
        "semantic_errors": [],
        "semantic_quality_score": 1.0,
        "value_grounding_status": grounding_status,
        "value_grounding_success": grounding_success,
        "value_grounding_errors": [],
        "columns": ["id"],
        "rows": [[1]],
    }


class RewardGroundingStatusTests(unittest.TestCase):
    def test_not_required_grounding_is_valid_and_gets_reward(self):
        result = execution_result("not_required", None)
        state = ReasoningState("Show every row", "sample_table")
        state.generated_sql = "SELECT * FROM sample_table"
        state.execution_result = result
        state.is_terminal = True
        node = MCTSNode(state=state, action=ActionType.TERMINATION)

        self.assertTrue(execution_result_is_valid(result))
        self.assertTrue(is_valid_real_execution_result(result))
        self.assertEqual(calculate_semantic_quality_score(state)[0], 1.0)
        self.assertGreater(calculate_provisional_rollout_reward(node), 0.0)

    def test_required_grounding_failure_remains_invalid(self):
        result = execution_result("required_not_found", False)

        self.assertFalse(execution_result_is_valid(result))
        self.assertFalse(is_valid_real_execution_result(result))

    def test_none_without_not_required_status_remains_invalid(self):
        result = execution_result("unknown", None)

        self.assertFalse(execution_result_is_valid(result))
        self.assertFalse(is_valid_real_execution_result(result))


if __name__ == "__main__":
    unittest.main()

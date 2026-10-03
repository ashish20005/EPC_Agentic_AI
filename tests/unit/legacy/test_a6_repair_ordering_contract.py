"""
Ported from scripts/test_a6_repair_ordering_contract.py (plan step 0.7).

Checks the A6 (SQL revision) prompt removes unrequested ordering but keeps required ranking.
"""

import pytest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.prompts import get_action_prompt

pytestmark = pytest.mark.unit


def test_a6_removes_unrequested_ordering():
    prompt = get_action_prompt(ActionType.SQL_REVISION)

    assert "Preserve ORDER BY and LIMIT only when" in prompt
    assert "REMOVE any ORDER BY or LIMIT" in prompt
    assert "Do not keep sorting merely because" in prompt
    assert "does NOT itself imply ORDER BY" in prompt


def test_a6_keeps_required_ranking_behavior():
    prompt = get_action_prompt(ActionType.SQL_REVISION)

    assert 'For "project spent the most", use:' in prompt
    assert "ORDER BY SUM(...) DESC" in prompt
    assert "+ LIMIT 1" in prompt


def test_a6_contains_unsorted_repair_example():
    prompt = get_action_prompt(ActionType.SQL_REVISION)

    assert "Example of removing unrequested ordering:" in prompt
    assert "Show each project with its approved budget." in prompt
    assert "The failed query's ORDER BY is removed" in prompt


def test_a5_guard_is_still_present():
    prompt = get_action_prompt(ActionType.SQL_GENERATION)

    assert "If no ordering is requested, do not invent an ORDER BY clause" in prompt

"""Per-search state lives in SearchContext (plan step 2.4)."""

import pytest

from app.alpha_sql.scoring import reward_cache
from app.alpha_sql.action_handlers import support_plan
from app.alpha_sql.context import begin_search, current_search_context

pytestmark = pytest.mark.unit


def test_a_new_search_starts_with_empty_caches():
    current_search_context().reward_cache["k"] = 1.0
    current_search_context().action_response_cache[("k",)] = "x"

    ctx = begin_search(deadline_monotonic=123.0)

    assert ctx is current_search_context()
    assert ctx.deadline_monotonic == 123.0
    assert ctx.reward_cache == {}
    assert ctx.reward_sample_details == {}
    assert ctx.action_response_cache == {}
    assert ctx.shared_support_plan_cache == {}
    assert ctx.shared_support_plan_failed_keys == set()


def test_clear_functions_clear_the_current_search():
    ctx = begin_search()
    ctx.reward_cache["k"] = 1.0
    ctx.reward_sample_details["k"] = []
    ctx.action_response_cache[("k",)] = "x"
    ctx.shared_support_plan_cache[("q", "s", "v")] = {}
    ctx.shared_support_plan_failed_keys.add(("q", "s", "v"))

    reward_cache.clear_reward_cache()
    support_plan.clear_intermediate_action_cache()

    assert ctx.reward_cache == {} and ctx.reward_sample_details == {}
    assert ctx.action_response_cache == {}
    assert ctx.shared_support_plan_cache == {}
    assert ctx.shared_support_plan_failed_keys == set()

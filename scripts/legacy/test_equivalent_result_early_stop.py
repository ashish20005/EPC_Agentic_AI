from types import SimpleNamespace

from app.alpha_sql.controller import should_stop_complex_search_early
from app.alpha_sql.state import ReasoningState


def make_node(
    *,
    question: str,
    sql: str,
    rows: list[dict],
    columns: list[str],
    quality: float = 1.0,
):
    state = ReasoningState(
        question=question,
        database_schema="",
        generated_sql=sql,
        execution_result={
            "success": True,
            "message": "Query executed successfully.",
            "sql": sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "semantic_success": True,
            "semantic_errors": [],
            "semantic_warnings": [],
            "semantic_quality_score": quality,
            "value_grounding_success": True,
            "value_grounding_errors": [],
        },
        execution_error=None,
    )

    return SimpleNamespace(
        state=state,
        is_terminal=True,
    )


def test_unordered_equivalent_results_trigger_early_stop():
    question = "What are the names of all vendors?"

    direct = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    # Cosmetic alias only: normalize_sql() should intentionally collapse this
    # with the direct form, so this is NOT independent evidence by itself.
    cosmetic_alias = make_node(
        question=question,
        sql="SELECT v.vendor_name FROM vendors AS v",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    # Genuine structurally different SQL formulation.
    cte_form = make_node(
        question=question,
        sql=(
            "WITH vendor_rows AS ("
            "SELECT vendor_name FROM vendors"
            ") "
            "SELECT vendor_name FROM vendor_rows"
        ),
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    different_answer_1 = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors WHERE vendor_id = 1",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    different_answer_2 = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors WHERE vendor_id = 2",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    should_stop, reason = should_stop_complex_search_early(
        [
            direct,
            cosmetic_alias,
            cte_form,
            different_answer_1,
            different_answer_2,
        ],
        completed_rollouts=5,
        requested_rollouts=12,
    )

    assert should_stop is True, reason
    assert "matching=3/5" in reason
    assert "distinct_sql=2" in reason


def test_three_cosmetic_variants_alone_are_not_independent_evidence():
    question = "What are the names of all vendors?"

    nodes = [
        make_node(
            question=question,
            sql="SELECT vendor_name FROM vendors",
            columns=["vendor_name"],
            rows=[
                {"vendor_name": "AquaPure Systems"},
                {"vendor_name": "BuildSteel Industries"},
            ],
        ),
        make_node(
            question=question,
            sql="SELECT v.vendor_name FROM vendors AS v",
            columns=["vendor_name"],
            rows=[
                {"vendor_name": "BuildSteel Industries"},
                {"vendor_name": "AquaPure Systems"},
            ],
        ),
        make_node(
            question=question,
            sql="SELECT vendors.vendor_name FROM vendors",
            columns=["vendor_name"],
            rows=[
                {"vendor_name": "AquaPure Systems"},
                {"vendor_name": "BuildSteel Industries"},
            ],
        ),
        make_node(
            question=question,
            sql="SELECT vendor_name FROM vendors WHERE vendor_id = 1",
            columns=["vendor_name"],
            rows=[{"vendor_name": "AquaPure Systems"}],
        ),
        make_node(
            question=question,
            sql="SELECT vendor_name FROM vendors WHERE vendor_id = 2",
            columns=["vendor_name"],
            rows=[{"vendor_name": "BuildSteel Industries"}],
        ),
    ]

    should_stop, reason = should_stop_complex_search_early(
        nodes,
        completed_rollouts=5,
        requested_rollouts=12,
    )

    assert should_stop is False
    assert reason == "needs-more-independent-evidence"


def test_explicit_order_difference_does_not_create_false_consensus():
    question = "List vendor names ordered alphabetically."

    asc_1 = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors ORDER BY vendor_name ASC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    asc_2 = make_node(
        question=question,
        sql="SELECT v.vendor_name FROM vendors AS v ORDER BY v.vendor_name ASC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
            {"vendor_name": "BuildSteel Industries"},
        ],
    )

    desc_1 = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors ORDER BY vendor_name DESC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    desc_2 = make_node(
        question=question,
        sql="SELECT v.vendor_name FROM vendors AS v ORDER BY v.vendor_name DESC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "BuildSteel Industries"},
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    third_answer = make_node(
        question=question,
        sql="SELECT vendor_name FROM vendors WHERE vendor_id = 1 ORDER BY vendor_name ASC",
        columns=["vendor_name"],
        rows=[
            {"vendor_name": "AquaPure Systems"},
        ],
    )

    should_stop, reason = should_stop_complex_search_early(
        [asc_1, asc_2, desc_1, desc_2, third_answer],
        completed_rollouts=5,
        requested_rollouts=12,
    )

    assert should_stop is False
    assert reason in {
        "insufficient-result-agreement",
        "agreement-ratio-too-low",
    }


def main():
    test_unordered_equivalent_results_trigger_early_stop()
    print("PASS: equivalent unordered answers + genuine SQL diversity trigger early-stop")

    test_three_cosmetic_variants_alone_are_not_independent_evidence()
    print("PASS: cosmetic SQL variants do not fake independent evidence")

    test_explicit_order_difference_does_not_create_false_consensus()
    print("PASS: explicit ordering remains order-sensitive")

    print("Equivalent-result early-stop tests: 3/3 passed")


if __name__ == "__main__":
    main()

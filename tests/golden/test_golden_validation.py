"""
Golden snapshots for the semantic validator (plan step 0.5).

``validate_sql_semantics`` decides whether a candidate SQL still answers the
user question (valid flag, errors, warnings, quality score). That outcome
feeds the reward and the ranking, so it is a frozen contract.

Snapshots in this file:

* ``validation__mined_pairs``: ``validate_sql_semantics`` and
  ``calculate_semantic_quality`` for the (question, SQL, identified_values)
  cases that the legacy ``scripts/test_*.py`` files really use. The cases are
  copied into ``MINED_CASES`` at the bottom of this file so the snapshot does
  not depend on the legacy scripts (they move in step 0.7).
* ``validation__corpus_sql``: every corpus SQL validated against one of five
  fixed corpus questions (round robin). Validation reads the live schema on
  every call (~0.25 s), so a full cross product would be too slow.
* ``validation__sql_structure``: the pure SQL-parsing helpers for every
  corpus and mined SQL.
* ``validation__text_helpers``: ``normalize_text`` and
  ``extract_filter_requirements``.
* ``validation__deterministic_builders``: the deterministic SQL builders
  (schema-wide lookup, project/expense/vendor projection, full-row wildcard
  constraint and forcing) per corpus question and per mined case.

Runtime note: most of the time is spent in ``build_question_intent``, which
the validator calls many times per SQL. The file takes about a minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.alpha_sql.validation import quality
from app.alpha_sql.validation.rules import filters
from app.alpha_sql.validation.rules import projection
from app.alpha_sql.validation.rules import schema_lookup
from app.alpha_sql.validation.rules import wildcards
from app.alpha_sql.validation import sql_relations
from app.alpha_sql.validation import sql_structure
from app.alpha_sql.validation import validator
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"

# Five corpus questions with different intents (aggregation, ratio ranking,
# simple filter, multi-table delivery, full-row details). Each corpus SQL is
# validated against one of them.
CROSS_QUESTIONS = [
    "What is the total expense for each project?",
    "Which project has spent the highest percentage of its approved budget?",
    "Show all active projects.",
    "Which materials have not been fully delivered? Show project, PO, vendor, "
    "ordered quantity, delivered quantity and remaining quantity.",
    'Show me all the details of the vendor whose vendor name is "ElectroTech Systems".',
]


def load_corpus() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def call_safely(function, *args):
    """Return the function result, or a description of the exception."""

    try:
        return function(*args)
    except Exception as error:  # noqa: BLE001 - we snapshot the failure itself
        return {"raised": f"{type(error).__name__}: {error}"}


def unique(values):
    """Keep the first occurrence of each value, in order."""

    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def all_sql_texts() -> list[str]:
    corpus_sql = load_corpus()["sql"]
    mined_sql = [case["sql"] for case in MINED_CASES]
    return unique(corpus_sql + mined_sql)


def corpus_sql_pairs() -> list[tuple[str, str]]:
    """Pair corpus SQL number i with CROSS_QUESTIONS[i % 5]."""

    corpus_sql = load_corpus()["sql"]
    return [
        (CROSS_QUESTIONS[index % len(CROSS_QUESTIONS)], sql)
        for index, sql in enumerate(corpus_sql)
    ]


def validate(sql: str, question: str, identified_values: str | None):
    return call_safely(
        validator.validate_sql_semantics,
        sql,
        question,
        identified_values,
    )


def describe_sql_structure(sql: str) -> dict:
    select_clause = call_safely(sql_structure.extract_select_clause, sql)

    if isinstance(select_clause, str):
        expressions = call_safely(sql_structure.split_select_expressions, select_clause)
    else:
        expressions = None

    if isinstance(expressions, list):
        per_expression = [
            {
                "expression": expression,
                "strip_table_qualifier": call_safely(
                    sql_structure.strip_table_qualifier, expression
                ),
                "normalize_select_expression": call_safely(
                    sql_structure.normalize_select_expression, expression
                ),
            }
            for expression in expressions
        ]
    else:
        per_expression = expressions

    return {
        "normalize_text": call_safely(sql_structure.normalize_sql_fragment, sql),
        "extract_select_clause": select_clause,
        "split_select_expressions": per_expression,
        "extract_where_clause": call_safely(sql_structure.extract_where_clause, sql),
        "extract_order_by_clause": call_safely(sql_structure.extract_order_by_clause, sql),
        "extract_group_by_clause": call_safely(sql_structure.extract_group_by_clause, sql),
        "extract_simple_selected_columns": call_safely(
            sql_structure.extract_simple_selected_columns, sql
        ),
        "extract_derived_selected_output_aliases": call_safely(
            sql_structure.extract_derived_selected_output_aliases, sql
        ),
        "extract_cte_names": call_safely(sql_structure.extract_cte_names, sql),
        "extract_referenced_tables": call_safely(sql_structure.extract_referenced_tables, sql),
        "extract_table_aliases": call_safely(sql_structure.extract_table_aliases, sql),
        "extract_derived_relation_sources": call_safely(
            sql_relations.extract_derived_relation_sources, sql
        ),
        "extract_cte_relation_sources": call_safely(
            sql_relations.extract_cte_relation_sources, sql
        ),
        "extract_qualified_column_equalities": call_safely(
            sql_relations.extract_qualified_column_equalities, sql
        ),
    }


def describe_question_builders(question: str, identified_values=None) -> dict:
    """Builders that depend only on the question (and identified values)."""

    return {
        "build_schema_wide_column_lookup_sql": call_safely(
            schema_lookup.build_schema_wide_column_lookup_sql, question, identified_values
        ),
        "build_schema_wide_column_lookup_statements": call_safely(
            schema_lookup.build_schema_wide_column_lookup_statements, question, identified_values
        ),
        "build_project_expense_vendor_projection_sql": call_safely(
            projection.build_project_expense_vendor_projection_sql, question
        ),
        "infer_full_row_wildcard_tables": call_safely(
            wildcards.infer_full_row_wildcard_tables, question, identified_values
        ),
        "build_full_row_wildcard_constraint": call_safely(
            wildcards.build_full_row_wildcard_constraint, question, identified_values
        ),
    }


def describe_sql_builders(question: str, sql: str, identified_values=None) -> dict:
    """Builders that also look at a candidate SQL."""

    return {
        "question": question,
        "sql": sql,
        "identified_values": identified_values,
        "infer_full_row_wildcard_tables": call_safely(
            wildcards.infer_full_row_wildcard_tables, question, identified_values, sql
        ),
        "build_full_row_wildcard_constraint": call_safely(
            wildcards.build_full_row_wildcard_constraint, question, identified_values, sql
        ),
        "force_full_row_wildcard_projection": call_safely(
            wildcards.force_full_row_wildcard_projection, sql, question, identified_values
        ),
    }


def test_validate_mined_pairs():
    results = []
    for case in MINED_CASES:
        sql = case["sql"]
        question = case["question"]
        identified_values = case["identified_values"]
        results.append(
            {
                "source": case["source"],
                "question": question,
                "sql": sql,
                "identified_values": identified_values,
                "validate_sql_semantics": validate(sql, question, identified_values),
                "calculate_semantic_quality": call_safely(
                    quality.calculate_semantic_quality,
                    sql,
                    question,
                    identified_values,
                ),
            }
        )
    assert_golden("validation__mined_pairs", results)


def test_validate_corpus_sql():
    results = [
        {
            "question": question,
            "sql": sql,
            "validate_sql_semantics": validate(sql, question, None),
        }
        for question, sql in corpus_sql_pairs()
    ]
    assert_golden("validation__corpus_sql", results)


def test_sql_structure_helpers():
    results = {sql: describe_sql_structure(sql) for sql in all_sql_texts()}
    assert_golden("validation__sql_structure", results)


def test_text_helpers():
    questions = load_corpus()["questions"]
    identified_values = unique(
        case["identified_values"]
        for case in MINED_CASES
        if case["identified_values"] is not None
    )
    results = {
        "normalize_text": {
            question: call_safely(sql_structure.normalize_sql_fragment, question)
            for question in questions
        },
        "normalize_text_none": call_safely(
            sql_structure.normalize_sql_fragment, None
        ),
        "extract_filter_requirements": {
            values: call_safely(filters.extract_filter_requirements, values)
            for values in identified_values
        },
        "extract_filter_requirements_none": call_safely(
            filters.extract_filter_requirements, None
        ),
    }
    assert_golden("validation__text_helpers", results)


def test_deterministic_builders():
    questions = load_corpus()["questions"]
    per_question = {
        question: describe_question_builders(question) for question in questions
    }

    mined_with_values = unique(
        (case["question"], case["identified_values"])
        for case in MINED_CASES
        if case["identified_values"] is not None
    )
    per_question_with_values = [
        {
            "question": question,
            "identified_values": identified_values,
            **describe_question_builders(question, identified_values),
        }
        for question, identified_values in mined_with_values
    ]

    # SQL-dependent builders only for the mined cases: they carry realistic
    # identified values, and build_question_intent is too slow to repeat for
    # every corpus SQL as well.
    cases = unique(
        (case["question"], case["sql"], case["identified_values"])
        for case in MINED_CASES
    )
    per_case = [
        describe_sql_builders(question, sql, identified_values)
        for question, sql, identified_values in cases
    ]

    assert_golden(
        "validation__deterministic_builders",
        {
            "per_question": per_question,
            "per_question_with_identified_values": per_question_with_values,
            "per_case": per_case,
        },
    )


# ---------------------------------------------------------------------------
# Inputs mined from the legacy scripts/test_*.py files (every call those
# scripts make to validate_sql_semantics / calculate_semantic_quality).
# "source" names the script each case came from. Keep this list as data:
# do not edit a case without approval, it would change the snapshot.
# ---------------------------------------------------------------------------

MINED_CASES = [
    {
        "source": "test_aggregate_filter_runtime",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "SELECT p.project_name\n    FROM projects p\n    JOIN project_expenses pe\n      ON p.project_id = pe.project_id\nGROUP BY projects.project_id, projects.project_name\nHAVING SUM(pe.amount) > p.approved_budget * 0.8",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_aggregate_filter_runtime",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "SELECT p.project_name\n    FROM projects p\n    JOIN (\n        SELECT project_id, SUM(amount) AS total_expenses\n        FROM project_expenses\n        GROUP BY project_id\n    ) s ON p.project_id = s.project_id\n    WHERE s.total_expenses > p.approved_budget * 0.8",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_aggregate_filter_runtime",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "\n    SELECT p.project_name\n    FROM projects p\n    JOIN (\n        SELECT project_id, SUM(amount) AS total_expenses\n        FROM project_expenses\n        GROUP BY project_id\n    ) s ON p.project_id = s.project_id\n    WHERE s.total_expenses > p.approved_budget * 0.8\n    ",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_aggregate_filter_runtime",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "\n    SELECT p.project_name\n    FROM projects p\n    JOIN project_expenses pe\n      ON p.project_id = pe.project_id\n    WHERE pe.amount > p.approved_budget * 0.8\n    ",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_aggregate_filter_runtime",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "\n    SELECT p.project_name\n    FROM projects p\n    JOIN project_expenses pe\n      ON p.project_id = pe.project_id\n    GROUP BY p.project_id, p.project_name\n    HAVING SUM(pe.amount) >\n           (SELECT approved_budget FROM projects) * 0.8\n    ",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_all_details_projection",
        "question": 'Show me all the details of the vendor whose vendor name is "ElectroTech Systems".',
        "sql": "SELECT vendor_name FROM vendors WHERE vendor_name = 'ElectroTech Systems'",
        "identified_values": "vendor_name = 'ElectroTech Systems'",
    },
    {
        "source": "test_all_details_projection",
        "question": 'Show me all the details of the vendor whose vendor name is "ElectroTech Systems".',
        "sql": "SELECT vendor_id, vendor_name, vendor_category, contact_email, performance_rating FROM vendors WHERE vendor_name = 'ElectroTech Systems'",
        "identified_values": "vendor_name = 'ElectroTech Systems'",
    },
    {
        "source": "test_all_details_projection",
        "question": 'Show me all the details of the vendor whose vendor name is "ElectroTech Systems".',
        "sql": "SELECT * FROM vendors WHERE vendor_name = 'ElectroTech Systems'",
        "identified_values": "vendor_name = 'ElectroTech Systems'",
    },
    {
        "source": "test_all_details_projection",
        "question": 'Show me all the details of the vendor whose vendor name is "ElectroTech Systems".',
        "sql": "SELECT v.* FROM vendors AS v WHERE v.vendor_name = 'ElectroTech Systems'",
        "identified_values": "vendor_name = 'ElectroTech Systems'",
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values of Kerala Petrochemicals Ltd inside the database",
        "sql": "SELECT project_name FROM projects WHERE client_name = 'Kerala Petrochemicals Ltd'",
        "identified_values": "client_name = 'Kerala Petrochemicals Ltd'",
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values of Kerala Petrochemicals Ltd inside the database",
        "sql": "SELECT project_name, approved_budget FROM projects WHERE client_name = 'Kerala Petrochemicals Ltd'",
        "identified_values": "client_name = 'Kerala Petrochemicals Ltd'",
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values of Kerala Petrochemicals Ltd inside the database",
        "sql": "SELECT * FROM projects WHERE client_name = 'Kerala Petrochemicals Ltd'",
        "identified_values": "client_name = 'Kerala Petrochemicals Ltd'",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id = 2 are the same from the database",
        "sql": "SELECT construction_activities.* FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id WHERE construction_activities.contractor_id = 2",
        "identified_values": "contractor_id = 2",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id = 2 are the same from the database",
        "sql": "SELECT contractors.* FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id WHERE contractors.contractor_id = 2",
        "identified_values": "contractor_id = 2",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id = 2 are the same from the database",
        "sql": "SELECT * FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id WHERE contractors.contractor_id = 2",
        "identified_values": "contractor_id = 2",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id = 2 are the same from the database",
        "sql": "SELECT construction_activities.*, contractors.* FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id WHERE construction_activities.contractor_id = 2",
        "identified_values": "contractor_id = 2",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id = 2 are the same from the database",
        "sql": "SELECT ca.*, c.* FROM construction_activities AS ca JOIN contractors AS c ON ca.contractor_id = c.contractor_id WHERE c.contractor_id = 2",
        "identified_values": "contractor_id = 2",
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id are the same from the database",
        "sql": "SELECT * FROM construction_activities WHERE contractor_id = contractor_id",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id are the same from the database",
        "sql": "SELECT construction_activities.* FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "from tables construction_activities and contractors get me all values whose contractor_id are the same from the database",
        "sql": "SELECT construction_activities.*, contractors.* FROM construction_activities JOIN contractors ON construction_activities.contractor_id = contractors.contractor_id",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values of tables column values whose project_id is 1",
        "sql": "SELECT * FROM projects WHERE project_id = 1",
        "identified_values": "project_id = 1",
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values of tables column values whose project_id is 1",
        "sql": 'SELECT * FROM "construction_activities" WHERE "project_id" = 1;\n\nSELECT * FROM "project_expenses" WHERE "project_id" = 1;\n\nSELECT * FROM "project_milestones" WHERE "project_id" = 1;\n\nSELECT * FROM "projects" WHERE "project_id" = 1;\n\nSELECT * FROM "purchase_orders" WHERE "project_id" = 1;',
        "identified_values": "project_id = 1",
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT vendors.* FROM vendors JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id JOIN projects ON project_expenses.project_id = projects.project_id WHERE vendors.vendor_id = 6 AND projects.project_id = 2 AND project_expenses.amount = 8700000",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT * FROM vendors WHERE vendor_id = 6",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT vendors.* FROM vendors JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id JOIN projects ON project_expenses.project_id = projects.project_id WHERE projects.project_id = 2 AND project_expenses.amount = 8700000 AND vendors.vendor_id = 6",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT projects.*, project_expenses.*, purchase_orders.*, vendors.* FROM projects JOIN project_expenses ON project_expenses.project_id = projects.project_id JOIN purchase_orders ON purchase_orders.project_id = projects.project_id JOIN vendors ON purchase_orders.vendor_id = vendors.vendor_id WHERE projects.project_id = 2 AND project_expenses.amount = 8700000 AND vendors.vendor_id = 6",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT p.*, pe.*, po.*, v.* FROM projects AS p JOIN project_expenses AS pe ON pe.project_id = p.project_id JOIN purchase_orders AS po ON po.project_id = p.project_id JOIN vendors AS v ON po.vendor_id = v.vendor_id WHERE p.project_id = 2 AND pe.amount = 8700000 AND v.vendor_id = 6",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me expense_catogery , expense date and location from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT pe.expense_category, pe.expense_date, p.location\nFROM project_expenses AS pe\nJOIN projects AS p ON pe.project_id = p.project_id\nWHERE p.project_id = 2\n  AND pe.amount = 8700000\n  AND EXISTS (\n      SELECT 1\n      FROM purchase_orders AS po\n      WHERE po.project_id = p.project_id\n        AND po.vendor_id = 6\n  )",
        "identified_values": None,
    },
    {
        "source": "test_all_details_projection",
        "question": "show me expense_catogery , expense date and location from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
        "sql": "SELECT project_expenses.expense_category, project_expenses.expense_date, projects.location, vendors.vendor_name FROM project_expenses JOIN projects ON project_expenses.project_id = projects.project_id JOIN purchase_orders ON projects.project_id = purchase_orders.project_id JOIN vendors ON purchase_orders.vendor_id = vendors.vendor_id WHERE projects.project_id = 2 AND project_expenses.amount = 8700000 AND vendors.vendor_id = 6",
        "identified_values": None,
    },
    {
        "source": "test_completion_filter_projection",
        "question": "give me contractor name and specilisation for completion percent is 100",
        "sql": "SELECT DISTINCT\n    c.contractor_name,\n    c.specialisation\nFROM contractors AS c\nJOIN construction_activities AS ca\n    ON ca.contractor_id = c.contractor_id\nWHERE ca.completion_percentage = 100;",
        "identified_values": None,
    },
    {
        "source": "test_completion_filter_projection",
        "question": "give me contractor name and specilisation for completion percent is 100",
        "sql": "SELECT\n    c.contractor_name,\n    c.specialisation\nFROM contractors AS c\nJOIN construction_activities AS ca\n    ON ca.contractor_id = c.contractor_id\nWHERE ca.completion_percentage = 100;",
        "identified_values": None,
    },
    {
        "source": "test_completion_filter_projection",
        "question": "give me contractor name and specilisation for completion percent is 100",
        "sql": "SELECT DISTINCT\n    c.contractor_name,\n    c.specialisation,\n    ca.completion_percentage\nFROM contractors AS c\nJOIN construction_activities AS ca\n    ON ca.contractor_id = c.contractor_id\nWHERE ca.completion_percentage = 100;",
        "identified_values": None,
    },
    {
        "source": "test_complex_canonical_queries",
        "question": "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        "sql": "SELECT\n    p.project_name,\n    SUM(pe.amount) AS total_expenses,\n    p.approved_budget,\n    ROUND(SUM(pe.amount) * 100.0 / NULLIF(p.approved_budget, 0), 2) AS percentage_spent\nFROM projects p\nJOIN project_expenses pe ON p.project_id = pe.project_id\nGROUP BY p.project_id, p.project_name, p.approved_budget\nORDER BY total_expenses DESC\nLIMIT 1;",
        "identified_values": None,
    },
    {
        "source": "test_complex_canonical_queries",
        "question": "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        "sql": "WITH project_totals AS (\n    SELECT\n        p.project_id,\n        p.project_name,\n        p.approved_budget,\n        SUM(pe.amount) AS total_expenses\n    FROM projects p\n    JOIN project_expenses pe ON p.project_id = pe.project_id\n    GROUP BY p.project_id, p.project_name, p.approved_budget\n)\nSELECT\n    project_name,\n    total_expenses,\n    approved_budget,\n    ROUND(total_expenses * 100.0 / NULLIF(approved_budget, 0), 2) AS percentage_spent\nFROM project_totals\nORDER BY total_expenses DESC\nLIMIT 1;",
        "identified_values": None,
    },
    {
        "source": "test_complex_canonical_queries",
        "question": "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        "sql": "WITH ranked_projects AS (\n    SELECT\n        p.project_name,\n        p.approved_budget,\n        SUM(pe.amount) AS total_expenses,\n        ROW_NUMBER() OVER (ORDER BY SUM(pe.amount) DESC) AS expense_rank\n    FROM projects p\n    JOIN project_expenses pe ON p.project_id = pe.project_id\n    GROUP BY p.project_id, p.project_name, p.approved_budget\n)\nSELECT\n    project_name,\n    total_expenses,\n    approved_budget,\n    ROUND(total_expenses * 100.0 / NULLIF(approved_budget, 0), 2) AS percentage_spent\nFROM ranked_projects\nWHERE expense_rank = 1;",
        "identified_values": None,
    },
    {
        "source": "test_complex_canonical_queries",
        "question": "For each project, show the approved budget, total recorded expenses, remaining budget, and percentage of the approved budget already spent. Order the projects from highest percentage spent to lowest.",
        "sql": "WITH expense_totals AS (\n    SELECT\n        project_id,\n        SUM(amount) AS total_expenses\n    FROM project_expenses\n    GROUP BY project_id\n)\nSELECT\n    p.project_name,\n    p.approved_budget,\n    COALESCE(et.total_expenses, 0) AS total_expenses,\n    p.approved_budget - COALESCE(et.total_expenses, 0) AS remaining_budget,\n    ROUND(COALESCE(et.total_expenses, 0) * 100.0 / NULLIF(p.approved_budget, 0), 2) AS percentage_spent\nFROM projects p\nLEFT JOIN expense_totals et ON p.project_id = et.project_id\nORDER BY percentage_spent DESC;",
        "identified_values": None,
    },
    {
        "source": "test_delivery_confidence_fix",
        "question": "Identify active projects that currently have procurement-related delivery problems. For each project, show the project name, affected purchase order, material, ordered quantity, delivered quantity, expected delivery date, actual delivery date and delivery status.",
        "sql": "SELECT\n    projects.project_name,\n    purchase_orders.po_number,\n    materials.material_name,\n    purchase_order_items.ordered_quantity,\n    COALESCE(SUM(material_deliveries.delivered_quantity), 0) AS delivered_quantity,\n    purchase_orders.expected_delivery_date,\n    material_deliveries.actual_delivery_date,\n    material_deliveries.delivery_status\nFROM projects\nJOIN purchase_orders\n    ON purchase_orders.project_id = projects.project_id\nJOIN purchase_order_items\n    ON purchase_order_items.po_id = purchase_orders.po_id\nJOIN materials\n    ON materials.material_id = purchase_order_items.material_id\nLEFT JOIN material_deliveries\n    ON material_deliveries.po_item_id = purchase_order_items.po_item_id\nWHERE projects.project_status = 'Active'\nAND purchase_orders.po_status = 'Partially Delivered'\nGROUP BY\n    projects.project_name,\n    purchase_orders.po_number,\n    materials.material_name,\n    purchase_order_items.ordered_quantity,\n    purchase_orders.expected_delivery_date,\n    material_deliveries.actual_delivery_date,\n    material_deliveries.delivery_status,\n    purchase_order_items.po_item_id;",
        "identified_values": None,
    },
    {
        "source": "test_delivery_problem_semantics",
        "question": "Identify active projects that currently have procurement-related delivery problems. For each project, show the project name, affected purchase order, material, ordered quantity, delivered quantity, expected delivery date, actual delivery date and delivery status.",
        "sql": "WITH delivery_totals AS (\n    SELECT\n        po_item_id,\n        SUM(delivered_quantity) AS delivered_quantity,\n        MAX(actual_delivery_date) AS actual_delivery_date,\n        MAX(delivery_status) AS delivery_status\n    FROM material_deliveries\n    GROUP BY po_item_id\n)\nSELECT\n    p.project_name,\n    po.po_number,\n    m.material_name,\n    poi.ordered_quantity,\n    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,\n    po.expected_delivery_date,\n    dt.actual_delivery_date,\n    dt.delivery_status\nFROM projects p\nJOIN purchase_orders po\n    ON po.project_id = p.project_id\nJOIN purchase_order_items poi\n    ON poi.po_id = po.po_id\nJOIN materials m\n    ON m.material_id = poi.material_id\nLEFT JOIN delivery_totals dt\n    ON dt.po_item_id = poi.po_item_id\nWHERE p.project_status = 'Active'\n  AND COALESCE(dt.delivered_quantity, 0) < poi.ordered_quantity\n  AND (\n        po.expected_delivery_date <= DATE('now')\n        OR dt.delivery_status IN ('Delayed', 'Partially Delivered')\n      );",
        "identified_values": None,
    },
    {
        "source": "test_delivery_problem_semantics",
        "question": "Identify active projects that currently have procurement-related delivery problems. For each project, show the project name, affected purchase order, material, ordered quantity, delivered quantity, expected delivery date, actual delivery date and delivery status.",
        "sql": "SELECT\n    p.project_name,\n    po.po_number,\n    m.material_name,\n    poi.ordered_quantity,\n    COALESCE(md_total.delivered_quantity, 0) AS delivered_quantity,\n    po.expected_delivery_date,\n    md.actual_delivery_date,\n    md.delivery_status\nFROM projects p\nJOIN purchase_orders po\n    ON po.project_id = p.project_id\nJOIN purchase_order_items poi\n    ON poi.po_id = po.po_id\nJOIN materials m\n    ON m.material_id = poi.material_id\nLEFT JOIN (\n    SELECT\n        po_item_id,\n        SUM(delivered_quantity) AS delivered_quantity\n    FROM material_deliveries\n    GROUP BY po_item_id\n) md_total\n    ON md_total.po_item_id = poi.po_item_id\nLEFT JOIN material_deliveries md\n    ON md.po_item_id = poi.po_item_id\nWHERE p.project_status = 'Active'\n  AND (\n        md.delivery_status IS NOT NULL\n        OR COALESCE(md_total.delivered_quantity, 0) < poi.ordered_quantity\n      );",
        "identified_values": None,
    },
    {
        "source": "test_delivery_problem_semantics",
        "question": "Identify active projects that currently have procurement-related delivery problems. For each project, show the project name, affected purchase order, material, ordered quantity, delivered quantity, expected delivery date, actual delivery date and delivery status.",
        "sql": "SELECT\n    projects.project_name,\n    purchase_orders.po_number,\n    materials.material_name,\n    purchase_order_items.ordered_quantity,\n    material_deliveries.delivered_quantity,\n    purchase_orders.expected_delivery_date,\n    material_deliveries.actual_delivery_date,\n    material_deliveries.delivery_status\nFROM projects\nJOIN purchase_orders\n    ON purchase_orders.project_id = projects.project_id\nJOIN purchase_order_items\n    ON purchase_order_items.po_id = purchase_orders.po_id\nJOIN materials\n    ON materials.material_id = purchase_order_items.material_id\nJOIN material_deliveries\n    ON material_deliveries.po_item_id = purchase_order_items.po_item_id\nWHERE projects.project_status = 'Active'\n  AND material_deliveries.delivery_status <> 'Delivered';",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show project names and approved budgets ordered from highest to lowest budget.",
        "sql": "\n        SELECT project_name, approved_budget\n        FROM projects\n        ORDER BY approved_budget DESC;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show project names and approved budgets ordered from highest to lowest budget.",
        "sql": "\n        SELECT project_name, approved_budget\n        FROM projects\n        ORDER BY approved_budget ASC;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show all active projects.",
        "sql": "\n        SELECT project_name\n        FROM projects\n        WHERE project_status = 'Active';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which projects are currently behind schedule?",
        "sql": "\n        SELECT DISTINCT p.project_name\n        FROM projects p\n        JOIN construction_activities ca\n          ON p.project_id = ca.project_id\n        WHERE ca.activity_status = 'Delayed';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which projects are currently behind schedule?",
        "sql": "\n        SELECT ca.activity_name, p.project_name\n        FROM construction_activities ca\n        JOIN projects p\n          ON ca.project_id = p.project_id\n        WHERE ca.activity_status = 'Behind Schedule';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "What is the total expense for each project?",
        "sql": "\n        SELECT\n            p.project_name,\n            COALESCE(SUM(pe.amount), 0) AS total_expenses\n        FROM projects p\n        LEFT JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "What is the total expense for each project?",
        "sql": "\n        SELECT p.project_name, SUM(pe.amount) AS total_expenses\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_name;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show the approved budget and total expenses for every project.",
        "sql": "\n        SELECT\n            p.project_name,\n            p.approved_budget,\n            COALESCE(SUM(pe.amount), 0) AS total_expenses\n        FROM projects p\n        LEFT JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name, p.approved_budget;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show the approved budget and total expenses for every project.",
        "sql": "\n        SELECT p.project_name, SUM(pe.amount) AS total_expenses\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        JOIN project_milestones pm\n          ON p.project_id = pm.project_id\n        GROUP BY p.project_name;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name, p.approved_budget\n        HAVING SUM(pe.amount) > p.approved_budget * 0.8;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        WHERE pe.amount > p.approved_budget * 0.8;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show purchase orders along with their vendor and project details.",
        "sql": "\n        SELECT\n            po.po_number,\n            po.order_date,\n            po.total_amount,\n            v.vendor_name,\n            p.project_name\n        FROM purchase_orders po\n        JOIN vendors v\n          ON po.vendor_id = v.vendor_id\n        JOIN projects p\n          ON po.project_id = p.project_id;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show purchase orders along with their vendor and project details.",
        "sql": "\n        SELECT po.po_number, v.vendor_name, p.project_name\n        FROM purchase_orders po\n        JOIN vendors v\n          ON po.vendor_id = v.vendor_id\n        JOIN projects p\n          ON po.project_id = p.project_id\n        WHERE v.vendor_name = 'Vendor_name';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        "sql": "\n        SELECT\n            p.project_name,\n            SUM(pe.amount) AS total_expenses,\n            p.approved_budget,\n            ROUND(SUM(pe.amount) * 100.0 / p.approved_budget, 2)\n                AS percentage_spent\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name, p.approved_budget\n        ORDER BY total_expenses DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?",
        "sql": "\n        SELECT\n            p.project_name,\n            p.approved_budget * 100.0 / SUM(pe.amount) AS percentage_spent\n        FROM projects p\n        JOIN project_expenses pe\n          ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name, p.approved_budget\n        ORDER BY SUM(pe.amount) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show purchase orders along with their contractor/vendor and project details.",
        "sql": "\n        SELECT\n            po.po_number,\n            v.vendor_name,\n            p.project_name\n        FROM purchase_orders po\n        JOIN vendors v ON po.vendor_id = v.vendor_id\n        JOIN projects p ON po.project_id = p.project_id;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show purchase orders along with their contractor/vendor and project details.",
        "sql": "\n        SELECT po.po_number, c.contractor_name, p.project_name\n        FROM purchase_orders po\n        JOIN projects p ON po.project_id = p.project_id\n        JOIN construction_activities ca ON p.project_id = ca.project_id\n        JOIN contractors c ON ca.contractor_id = c.contractor_id;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "For each project, compare the total purchase order amount with the total recorded project expenses. Which project has the largest difference?",
        "sql": "\n        WITH po_totals AS (\n            SELECT project_id, SUM(total_amount) AS total_po_amount\n            FROM purchase_orders\n            GROUP BY project_id\n        ),\n        expense_totals AS (\n            SELECT project_id, SUM(amount) AS total_expenses\n            FROM project_expenses\n            GROUP BY project_id\n        )\n        SELECT\n            p.project_name,\n            COALESCE(po.total_po_amount, 0) AS total_po_amount,\n            COALESCE(ex.total_expenses, 0) AS total_expenses,\n            ABS(COALESCE(po.total_po_amount, 0) - COALESCE(ex.total_expenses, 0)) AS difference\n        FROM projects p\n        LEFT JOIN po_totals po ON p.project_id = po.project_id\n        LEFT JOIN expense_totals ex ON p.project_id = ex.project_id\n        ORDER BY difference DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "For each project, compare the total purchase order amount with the total recorded project expenses. Which project has the largest difference?",
        "sql": "\n        SELECT\n            p.project_name,\n            SUM(po.total_amount) AS total_po_amount,\n            SUM(pe.amount) AS total_expenses,\n            ABS(SUM(po.total_amount) - SUM(pe.amount)) AS difference\n        FROM projects p\n        JOIN purchase_orders po ON p.project_id = po.project_id\n        JOIN project_expenses pe ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name\n        ORDER BY difference DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which project has spent the highest percentage of its approved budget, and what are its three largest expense categories?",
        "sql": "\n        WITH top_project AS (\n            SELECT\n                p.project_id,\n                p.project_name,\n                p.approved_budget,\n                SUM(pe.amount) AS total_expenses,\n                SUM(pe.amount) * 100.0 / p.approved_budget AS percentage_spent\n            FROM projects p\n            JOIN project_expenses pe ON p.project_id = pe.project_id\n            GROUP BY p.project_id, p.project_name, p.approved_budget\n            ORDER BY percentage_spent DESC\n            LIMIT 1\n        )\n        SELECT\n            tp.project_name,\n            tp.approved_budget,\n            tp.total_expenses,\n            tp.percentage_spent,\n            pe.expense_category,\n            SUM(pe.amount) AS category_expense\n        FROM top_project tp\n        JOIN project_expenses pe ON pe.project_id = tp.project_id\n        GROUP BY tp.project_id, tp.project_name, tp.approved_budget, tp.total_expenses, tp.percentage_spent, pe.expense_category\n        ORDER BY category_expense DESC\n        LIMIT 3;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which project has spent the highest percentage of its approved budget, and what are its three largest expense categories?",
        "sql": "\n        SELECT p.project_name, SUM(pe.amount) AS total_expenses\n        FROM projects p\n        JOIN project_expenses pe ON p.project_id = pe.project_id\n        GROUP BY p.project_id, p.project_name\n        ORDER BY total_expenses DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which vendor has the lowest performance rating among vendors supplying active projects, and what purchase orders and materials are associated with that vendor?",
        "sql": "\n        WITH lowest_vendor AS (\n            SELECT v.vendor_id, v.vendor_name, v.performance_rating\n            FROM vendors v\n            JOIN purchase_orders po ON v.vendor_id = po.vendor_id\n            JOIN projects p ON po.project_id = p.project_id\n            WHERE p.project_status = 'Active'\n            GROUP BY v.vendor_id, v.vendor_name, v.performance_rating\n            ORDER BY v.performance_rating ASC\n            LIMIT 1\n        )\n        SELECT\n            lv.vendor_name,\n            lv.performance_rating,\n            p.project_name,\n            po.po_number,\n            m.material_name,\n            poi.ordered_quantity\n        FROM lowest_vendor lv\n        JOIN purchase_orders po ON lv.vendor_id = po.vendor_id\n        JOIN projects p ON po.project_id = p.project_id\n        JOIN purchase_order_items poi ON po.po_id = poi.po_id\n        JOIN materials m ON poi.material_id = m.material_id;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Which vendor has the lowest performance rating among vendors supplying active projects, and what purchase orders and materials are associated with that vendor?",
        "sql": "\n        SELECT v.vendor_name, v.performance_rating\n        FROM vendors v\n        JOIN purchase_orders po ON v.vendor_id = po.vendor_id\n        JOIN projects p ON po.project_id = p.project_id\n        WHERE p.project_status = 'Active'\n        GROUP BY v.vendor_id, v.vendor_name, v.performance_rating\n        ORDER BY v.performance_rating ASC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show me the entire database table names.",
        "sql": "\n        SELECT name\n        FROM sqlite_master\n        WHERE type = 'table'\n          AND name NOT LIKE 'sqlite_%';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show me the entire database table names.",
        "sql": "\n        SELECT project_name\n        FROM projects;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_epc_semantic_benchmark",
        "question": "Show me the entire database table names.",
        "sql": "\n        SELECT name\n        FROM sqlite_master\n        WHERE type = 'table';\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which vendor has the highest total value of purchase orders?",
        "sql": "\n        SELECT v.vendor_name\n        FROM vendors v\n        JOIN purchase_orders po\n          ON v.vendor_id = po.vendor_id\n        GROUP BY v.vendor_id, v.vendor_name\n        ORDER BY SUM(po.total_amount) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which vendor has the highest total value of purchase orders?",
        "sql": "\n        SELECT v.vendor_name, po.po_number\n        FROM vendors v\n        JOIN purchase_orders po\n          ON v.vendor_id = po.vendor_id\n        ORDER BY po.total_amount DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which project has the largest number of purchase orders?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        JOIN purchase_orders po\n          ON p.project_id = po.project_id\n        GROUP BY p.project_id, p.project_name\n        ORDER BY COUNT(po.po_id) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which project has the largest number of purchase orders?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        JOIN purchase_orders po\n          ON p.project_id = po.project_id\n        GROUP BY p.project_name\n        HAVING COUNT(po.po_id) = (\n            SELECT MAX(po_id)\n            FROM purchase_orders\n        );\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which material has the largest total ordered quantity across all purchase orders?",
        "sql": "\n        SELECT m.material_name\n        FROM materials m\n        JOIN purchase_order_items poi\n          ON m.material_id = poi.material_id\n        GROUP BY m.material_id, m.material_name\n        ORDER BY SUM(poi.ordered_quantity) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which material has the largest total ordered quantity across all purchase orders?",
        "sql": "\n        SELECT m.material_name\n        FROM materials m\n        JOIN purchase_order_items poi\n          ON m.material_id = poi.material_id\n        ORDER BY poi.ordered_quantity DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which vendor supplies the greatest total purchase order value for active projects?",
        "sql": "\n        SELECT v.vendor_name\n        FROM vendors v\n        JOIN purchase_orders po\n          ON v.vendor_id = po.vendor_id\n        JOIN projects p\n          ON po.project_id = p.project_id\n        WHERE p.project_status = 'Active'\n        GROUP BY v.vendor_id, v.vendor_name\n        ORDER BY SUM(po.total_amount) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which active project has the most delayed construction activities?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        JOIN construction_activities ca\n          ON p.project_id = ca.project_id\n        WHERE p.project_status = 'Active'\n          AND ca.activity_status = 'Delayed'\n        GROUP BY p.project_id, p.project_name\n        ORDER BY COUNT(*) DESC\n        LIMIT 1;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "Which active project has the most delayed construction activities?",
        "sql": "\n        SELECT p.project_name\n        FROM projects p\n        WHERE p.project_status = 'Active'\n          AND EXISTS (\n              SELECT 1\n              FROM construction_activities ca\n              WHERE ca.project_id = p.project_id\n                AND ca.activity_status = 'Delayed'\n          );\n        ",
        "identified_values": None,
    },
    {
        "source": "test_generic_aggregate_ranking",
        "question": "For each project, compare approved budget with total expenses and show the remaining budget.",
        "sql": "\n        SELECT\n            p.project_name,\n            p.approved_budget,\n            COALESCE(e.total_expenses, 0) AS total_expenses,\n            p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget\n        FROM projects p\n        LEFT JOIN (\n            SELECT project_id, SUM(amount) AS total_expenses\n            FROM project_expenses\n            GROUP BY project_id\n        ) e\n          ON p.project_id = e.project_id;\n        ",
        "identified_values": None,
    },
    {
        "source": "test_issue2_value_grounding",
        "question": "Show me all project expenses.",
        "sql": "SELECT * FROM project_expenses",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_issue2_value_grounding",
        "question": "Show me all project expenses.",
        "sql": "SELECT expense_id, project_id, expense_category, amount FROM project_expenses",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_issue2_value_grounding",
        "question": "Show me all project expenses.",
        "sql": "SELECT p.project_name FROM projects p JOIN construction_activities ca ON p.project_id = ca.project_id JOIN project_expenses pe ON p.project_id = pe.project_id",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_issue2_value_grounding",
        "question": "Show me all project expenses.",
        "sql": "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id WHERE pe.expense_category = 'Project Expenses'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_issue2_value_grounding",
        "question": "Show me all project expenses.",
        "sql": "SELECT amount FROM project_expenses",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_metadata_grounding",
        "question": "show me entire database table names",
        "sql": "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        "identified_values": None,
    },
    {
        "source": "test_metadata_grounding",
        "question": "show me entire database table names",
        "sql": "SELECT name FROM sqlite_master WHERE type = 'table'",
        "identified_values": None,
    },
    {
        "source": "test_metadata_grounding",
        "question": "show me entire database table names",
        "sql": "SELECT name FROM sqlite_master",
        "identified_values": None,
    },
    {
        "source": "test_metadata_grounding",
        "question": "show me entire database table names",
        "sql": "SELECT project_name FROM projects",
        "identified_values": None,
    },
    {
        "source": "test_projection_confidence",
        "question": "Which contractors are responsible for delayed activities on projects that also have delayed milestones? Show project, contractor, activity and milestone.",
        "sql": "SELECT p.project_name,\n       c.contractor_name,\n       ca.activity_name,\n       pm.milestone_name\nFROM construction_activities ca\nJOIN contractors c\n  ON ca.contractor_id = c.contractor_id\nJOIN projects p\n  ON ca.project_id = p.project_id\nJOIN project_milestones pm\n  ON pm.project_id = p.project_id\nWHERE ca.activity_status = 'Delayed'\n  AND pm.milestone_status = 'Delayed';",
        "identified_values": None,
    },
    {
        "source": "test_projection_confidence",
        "question": "Show all purchase-order items whose actual delivery occurred after the purchase order's expected delivery date, including PO number, material name, expected date, actual date, ordered quantity and delivered quantity.",
        "sql": "SELECT\n    po.po_number,\n    m.material_name,\n    po.expected_delivery_date,\n    md.actual_delivery_date,\n    poi.ordered_quantity,\n    md.delivered_quantity\nFROM material_deliveries md\nJOIN purchase_order_items poi\n    ON md.po_item_id = poi.po_item_id\nJOIN purchase_orders po\n    ON poi.po_id = po.po_id\nJOIN materials m\n    ON poi.material_id = m.material_id\nWHERE md.actual_delivery_date > po.expected_delivery_date;",
        "identified_values": None,
    },
    {
        "source": "test_relational_scope_v2",
        "question": "can you tell me what all detials related to Site preparation and excavation like the materials used , its contractor and the purchace order and compare with the rest and its progress",
        "sql": "SELECT DISTINCT\n    ca.activity_name,\n    ca.completion_percentage,\n    c.contractor_name,\n    m.material_name,\n    po.po_number\nFROM construction_activities AS ca\nJOIN contractors AS c\n    ON ca.contractor_id = c.contractor_id\nJOIN projects AS p\n    ON ca.project_id = p.project_id\nJOIN purchase_orders AS po\n    ON po.project_id = p.project_id\nJOIN purchase_order_items AS poi\n    ON poi.po_id = po.po_id\nJOIN materials AS m\n    ON m.material_id = poi.material_id\nWHERE ca.activity_name = 'Site preparation and excavation';",
        "identified_values": "FILTERS:\n- activity_name = 'Site preparation and excavation'",
    },
    {
        "source": "test_relational_scope_v2",
        "question": "can you tell me what all detials related to Site preparation and excavation like the materials used , its contractor and the purchace order and compare with the rest and its progress",
        "sql": "WITH target_project AS (\n    SELECT project_id\n    FROM construction_activities\n    WHERE activity_name = 'Site preparation and excavation'\n)\nSELECT\n    'activity_or_peer' AS result_scope,\n    ca.activity_name AS activity_name,\n    ca.completion_percentage AS completion_percentage,\n    c.contractor_name AS contractor_name,\n    NULL AS project_material_name,\n    NULL AS project_po_number\nFROM construction_activities AS ca\nJOIN contractors AS c\n    ON ca.contractor_id = c.contractor_id\nWHERE ca.project_id IN (\n    SELECT project_id\n    FROM target_project\n)\n\nUNION ALL\n\nSELECT\n    'project_procurement' AS result_scope,\n    NULL AS activity_name,\n    NULL AS completion_percentage,\n    NULL AS contractor_name,\n    m.material_name AS project_material_name,\n    po.po_number AS project_po_number\nFROM purchase_orders AS po\nJOIN purchase_order_items AS poi\n    ON poi.po_id = po.po_id\nJOIN materials AS m\n    ON m.material_id = poi.material_id\nWHERE po.project_id IN (\n    SELECT project_id\n    FROM target_project\n);",
        "identified_values": "FILTERS:\n- activity_name = 'Site preparation and excavation'",
    },
    {
        "source": "test_semantic_validator_aggregate_alias_scope",
        "question": "Which material had the highest total ordered quantity?",
        "sql": "SELECT m.material_name\nFROM materials AS m\nJOIN purchase_order_items AS poi\n  ON m.material_id = poi.material_id\nGROUP BY m.material_name\nORDER BY SUM(poi.ordered_quantity) DESC\nLIMIT 1",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_aggregate_alias_scope",
        "question": "Which material had the highest total ordered quantity?",
        "sql": "SELECT m.material_name\nFROM materials AS m\nJOIN (\n    SELECT material_id, SUM(ordered_quantity) AS total_quantity\n    FROM purchase_order_items\n    GROUP BY material_id\n) AS poi\n  ON m.material_id = poi.material_id\nORDER BY poi.total_quantity DESC\nLIMIT 1",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_aggregate_alias_scope",
        "question": "Which material had the highest total ordered quantity?",
        "sql": "WITH totals AS (\n    SELECT material_id, SUM(ordered_quantity) AS total_quantity\n    FROM purchase_order_items\n    GROUP BY material_id\n)\nSELECT m.material_name\nFROM materials AS m\nJOIN totals AS t\n  ON m.material_id = t.material_id\nORDER BY t.total_quantity DESC\nLIMIT 1",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_aggregate_alias_scope",
        "question": "Which material had the highest total ordered quantity?",
        "sql": "SELECT m.material_name\nFROM materials AS m\nJOIN purchase_order_items AS poi\n  ON m.material_id = poi.material_id\nORDER BY poi.ordered_quantity DESC\nLIMIT 1",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_project_preservation",
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "sql": "SELECT\n    p.project_name,\n    p.approved_budget,\n    COALESCE(SUM(pe.amount), 0) AS total_expenses,\n    p.approved_budget - COALESCE(SUM(pe.amount), 0) AS remaining_budget\nFROM projects AS p\nLEFT JOIN project_expenses AS pe\n  ON p.project_id = pe.project_id\nGROUP BY p.project_id, p.project_name, p.approved_budget",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_project_preservation",
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "sql": "SELECT\n    p.project_name,\n    p.approved_budget,\n    COALESCE(e.total_expenses, 0) AS total_expenses,\n    p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget\nFROM projects AS p\nLEFT JOIN (\n    SELECT\n        project_id,\n        SUM(amount) AS total_expenses\n    FROM project_expenses\n    GROUP BY project_id\n) AS e\n  ON p.project_id = e.project_id",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_project_preservation",
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "sql": "WITH expense_totals AS (\n    SELECT\n        project_id,\n        SUM(amount) AS total_expenses\n    FROM project_expenses\n    GROUP BY project_id\n)\nSELECT\n    p.project_name,\n    p.approved_budget,\n    COALESCE(e.total_expenses, 0) AS total_expenses,\n    p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget\nFROM projects AS p\nLEFT JOIN expense_totals AS e\n  ON p.project_id = e.project_id",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_semantic_validator_project_preservation",
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "sql": "SELECT\n    p.project_name,\n    p.approved_budget,\n    SUM(pe.amount) AS total_expenses,\n    p.approved_budget - SUM(pe.amount) AS remaining_budget\nFROM projects AS p\nJOIN project_expenses AS pe\n  ON p.project_id = pe.project_id\nGROUP BY p.project_id, p.project_name, p.approved_budget",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE po.order_date LIKE '2026-%'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE STRFTIME('%Y', po.order_date) = '2026'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE po.order_date >= '2026-01-01' AND po.order_date < '2027-01-01'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE STRFTIME('%Y', po.order_date) = '2026' AND STRFTIME('%Y', po.order_date) = '2025-01-10'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE po.order_date = '2025-02-10' AND po.expected_delivery_date = '2025-06-01'",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_temporal_date_grounding",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_unrequested_output_quality",
        "question": "What are the names of all vendors?",
        "sql": "SELECT vendor_name FROM vendors",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_unrequested_output_quality",
        "question": "What are the names of all vendors?",
        "sql": "SELECT vendor_name, performance_rating FROM vendors",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_unrequested_output_quality",
        "question": "Which material had the highest total ordered quantity?",
        "sql": "SELECT\n    m.material_name,\n    SUM(poi.ordered_quantity) AS total_ordered_quantity\nFROM materials AS m\nJOIN purchase_order_items AS poi\n  ON m.material_id = poi.material_id\nGROUP BY m.material_name\nORDER BY SUM(poi.ordered_quantity) DESC\nLIMIT 1",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_unrequested_output_quality",
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "sql": "SELECT\n    p.project_name,\n    p.approved_budget,\n    COALESCE(SUM(pe.amount), 0) AS total_expenses,\n    p.approved_budget - COALESCE(SUM(pe.amount), 0) AS remaining_budget,\n    ROUND(\n        COALESCE(SUM(pe.amount), 0) * 100.0\n        / NULLIF(p.approved_budget, 0),\n        2\n    ) AS percentage_spent\nFROM projects AS p\nLEFT JOIN project_expenses AS pe\n  ON p.project_id = pe.project_id\nGROUP BY p.project_id, p.project_name, p.approved_budget",
        "identified_values": "FILTERS:\n- None",
    },
    {
        "source": "test_vendor_id_projection",
        "question": "Find the material called Structral Steal Beam. Show its material id and correct name, the PO item ids where it appears, the corresponding PO ids and the vendor ids supplying those orders.",
        "sql": "SELECT\n    m.material_id,\n    m.material_name,\n    poi.po_item_id,\n    po.po_id,\n    v.vendor_id\nFROM materials m\nJOIN purchase_order_items poi\n    ON poi.material_id = m.material_id\nJOIN purchase_orders po\n    ON poi.po_id = po.po_id\nJOIN vendors v\n    ON po.vendor_id = v.vendor_id\nWHERE m.material_name = 'Structural Steel Beam';",
        "identified_values": None,
    },
]

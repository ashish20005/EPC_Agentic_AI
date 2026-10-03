from app.alpha_sql.question_intent import (
    build_question_intent,
    detect_direct_projection_columns,
)
from app.alpha_sql.semantic_validator import (
    build_full_row_wildcard_constraint,
    _schema_table_columns_ordered,
    force_full_row_wildcard_projection,
    get_schema_wide_lookup_owner_tables,
    infer_full_row_wildcard_table,
    infer_full_row_wildcard_tables,
    validate_join_on_clause_coverage,
    validate_join_relationships,
    validate_sql_semantics,
    detect_direct_requested_output_columns,
    detect_required_identifier_columns,
    validate_tautological_column_comparisons,
)


VENDOR_QUESTION = (
    'Show me all the details of the vendor whose vendor name is '
    '"ElectroTech Systems".'
)
VENDOR_A3 = "vendor_name = 'ElectroTech Systems'"

CLIENT_QUESTION = (
    "show me all values of Kerala Petrochemicals Ltd inside the database"
)
CLIENT_A3 = "client_name = 'Kerala Petrochemicals Ltd'"


def test_vendor_all_details_requires_strict_wildcard():
    intent = build_question_intent(VENDOR_QUESTION)
    assert intent.require_full_row_wildcard is True
    assert intent.required_full_row_table == "vendors"


def test_vendor_name_only_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT vendor_name FROM vendors "
            "WHERE vendor_name = 'ElectroTech Systems'"
        ),
        question=VENDOR_QUESTION,
        identified_values=VENDOR_A3,
    )
    assert result.is_valid is False
    assert any("wildcard" in error.lower() for error in result.errors)


def test_vendor_explicit_all_column_list_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT vendor_id, vendor_name, vendor_category, contact_email, "
            "performance_rating FROM vendors "
            "WHERE vendor_name = 'ElectroTech Systems'"
        ),
        question=VENDOR_QUESTION,
        identified_values=VENDOR_A3,
    )
    assert result.is_valid is False
    assert any("wildcard" in error.lower() for error in result.errors)


def test_vendor_select_star_is_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT * FROM vendors "
            "WHERE vendor_name = 'ElectroTech Systems'"
        ),
        question=VENDOR_QUESTION,
        identified_values=VENDOR_A3,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_vendor_qualified_star_is_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT v.* FROM vendors AS v "
            "WHERE v.vendor_name = 'ElectroTech Systems'"
        ),
        question=VENDOR_QUESTION,
        identified_values=VENDOR_A3,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_show_all_vendors_is_not_full_row_request():
    intent = build_question_intent("Show all vendors.")
    assert intent.require_full_row_wildcard is False
    assert intent.required_full_row_table is None


def test_implicit_all_values_request_is_detected_before_table_is_known():
    intent = build_question_intent(CLIENT_QUESTION)
    assert intent.require_full_row_wildcard is True
    assert intent.required_full_row_table is None


def test_client_name_a3_resolves_projects_table():
    target = infer_full_row_wildcard_table(
        question=CLIENT_QUESTION,
        identified_values=CLIENT_A3,
    )
    assert target == "projects"


def test_runtime_constraint_resolves_projects_from_a3():
    constraint = build_full_row_wildcard_constraint(
        question=CLIENT_QUESTION,
        identified_values=CLIENT_A3,
    )
    assert "projects" in constraint.lower()
    assert "select *" in constraint.lower()
    assert "do not enumerate" in constraint.lower()


def test_client_project_name_only_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT project_name FROM projects "
            "WHERE client_name = 'Kerala Petrochemicals Ltd'"
        ),
        question=CLIENT_QUESTION,
        identified_values=CLIENT_A3,
    )
    assert result.is_valid is False
    assert any("wildcard" in error.lower() for error in result.errors)


def test_client_partial_project_columns_are_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT project_name, approved_budget FROM projects "
            "WHERE client_name = 'Kerala Petrochemicals Ltd'"
        ),
        question=CLIENT_QUESTION,
        identified_values=CLIENT_A3,
    )
    assert result.is_valid is False
    assert any("wildcard" in error.lower() for error in result.errors)


def test_client_select_star_is_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT * FROM projects "
            "WHERE client_name = 'Kerala Petrochemicals Ltd'"
        ),
        question=CLIENT_QUESTION,
        identified_values=CLIENT_A3,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_implicit_request_constraint_is_safe_before_a3_runs():
    constraint = build_full_row_wildcard_constraint(
        question=CLIENT_QUESTION,
        identified_values=None,
    )
    assert isinstance(constraint, str)
    assert "wildcard" in constraint.lower()


def test_implicit_request_can_resolve_target_from_sql_when_a3_is_missing():
    target = infer_full_row_wildcard_table(
        question=CLIENT_QUESTION,
        identified_values=None,
        sql=(
            "SELECT project_name FROM projects "
            "WHERE client_name = 'Kerala Petrochemicals Ltd'"
        ),
    )
    assert target == "projects"


MULTI_TABLE_QUESTION = (
    "from tables construction_activities and contractors get me all values "
    "whose contractor_id are the same from the database"
)

MULTI_TABLE_ID2_QUESTION = (
    "from tables construction_activities and contractors get me all values "
    "whose contractor_id = 2 are the same from the database"
)

MULTI_TABLE_A3 = "contractor_id = 2"


def test_multi_table_all_values_detects_both_wildcard_targets():
    intent = build_question_intent(MULTI_TABLE_ID2_QUESTION)
    assert intent.require_full_row_wildcard is True
    assert intent.required_full_row_table is None
    assert intent.required_full_row_tables == {
        "construction_activities",
        "contractors",
    }
    assert {
        "construction_activities",
        "contractors",
    }.issubset(intent.required_tables)


def test_multi_table_runtime_constraint_requires_every_table_wildcard():
    constraint = build_full_row_wildcard_constraint(
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    lowered = constraint.lower()
    assert "construction_activities.*" in lowered
    assert "contractors.*" in lowered
    assert "every requested table" in lowered


def test_multi_table_resolver_returns_both_explicit_tables():
    targets = infer_full_row_wildcard_tables(
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert targets == {
        "construction_activities",
        "contractors",
    }


def test_multi_table_single_activity_wildcard_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT construction_activities.* "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id "
            "WHERE construction_activities.contractor_id = 2"
        ),
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert result.is_valid is False
    assert any(
        "every requested table" in error.lower()
        or "multiple tables" in error.lower()
        for error in result.errors
    )


def test_multi_table_single_contractor_wildcard_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT contractors.* "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id "
            "WHERE contractors.contractor_id = 2"
        ),
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert result.is_valid is False


def test_multi_table_unqualified_star_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT * "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id "
            "WHERE contractors.contractor_id = 2"
        ),
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert result.is_valid is False


def test_multi_table_both_qualified_wildcards_are_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT construction_activities.*, contractors.* "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id "
            "WHERE construction_activities.contractor_id = 2"
        ),
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_multi_table_alias_wildcards_are_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT ca.*, c.* "
            "FROM construction_activities AS ca "
            "JOIN contractors AS c "
            "ON ca.contractor_id = c.contractor_id "
            "WHERE c.contractor_id = 2"
        ),
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_multi_table_projection_normalizer_adds_missing_target_wildcard():
    sql = (
        "SELECT construction_activities.* "
        "FROM construction_activities "
        "JOIN contractors "
        "ON construction_activities.contractor_id = contractors.contractor_id "
        "WHERE contractors.contractor_id = 2"
    )
    normalized = force_full_row_wildcard_projection(
        sql=sql,
        question=MULTI_TABLE_ID2_QUESTION,
        identified_values=MULTI_TABLE_A3,
    )
    select_prefix = normalized.split("FROM", 1)[0].lower()
    assert "construction_activities.*" in select_prefix
    assert "contractors.*" in select_prefix


def test_multi_table_self_comparison_without_contractors_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT * FROM construction_activities "
            "WHERE contractor_id = contractor_id"
        ),
        question=MULTI_TABLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False


def test_multi_table_no_filter_single_wildcard_is_rejected():
    result = validate_sql_semantics(
        sql=(
            "SELECT construction_activities.* "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id"
        ),
        question=MULTI_TABLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False


def test_multi_table_no_filter_both_wildcards_are_accepted():
    result = validate_sql_semantics(
        sql=(
            "SELECT construction_activities.*, contractors.* "
            "FROM construction_activities "
            "JOIN contractors "
            "ON construction_activities.contractor_id = contractors.contractor_id"
        ),
        question=MULTI_TABLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is True
    assert result.errors == []


SCHEMA_WIDE_PROJECT_ID_QUESTION = (
    "show me all values of tables column values whose project_id is 1"
)


def test_schema_wide_project_id_request_is_detected():
    intent = build_question_intent(
        SCHEMA_WIDE_PROJECT_ID_QUESTION
    )
    assert intent.require_schema_wide_column_lookup is True
    assert intent.schema_wide_lookup_column == "project_id"
    assert intent.schema_wide_lookup_operator == "="
    assert intent.schema_wide_lookup_value == "1"
    assert intent.schema_wide_lookup_value_is_text is False
    assert intent.require_full_row_wildcard is False


def test_schema_wide_project_id_discovers_multiple_live_owner_tables():
    owners = get_schema_wide_lookup_owner_tables(
        SCHEMA_WIDE_PROJECT_ID_QUESTION
    )
    assert "projects" in owners
    assert "construction_activities" in owners
    assert "project_expenses" in owners
    assert "project_milestones" in owners
    assert "purchase_orders" in owners
    assert len(owners) >= 5


def _schema_wide_union_sql(owners, skip_column_of=None):
    """A model-style UNION ALL answer: one json_object branch per owner."""

    columns_by_table = _schema_table_columns_ordered()
    branches = []
    for table_name in owners:
        columns = [
            column
            for column in columns_by_table[table_name]
            if not (table_name == skip_column_of and column != "project_id")
        ]
        pairs = ", ".join(f"'{column}', {column}" for column in columns)
        branches.append(
            f"SELECT '{table_name}' AS source_table, "
            f"json_object({pairs}) AS row_json "
            f"FROM {table_name} WHERE project_id = 1"
        )
    return "\nUNION ALL\n".join(branches)


def test_schema_wide_project_id_accepts_any_complete_union_formulation():
    owners = get_schema_wide_lookup_owner_tables(
        SCHEMA_WIDE_PROJECT_ID_QUESTION
    )
    for ordering in (owners, list(reversed(owners))):
        result = validate_sql_semantics(
            sql=_schema_wide_union_sql(ordering),
            question=SCHEMA_WIDE_PROJECT_ID_QUESTION,
            identified_values="project_id = 1",
        )
        assert result.is_valid is True, result.errors
        assert result.errors == []


def test_schema_wide_project_id_rejects_missing_owner_table():
    owners = get_schema_wide_lookup_owner_tables(
        SCHEMA_WIDE_PROJECT_ID_QUESTION
    )
    result = validate_sql_semantics(
        sql=_schema_wide_union_sql(owners[:-1]),
        question=SCHEMA_WIDE_PROJECT_ID_QUESTION,
        identified_values="project_id = 1",
    )
    assert result.is_valid is False
    assert any("every live table" in error.lower() for error in result.errors)


def test_schema_wide_project_id_rejects_incomplete_row_json():
    owners = get_schema_wide_lookup_owner_tables(
        SCHEMA_WIDE_PROJECT_ID_QUESTION
    )
    result = validate_sql_semantics(
        sql=_schema_wide_union_sql(owners, skip_column_of=owners[0]),
        question=SCHEMA_WIDE_PROJECT_ID_QUESTION,
        identified_values="project_id = 1",
    )
    assert result.is_valid is False
    assert any("every live column" in error.lower() for error in result.errors)


def test_schema_wide_project_id_rejects_projects_only_candidate():
    result = validate_sql_semantics(
        sql=(
            "SELECT * FROM projects "
            "WHERE project_id = 1"
        ),
        question=SCHEMA_WIDE_PROJECT_ID_QUESTION,
        identified_values="project_id = 1",
    )
    assert result.is_valid is False
    assert any(
        "every live table" in error.lower()
        for error in result.errors
    )


RELATIONAL_BUNDLE_QUESTION = (
    "show me all values from table whose project_id is 2 and has an "
    "expence amont of 8700000 and vendor id of 6"
)


def test_relational_bundle_intent_detects_all_three_filters_and_tables():
    intent = build_question_intent(RELATIONAL_BUNDLE_QUESTION)
    assert intent.require_project_expense_vendor_bundle is True
    assert intent.bundle_project_id == "2"
    assert intent.bundle_expense_amount == "8700000"
    assert intent.bundle_vendor_id == "6"
    assert intent.required_tables == {
        "projects", "project_expenses", "purchase_orders", "vendors"
    }
    assert intent.required_full_row_tables == intent.required_tables
    assert intent.require_full_row_wildcard is True


def test_relational_bundle_rejects_bad_self_join_candidate_1():
    result = validate_sql_semantics(
        sql=(
            "SELECT vendors.* FROM vendors "
            "JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id "
            "JOIN projects ON project_expenses.project_id = projects.project_id "
            "WHERE vendors.vendor_id = 6 AND projects.project_id = 2 "
            "AND project_expenses.amount = 8700000"
        ),
        question=RELATIONAL_BUNDLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False
    lowered = " ".join(result.errors).lower()
    assert "tautological" in lowered or "join coverage" in lowered
    assert "purchase_orders" in lowered or "wildcard" in lowered


def test_relational_bundle_rejects_vendor_only_candidate_2_without_a3():
    result = validate_sql_semantics(
        sql="SELECT * FROM vendors WHERE vendor_id = 6",
        question=RELATIONAL_BUNDLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False
    lowered = " ".join(result.errors).lower()
    assert "project_expenses" in lowered
    assert "purchase_orders" in lowered
    assert "projects" in lowered


def test_relational_bundle_rejects_bad_self_join_candidate_3():
    result = validate_sql_semantics(
        sql=(
            "SELECT vendors.* FROM vendors "
            "JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id "
            "JOIN projects ON project_expenses.project_id = projects.project_id "
            "WHERE projects.project_id = 2 AND project_expenses.amount = 8700000 "
            "AND vendors.vendor_id = 6"
        ),
        question=RELATIONAL_BUNDLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False


def test_relational_bundle_accepts_correct_schema_path_and_all_wildcards():
    result = validate_sql_semantics(
        sql=(
            "SELECT projects.*, project_expenses.*, purchase_orders.*, vendors.* "
            "FROM projects "
            "JOIN project_expenses ON project_expenses.project_id = projects.project_id "
            "JOIN purchase_orders ON purchase_orders.project_id = projects.project_id "
            "JOIN vendors ON purchase_orders.vendor_id = vendors.vendor_id "
            "WHERE projects.project_id = 2 AND project_expenses.amount = 8700000 "
            "AND vendors.vendor_id = 6"
        ),
        question=RELATIONAL_BUNDLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_relational_bundle_accepts_alias_equivalent():
    result = validate_sql_semantics(
        sql=(
            "SELECT p.*, pe.*, po.*, v.* FROM projects AS p "
            "JOIN project_expenses AS pe ON pe.project_id = p.project_id "
            "JOIN purchase_orders AS po ON po.project_id = p.project_id "
            "JOIN vendors AS v ON po.vendor_id = v.vendor_id "
            "WHERE p.project_id = 2 AND pe.amount = 8700000 AND v.vendor_id = 6"
        ),
        question=RELATIONAL_BUNDLE_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is True
    assert result.errors == []


def test_exact_qualified_self_comparison_is_hard_rejected():
    errors = validate_tautological_column_comparisons(
        "SELECT * FROM vendors JOIN project_expenses "
        "ON vendors.vendor_id = vendors.vendor_id"
    )
    assert errors
    assert "tautological" in errors[0].lower()


def test_exact_unqualified_self_comparison_is_hard_rejected():
    errors = validate_tautological_column_comparisons(
        "SELECT * FROM construction_activities WHERE contractor_id = contractor_id"
    )
    assert errors


def test_join_clause_must_reference_table_it_introduces():
    errors = validate_join_on_clause_coverage(
        "SELECT vendors.* FROM vendors "
        "JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id "
        "JOIN projects ON project_expenses.project_id = projects.project_id"
    )
    assert errors
    assert any("project_expenses" in error for error in errors)


def test_join_relationship_validator_rejects_self_equality_even_with_other_valid_join():
    errors = validate_join_relationships(
        "SELECT vendors.* FROM vendors "
        "JOIN project_expenses ON vendors.vendor_id = vendors.vendor_id "
        "JOIN projects ON project_expenses.project_id = projects.project_id"
    )
    assert errors
    assert any("tautological" in error.lower() for error in errors)


SELECTIVE_FILTER_OUTPUT_QUESTION = (
    "show me expense_catogery , expense date and location from table whose "
    "project_id is 2 and has an expence amont of 8700000 and vendor id of 6"
)


def test_selective_filter_bundle_keeps_output_and_filter_semantics_separate():
    intent = build_question_intent(SELECTIVE_FILTER_OUTPUT_QUESTION)

    assert intent.require_project_expense_vendor_projection is True
    assert intent.require_project_expense_vendor_bundle is False
    assert intent.require_full_row_wildcard is False
    assert intent.requested_output_order == [
        "expense_category",
        "expense_date",
        "location",
    ]
    assert intent.required_output_columns == {
        "expense_category",
        "expense_date",
        "location",
    }
    assert "amount" not in intent.required_output_columns
    assert "vendor_name" not in intent.required_output_columns
    assert intent.required_tables == {
        "project_expenses",
        "projects",
        "purchase_orders",
    }
    assert "vendors" not in intent.required_tables

    filter_hints = {item.to_sql_hint() for item in intent.required_filters}
    assert "projects.project_id = 2" in filter_hints
    assert "project_expenses.amount = 8700000" in filter_hints
    assert "purchase_orders.vendor_id = 6" in filter_hints


def test_direct_projection_parser_handles_catogery_typo_and_filter_boundary():
    assert detect_direct_projection_columns(SELECTIVE_FILTER_OUTPUT_QUESTION) == [
        "expense_category",
        "expense_date",
        "location",
    ]

    assert detect_direct_requested_output_columns(
        SELECTIVE_FILTER_OUTPUT_QUESTION
    ) == {
        "expense_category",
        "expense_date",
        "location",
    }

    assert detect_required_identifier_columns(
        SELECTIVE_FILTER_OUTPUT_QUESTION
    ) == set()


def test_selective_filter_bundle_accepts_different_correct_formulations():
    formulations = (
        "SELECT pe.expense_category, pe.expense_date, p.location "
        "FROM project_expenses AS pe "
        "JOIN projects AS p ON pe.project_id = p.project_id "
        "WHERE p.project_id = 2 AND pe.amount = 8700000 "
        "AND EXISTS (SELECT 1 FROM purchase_orders AS po "
        "WHERE po.project_id = p.project_id AND po.vendor_id = 6)",
        "SELECT project_expenses.expense_category, "
        "project_expenses.expense_date, projects.location "
        "FROM project_expenses "
        "JOIN projects ON projects.project_id = project_expenses.project_id "
        "WHERE project_expenses.amount = 8700000 "
        "AND projects.project_id = 2 "
        "AND EXISTS (SELECT po.po_id FROM purchase_orders po "
        "WHERE po.vendor_id = 6 AND po.project_id = projects.project_id)",
        "SELECT pe.expense_category, pe.expense_date, p.location "
        "FROM project_expenses pe "
        "JOIN projects p ON p.project_id = pe.project_id "
        "WHERE pe.amount = 8700000 AND p.project_id = 2 "
        "AND p.project_id IN (SELECT project_id FROM purchase_orders "
        "WHERE vendor_id = 6)",
    )
    for sql in formulations:
        result = validate_sql_semantics(
            sql=sql,
            question=SELECTIVE_FILTER_OUTPUT_QUESTION,
            identified_values=None,
        )
        assert result.is_valid is True, (sql, result.errors)
        assert result.errors == []


def test_selective_filter_bundle_rejects_in_subquery_without_vendor_filter():
    result = validate_sql_semantics(
        sql=(
            "SELECT pe.expense_category, pe.expense_date, p.location "
            "FROM project_expenses pe "
            "JOIN projects p ON p.project_id = pe.project_id "
            "WHERE pe.amount = 8700000 AND p.project_id = 2 "
            "AND p.project_id IN (SELECT project_id FROM purchase_orders)"
        ),
        question=SELECTIVE_FILTER_OUTPUT_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False


def test_selective_filter_bundle_rejects_row_multiplying_join():
    result = validate_sql_semantics(
        sql=(
            "SELECT pe.expense_category, pe.expense_date, p.location "
            "FROM project_expenses pe "
            "JOIN projects p ON pe.project_id = p.project_id "
            "JOIN purchase_orders po ON po.project_id = p.project_id "
            "WHERE p.project_id = 2 AND pe.amount = 8700000 "
            "AND po.vendor_id = 6"
        ),
        question=SELECTIVE_FILTER_OUTPUT_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False
    assert any("exists" in error.lower() for error in result.errors)


def test_selective_filter_bundle_rejects_old_nearly_correct_candidate_that_added_vendor_name():
    result = validate_sql_semantics(
        sql=(
            "SELECT project_expenses.expense_category, "
            "project_expenses.expense_date, projects.location, vendors.vendor_name "
            "FROM project_expenses "
            "JOIN projects ON project_expenses.project_id = projects.project_id "
            "JOIN purchase_orders ON projects.project_id = purchase_orders.project_id "
            "JOIN vendors ON purchase_orders.vendor_id = vendors.vendor_id "
            "WHERE projects.project_id = 2 "
            "AND project_expenses.amount = 8700000 "
            "AND vendors.vendor_id = 6"
        ),
        question=SELECTIVE_FILTER_OUTPUT_QUESTION,
        identified_values=None,
    )
    assert result.is_valid is False
    joined = " ".join(result.errors).lower()
    assert "filters only" in joined
    assert "vendor_name" in joined or "required outputs" in joined


def test_identifier_detection_still_returns_name_for_normal_entity_listing():
    assert "vendor_name" in detect_required_identifier_columns(
        "show vendors with performance rating above 3"
    )
    assert "project_name" in detect_required_identifier_columns(
        "show active projects"
    )

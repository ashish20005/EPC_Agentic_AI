from app.database.sql_validator import validate_sql


TEST_QUERIES = [
    "SELECT * FROM projects;",
    """
    SELECT project_name, approved_budget
    FROM projects
    WHERE project_status = 'Active';
    """,
    "DELETE FROM projects;",
    "DROP TABLE projects;",
    """
    UPDATE vendors
    SET performance_rating = 5;
    """,
    """
    SELECT * FROM projects;
    DELETE FROM vendors;
    """,
    """
    WITH active_projects AS (
        SELECT *
        FROM projects
        WHERE project_status = 'Active'
    )
    SELECT *
    FROM active_projects;
    """,
]


def test_validator() -> None:
    for index, sql in enumerate(
        TEST_QUERIES,
        start=1,
    ):
        result = validate_sql(sql)

        print(f"Test {index}")
        print(f"SQL: {sql.strip()}")
        print(f"Valid: {result.is_valid}")
        print(f"Message: {result.message}")
        print("-" * 60)


if __name__ == "__main__":
    test_validator()
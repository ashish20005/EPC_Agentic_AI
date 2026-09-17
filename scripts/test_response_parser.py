from app.llm.response_parser import (
    extract_sql_from_response,
)


RESPONSES = [
    "SELECT * FROM projects;",
    """
    ```sql
    SELECT project_name
    FROM projects;
    ```
    """,
    """
    Here is the query:

    SELECT vendor_name
    FROM vendors
    ORDER BY performance_rating DESC;
    """,
]


def test_parser() -> None:
    for index, response in enumerate(
        RESPONSES,
        start=1,
    ):
        sql = extract_sql_from_response(
            response
        )

        print(f"Test {index}")
        print(sql)
        print("-" * 60)


if __name__ == "__main__":
    test_parser()
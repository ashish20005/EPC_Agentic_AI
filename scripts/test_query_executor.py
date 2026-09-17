from pprint import pprint

from app.database.query_executor import execute_safe_query


def test_valid_query() -> None:
    sql = """
    SELECT
        project_name,
        approved_budget,
        project_status
    FROM projects
    WHERE project_status = 'Active'
    ORDER BY approved_budget DESC;
    """

    result = execute_safe_query(sql)

    print("\nVALID QUERY TEST\n")

    pprint(result)


def test_invalid_query() -> None:
    sql = """
    DELETE FROM projects;
    """

    result = execute_safe_query(sql)

    print("\nINVALID QUERY TEST\n")

    pprint(result)


def test_join_query() -> None:
    sql = """
    SELECT
        p.project_name,
        m.material_name,
        po.po_number,
        po.expected_delivery_date,
        md.actual_delivery_date
    FROM material_deliveries AS md
    JOIN purchase_order_items AS poi
        ON md.po_item_id = poi.po_item_id
    JOIN purchase_orders AS po
        ON poi.po_id = po.po_id
    JOIN projects AS p
        ON po.project_id = p.project_id
    JOIN materials AS m
        ON poi.material_id = m.material_id
    WHERE md.delivery_status = 'Delayed'
    ORDER BY p.project_name;
    """

    result = execute_safe_query(sql)

    print("\nJOIN QUERY TEST\n")

    pprint(result)


if __name__ == "__main__":
    test_valid_query()
    test_invalid_query()
    test_join_query()
from app.database.connection import get_connection


def test_delayed_materials_query() -> None:   #tested aquery to check  if its working properly or not
    connection = get_connection()

    try:
        query = """
        SELECT
            p.project_name,
            m.material_name,
            po.po_number,
            po.expected_delivery_date,
            md.actual_delivery_date,
            md.delivery_status
        FROM material_deliveries AS md
        JOIN purchase_order_items AS poi
            ON md.po_item_id = poi.po_item_id
        JOIN purchase_orders AS po
            ON poi.po_id = po.po_id
        JOIN projects AS p
            ON po.project_id = p.project_id
        JOIN materials AS m
            ON poi.material_id = m.material_id
        WHERE p.project_name = ?
          AND md.delivery_status = 'Delayed'
        ORDER BY md.actual_delivery_date;
        """

        rows = connection.execute(
            query,
            ("Project Alpha Refinery Expansion",),
        ).fetchall()

        print("Delayed materials for Project Alpha:\n")

        for row in rows:
            print(
                f"Material: {row['material_name']}\n"
                f"PO: {row['po_number']}\n"
                f"Expected: {row['expected_delivery_date']}\n"
                f"Actual: {row['actual_delivery_date']}\n"
                f"Status: {row['delivery_status']}\n"
            )

        print(f"Total delayed records: {len(rows)}")

    finally:
        connection.close()


if __name__ == "__main__":
    test_delayed_materials_query()
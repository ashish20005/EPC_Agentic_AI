from app.alpha_sql.semantic_validator import (
    detect_required_topic_tables,
    validate_question_topic_alignment,
)


def main() -> None:
    reinf_question = (
        "Give me the material id, correct material name and standard cost "
        "of Reinf Barr, and show the purchase order item ids where this "
        "material was ordered."
    )

    reinf_sql = """
SELECT
    m.material_id,
    m.material_name,
    poi.po_item_id,
    m.standard_cost
FROM materials AS m
JOIN purchase_order_items AS poi
    ON poi.material_id = m.material_id
WHERE m.material_name = 'Reinforcement Bar';
""".strip()

    cases = [
        (
            "purchase order item",
            "Show me the purchase order item ids for this material.",
            {"materials", "purchase_order_items"},
        ),
        (
            "PO item",
            "Show me the PO item ids for this material.",
            {"materials", "purchase_order_items"},
        ),
        (
            "PO header",
            "Show me the PO id and PO number for this material.",
            {"materials", "purchase_orders"},
        ),
        (
            "both item and header",
            "Show the purchase order item id and purchase order number.",
            {"purchase_order_items", "purchase_orders"},
        ),
    ]

    print("=" * 72)
    print("PO ITEM / PO HEADER SEMANTIC TEST")
    print("=" * 72)

    all_passed = True

    for name, question, expected in cases:
        actual = detect_required_topic_tables(question)
        passed = actual == expected
        all_passed = all_passed and passed
        print(f"\n{name}: {'PASS' if passed else 'FAIL'}")
        print(" expected:", sorted(expected))
        print(" actual:  ", sorted(actual))

    errors = validate_question_topic_alignment(
        reinf_sql,
        reinf_question,
    )

    reinf_passed = not errors
    all_passed = all_passed and reinf_passed

    print("\nReinf Barr two-table SQL:", "PASS" if reinf_passed else "FAIL")
    print("errors:", errors)

    print("\n" + "=" * 72)
    print("FINAL RESULT:", "PASS" if all_passed else "FAIL")
    print("=" * 72)


if __name__ == "__main__":
    main()

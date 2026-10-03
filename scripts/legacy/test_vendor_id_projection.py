from __future__ import annotations

from app.alpha_sql.question_intent import (
    build_question_intent,
    detect_direct_projection_columns,
)
from app.alpha_sql.semantic_validator import (
    calculate_semantic_quality,
    detect_required_identifier_columns,
    validate_required_output_columns,
)


BUG_QUESTION = (
    "Find the material called Structral Steal Beam. Show its material id and "
    "correct name, the PO item ids where it appears, the corresponding PO ids "
    "and the vendor ids supplying those orders."
)

GOOD_SQL = """
SELECT
    m.material_id,
    m.material_name,
    poi.po_item_id,
    po.po_id,
    v.vendor_id
FROM materials m
JOIN purchase_order_items poi
    ON poi.material_id = m.material_id
JOIN purchase_orders po
    ON poi.po_id = po.po_id
JOIN vendors v
    ON po.vendor_id = v.vendor_id
WHERE m.material_name = 'Structural Steel Beam';
""".strip()

WRONG_VENDOR_NAME_SQL = """
SELECT
    m.material_id,
    m.material_name,
    poi.po_item_id,
    po.po_id,
    v.vendor_name
FROM materials m
JOIN purchase_order_items poi
    ON poi.material_id = m.material_id
JOIN purchase_orders po
    ON poi.po_id = po.po_id
JOIN vendors v
    ON po.vendor_id = v.vendor_id
WHERE m.material_name = 'Structural Steel Beam';
""".strip()


def check(label: str, fn) -> None:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: FAIL")
        raise
    else:
        print(f"{label}: PASS")


def test_exact_projection() -> None:
    expected = {
        "material_id",
        "material_name",
        "po_item_id",
        "po_id",
        "vendor_id",
    }
    direct = set(detect_direct_projection_columns(BUG_QUESTION))
    intent = build_question_intent(BUG_QUESTION)

    if not expected.issubset(direct):
        raise AssertionError(f"direct projection missing {sorted(expected - direct)}; got={sorted(direct)}")
    if not expected.issubset(intent.required_output_columns):
        raise AssertionError(
            "intent projection missing "
            f"{sorted(expected - set(intent.required_output_columns))}; "
            f"got={sorted(intent.required_output_columns)}"
        )
    if "vendor_name" in intent.required_output_columns:
        raise AssertionError(
            "vendor_name must NOT be required when the user explicitly asks only for vendor ids"
        )



def test_plural_vendor_ids_do_not_imply_vendor_name() -> None:
    required = detect_required_identifier_columns(BUG_QUESTION)
    if "vendor_name" in required:
        raise AssertionError(
            "plural 'vendor ids' is an explicit ID projection and must not imply vendor_name; "
            f"required={sorted(required)}"
        )

def test_good_sql_passes_required_outputs() -> None:
    errors = validate_required_output_columns(GOOD_SQL, BUG_QUESTION)
    if errors:
        raise AssertionError(f"correct vendor_id SQL should satisfy requested outputs; errors={errors}")


def test_wrong_vendor_name_sql_is_rejected() -> None:
    errors = validate_required_output_columns(WRONG_VENDOR_NAME_SQL, BUG_QUESTION)
    if not any("vendor_id" in error for error in errors):
        raise AssertionError(
            "SQL that substitutes vendor_name for requested vendor_id must fail; "
            f"errors={errors}"
        )


def test_good_sql_is_confidence_eligible() -> None:
    quality, warnings = calculate_semantic_quality(GOOD_SQL, BUG_QUESTION)
    if quality < 0.95:
        raise AssertionError(
            f"correct vendor_id SQL should be confidence eligible, got {quality:.3f}; warnings={warnings}"
        )


def test_generic_vendor_list_still_uses_name() -> None:
    intent = build_question_intent("Show me all vendors.")
    if "vendor_name" not in intent.required_output_columns:
        raise AssertionError(
            f"generic vendor listing should still use vendor_name; got={sorted(intent.required_output_columns)}"
        )


def test_vendor_id_filter_does_not_become_output() -> None:
    intent = build_question_intent("Find vendor whose vendor id is 6.")
    if "vendor_name" not in intent.required_output_columns:
        raise AssertionError(
            f"entity lookup by vendor-id filter should identify the vendor by name; got={sorted(intent.required_output_columns)}"
        )
    if "vendor_id" in intent.required_output_columns:
        raise AssertionError(
            f"filter-only vendor_id must not automatically become an output; got={sorted(intent.required_output_columns)}"
        )


def main() -> None:
    print("VENDOR-ID PROJECTION REGRESSION TEST")
    print("=" * 48)
    tests = [
        ("exact material/PO/vendor-id projection", test_exact_projection),
        ("plural vendor ids do not imply vendor name", test_plural_vendor_ids_do_not_imply_vendor_name),
        ("correct vendor_id SQL satisfies outputs", test_good_sql_passes_required_outputs),
        ("vendor_name cannot replace requested vendor_id", test_wrong_vendor_name_sql_is_rejected),
        ("correct SQL is confidence eligible", test_good_sql_is_confidence_eligible),
        ("generic vendor list still returns vendor name", test_generic_vendor_list_still_uses_name),
        ("filter-only vendor id stays a filter", test_vendor_id_filter_does_not_become_output),
    ]

    for label, fn in tests:
        check(label, fn)

    print("\nFINAL RESULT: PASS")


if __name__ == "__main__":
    main()

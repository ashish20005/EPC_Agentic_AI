from __future__ import annotations

from app.alpha_sql import action_executor as ae


def check(label: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"{label}: PASS")


def main() -> None:
    print("UNIVERSAL RESULT-GRAIN / JOIN-CARDINALITY REGRESSION TEST")
    print("=" * 68)

    contractor_q = (
        "give me contractor name and specilisation "
        "for completion percent is 100"
    )
    contractor_contract = ae.build_universal_result_grain_contract(contractor_q)

    check(
        "contractor outputs are recognized without promoting the filter",
        "contractor_name" in contractor_contract
        and "specialisation" in contractor_contract
        and "REQUESTED OUTPUT FIELDS:" in contractor_contract
        and "completion_percentage" not in contractor_contract.split("ANSWER GRAIN:", 1)[0],
    )

    check(
        "A5 universal rules protect answer grain",
        "Prefer EXISTS" in ae.SYSTEM_PROMPT
        and "must NOT silently multiply rows" in ae.SYSTEM_PROMPT
        and "Do not add unrelated joins" in ae.SYSTEM_PROMPT,
    )

    check(
        "A6 universal rules protect answer grain",
        "Preserve the requested answer/result grain" in ae.SQL_REVISION_SYSTEM_PROMPT
        and "Do not collapse legitimate detail-level multiplicity" in ae.SQL_REVISION_SYSTEM_PROMPT,
    )

    po_item_q = (
        "Show all purchase-order items whose actual delivery occurred after "
        "the purchase order's expected delivery date, including PO number, "
        "material name, expected date, actual date, ordered quantity and delivered quantity."
    )
    po_contract = ae.build_universal_result_grain_contract(po_item_q)
    check(
        "detail-level questions are explicitly protected from blind DISTINCT",
        "Do NOT add DISTINCT blindly" in po_contract
        and "Preserve finer-grained rows" in po_contract,
    )

    project_q = (
        "Which projects have delayed activities? Show the project name."
    )
    project_contract = ae.build_universal_result_grain_contract(project_q)
    check(
        "project-level questions receive the same universal contract",
        "UNIVERSAL CARDINALITY RULES:" in project_contract
        and "project_name" in project_contract,
    )

    material_q = (
        "Find the material called Structural Steel Beam and show its material id and name."
    )
    material_contract = ae.build_universal_result_grain_contract(material_q)
    check(
        "material questions receive the same universal contract",
        "UNIVERSAL CARDINALITY RULES:" in material_contract
        and "material_id" in material_contract,
    )

    print("\nFINAL RESULT: PASS")


if __name__ == "__main__":
    main()

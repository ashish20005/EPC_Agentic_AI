"""
Ported from scripts/test_universal_result_grain.py (plan step 0.7).

Checks the universal result-grain contract text and the A5/A6 system prompt
rules that protect answer grain.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.action_handlers import prompt_builders

pytestmark = pytest.mark.unit


def test_contractor_outputs_recognized_without_promoting_filter():
    contractor_q = (
        "give me contractor name and specilisation for completion percent is 100"
    )
    contract = prompt_builders.build_universal_result_grain_contract(contractor_q)

    assert "contractor_name" in contract
    assert "specialisation" in contract
    assert "REQUESTED OUTPUT FIELDS:" in contract
    assert "completion_percentage" not in contract.split("ANSWER GRAIN:", 1)[0]


def test_a5_universal_rules_protect_answer_grain():
    assert "Prefer EXISTS" in prompt_builders.SYSTEM_PROMPT
    assert "must NOT silently multiply rows" in prompt_builders.SYSTEM_PROMPT
    assert "Do not add unrelated joins" in prompt_builders.SYSTEM_PROMPT


def test_a6_universal_rules_protect_answer_grain():
    assert "Preserve the requested answer/result grain" in prompt_builders.SQL_REVISION_SYSTEM_PROMPT
    assert (
        "Do not collapse legitimate detail-level multiplicity"
        in prompt_builders.SQL_REVISION_SYSTEM_PROMPT
    )


def test_detail_level_questions_protected_from_blind_distinct():
    po_item_q = (
        "Show all purchase-order items whose actual delivery occurred after "
        "the purchase order's expected delivery date, including PO number, "
        "material name, expected date, actual date, ordered quantity and delivered quantity."
    )
    contract = prompt_builders.build_universal_result_grain_contract(po_item_q)

    assert "Do NOT add DISTINCT blindly" in contract
    assert "Preserve finer-grained rows" in contract


def test_project_level_questions_receive_universal_contract():
    project_q = "Which projects have delayed activities? Show the project name."
    contract = prompt_builders.build_universal_result_grain_contract(project_q)

    assert "UNIVERSAL CARDINALITY RULES:" in contract
    assert "project_name" in contract


def test_material_questions_receive_universal_contract():
    material_q = "Find the material called Structural Steel Beam and show its material id and name."
    contract = prompt_builders.build_universal_result_grain_contract(material_q)

    assert "UNIVERSAL CARDINALITY RULES:" in contract
    assert "material_id" in contract

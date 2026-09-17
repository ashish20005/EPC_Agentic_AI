from __future__ import annotations

from dataclasses import dataclass

from app.alpha_sql.controller import should_stop_recovery_search_early


@dataclass
class FakeState:
    sql: str
    quality: float
    question: str = "test recovery confidence"
    execution_error: str | None = None

    def __post_init__(self) -> None:
        self.execution_result = {
            "success": True,
            "semantic_success": True,
            "semantic_errors": [],
            "semantic_warnings": [],
            "semantic_quality_score": self.quality,
            "value_grounding_success": True,
            "value_grounding_errors": [],
            "columns": ["value"],
            "rows": [[1]],
        }

    def current_sql(self) -> str:
        return self.sql


@dataclass
class FakeNode:
    state: FakeState


def node(sql: str, quality: float) -> FakeNode:
    return FakeNode(FakeState(sql=sql, quality=quality))


def check(name: str, condition: bool, detail: str) -> bool:
    print(f"{name}: {'PASS' if condition else 'FAIL'}")
    print(f"  {detail}")
    return condition


def main() -> None:
    print("=" * 72)
    print("RECOVERY CONFIDENCE DIAGNOSTICS TEST")
    print("=" * 72)

    passed = True

    low_quality = [
        node("SELECT 1;", 0.76),
        node("SELECT value FROM demo;", 0.72),
    ]
    stop, reason = should_stop_recovery_search_early(
        low_quality,
        recovery_nodes=low_quality,
    )
    passed &= check(
        "low quality is explained",
        (
            not stop
            and "no-high-quality-recovery-evidence" in reason
            and "max_quality=0.760" in reason
            and "threshold=0.95" in reason
        ),
        reason,
    )

    high_quality_diverse = [
        node("SELECT 1 AS value;", 0.99),
        node("SELECT CAST(1 AS INTEGER) AS value;", 0.99),
        node("SELECT 1 AS value;", 0.99),
    ]
    stop, reason = should_stop_recovery_search_early(
        high_quality_diverse,
        recovery_nodes=high_quality_diverse,
    )
    passed &= check(
        "high-quality agreement can stop",
        stop,
        reason,
    )

    same_sql_four = [
        node("SELECT 1 AS value;", 0.99)
        for _ in range(4)
    ]
    stop, reason = should_stop_recovery_search_early(
        same_sql_four,
        recovery_nodes=same_sql_four,
    )
    passed &= check(
        "four matching same-SQL occurrences can stop",
        stop,
        reason,
    )

    print("=" * 72)
    print(f"FINAL RESULT: {'PASS' if passed else 'FAIL'}")
    print("=" * 72)

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

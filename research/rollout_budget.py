"""
Rollout budget chosen from the complexity class. The backend does not use
it: the classification only sets the initial checkpoint (PROCESS_FLOW §15).

Moved from ``app.alpha_sql.query_complexity`` in plan step 1.7. Only research scripts and tests
import it; ``app/`` never does.
"""

from __future__ import annotations

from app.alpha_sql.query_complexity import (
    DEFAULT_COMPLEX_ROLLOUTS,
    DEFAULT_SIMPLE_CONFIDENCE_THRESHOLD,
    DEFAULT_SIMPLE_ROLLOUTS,
    QueryComplexity,
    QueryComplexityResult,
)


def choose_rollout_count(
    classification: QueryComplexityResult,
    *,
    simple_rollouts: int = DEFAULT_SIMPLE_ROLLOUTS,
    complex_rollouts: int = DEFAULT_COMPLEX_ROLLOUTS,
    simple_confidence_threshold: float = (
        DEFAULT_SIMPLE_CONFIDENCE_THRESHOLD
    ),
) -> int:
    """Convert the Qwen classification into either 6 or 12 rollouts."""

    if simple_rollouts <= 0:
        raise ValueError(
            "simple_rollouts must be greater than zero."
        )

    if complex_rollouts <= 0:
        raise ValueError(
            "complex_rollouts must be greater than zero."
        )

    if complex_rollouts < simple_rollouts:
        raise ValueError(
            "complex_rollouts must be greater than or equal to "
            "simple_rollouts."
        )

    if not 0.0 <= simple_confidence_threshold <= 1.0:
        raise ValueError(
            "simple_confidence_threshold must be between 0 and 1."
        )

    if (
        classification.complexity == QueryComplexity.SIMPLE
        and classification.confidence >= simple_confidence_threshold
    ):
        return simple_rollouts

    return complex_rollouts

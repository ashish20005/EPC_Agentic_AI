"""Grounded-confidence evidence groups and the early-stop / healthy-confidence
checks for the MCTS search. Called by ``search.engine`` and ``search.recovery``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.scoring.execution_results import (
    normalize_execution_result,
    question_requires_order_sensitive_result,
)
from app.config import (
    MCTS_COMPLEX_EARLY_STOP_ENABLED,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING,
    MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO,
    MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS,
    MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY,
)
from app.alpha_sql.search.policy import (
    MCTS_EARLY_STOP_MIN_ROLLOUTS,
    MCTS_HEALTHY_CONFIDENCE_MIN_MATCHING,
    MCTS_HEALTHY_CONFIDENCE_MIN_MATCH_RATIO,
)
from app.alpha_sql.search.candidates import (
    is_valid_terminal_node,
    normalize_sql,
)


def _high_quality_confidence_node(
    node: MCTSNode,
) -> float | None:
    """Return semantic quality only for validated high-quality evidence."""

    if not is_valid_terminal_node(node):
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    raw_quality = execution.get("semantic_quality_score")
    if raw_quality is None:
        # Confidence must fail closed when semantic quality was not actually
        # computed. Never assume an unscored terminal candidate is perfect.
        return None

    try:
        quality = float(raw_quality)
    except (TypeError, ValueError):
        return None

    if quality < MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:
        return None

    return quality


def _normalize_confidence_value(value: Any) -> Any:
    """Normalize one execution value for deterministic confidence comparison."""

    if isinstance(value, dict):
        return {
            str(key).lower(): _normalize_confidence_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]).lower(),
            )
        }

    if isinstance(value, (list, tuple)):
        return [_normalize_confidence_value(item) for item in value]

    if isinstance(value, set):
        normalized = [_normalize_confidence_value(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    if isinstance(value, float):
        # SQLite arithmetic can expose tiny binary-float noise even when two
        # SQL formulations represent the same database answer.
        return round(value, 12)

    return value


def _canonical_result_scope(value: Any) -> str:
    """Collapse cosmetic mixed-scope labels to stable semantic scope names."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value or "").strip().lower(),
    ).strip("_")

    if not normalized:
        return ""

    tokens = set(normalized.split("_"))

    if "target" in tokens:
        return "target_entity_details"

    if "peer" in tokens:
        return "peer_comparison"

    # Preserve the actual parent scope while ignoring descriptive suffixes.
    # Examples:
    #   project_scope_materials_purchase_orders -> project_scope
    #   project_scope_fallback                  -> project_scope
    #   vendor_scope_fallback                   -> vendor_scope
    scope_match = re.search(
        r"(?:^|_)([a-z0-9]+)_scope(?:_|$)",
        normalized,
    )
    if scope_match is not None:
        return f"{scope_match.group(1)}_scope"

    if "fallback" in tokens or "broader" in tokens:
        return "broader_scope"

    return normalized


def _execution_rows_as_dicts(
    execution: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Return execution rows as lower-case-key dictionaries when possible."""

    rows = execution.get("rows", [])
    columns = execution.get("columns", [])

    if not isinstance(rows, list):
        return None

    normalized_columns = (
        [str(column).strip().lower() for column in columns]
        if isinstance(columns, list)
        else []
    )

    result: list[dict[str, Any]] = []

    for row in rows:
        if isinstance(row, dict):
            result.append(
                {
                    str(key).strip().lower(): _normalize_confidence_value(value)
                    for key, value in row.items()
                }
            )
            continue

        if (
            isinstance(row, (list, tuple))
            and normalized_columns
            and len(row) == len(normalized_columns)
        ):
            result.append(
                {
                    normalized_columns[index]: _normalize_confidence_value(value)
                    for index, value in enumerate(row)
                }
            )
            continue

        return None

    return result


def _mixed_scope_execution_profile(
    node: MCTSNode,
) -> dict[str, list[dict[str, Any]]] | None:
    """Return scope-separated execution rows for validated mixed-scope answers."""

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    rows = _execution_rows_as_dicts(execution)
    if rows is None or not rows:
        return None

    if not any("result_scope" in row for row in rows):
        return None

    profile: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        if "result_scope" not in row:
            return None

        scope = _canonical_result_scope(row.get("result_scope"))
        if not scope:
            return None

        payload = {key: value for key, value in row.items() if key != "result_scope"}
        profile.setdefault(scope, []).append(payload)

    return profile


def _mixed_scope_signature(
    profile: dict[str, list[dict[str, Any]]],
) -> tuple[tuple[str, int], ...]:
    """Return scope names plus row counts; differing cardinality is disagreement."""

    return tuple(sorted((scope, len(rows)) for scope, rows in profile.items()))


def _informative_scope_columns(
    rows: list[dict[str, Any]],
) -> set[str]:
    """Return columns carrying at least one non-NULL value in one scope."""

    columns: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if value is not None:
                columns.add(key)
    return columns


def _scope_profile_fingerprint(
    profile: dict[str, list[dict[str, Any]]],
    *,
    common_columns: dict[str, set[str]],
    preserve_row_order: bool,
) -> str:
    """Fingerprint only the semantic core shared by equivalent mixed-scope rows.

    High-quality validated SQL variants are allowed to expose additional
    context columns (for example peer contractor_name or project_id). Those
    optional supersets must not split convergence when every shared fact and
    every scope cardinality agrees.
    """

    payload: list[dict[str, Any]] = []

    for scope in sorted(profile):
        columns = sorted(common_columns.get(scope, set()))
        projected_rows = [
            {column: row.get(column) for column in columns} for row in profile[scope]
        ]

        if not preserve_row_order:
            projected_rows.sort(
                key=lambda row: json.dumps(
                    row,
                    sort_keys=True,
                    ensure_ascii=False,
                    default=str,
                )
            )

        payload.append(
            {
                "scope": scope,
                "rows": projected_rows,
            }
        )

    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _build_confidence_evidence_groups(
    terminal_nodes: list[MCTSNode],
) -> tuple[list[list[MCTSNode]], int, bool]:
    """Group high-quality evidence using exact or scope-aware answer agreement.

    Ordinary result sets preserve the historical exact execution fingerprint.
    Mixed-scope UNION answers use a safer semantic-core comparison:
      * scope names are canonicalized;
      * row counts per scope must match exactly;
      * only columns carrying non-NULL information in EVERY high-quality
        candidate of the same scope/cardinality family are compared;
      * extra validated context columns are treated as harmless supersets.

    Because every node admitted here has already passed semantic validation at
    the configured >=0.95 quality threshold, ignoring optional supersets does
    not weaken required-output validation. It only prevents cosmetically wider
    SQL from fragmenting convergence.
    """

    high_quality_nodes = [
        node
        for node in terminal_nodes
        if _high_quality_confidence_node(node) is not None
    ]

    if not high_quality_nodes:
        return [], 0, False

    exact_groups: dict[str, list[MCTSNode]] = {}
    mixed_partitions: dict[
        tuple[tuple[str, int], ...],
        list[tuple[MCTSNode, dict[str, list[dict[str, Any]]]]],
    ] = {}

    for node in high_quality_nodes:
        profile = _mixed_scope_execution_profile(node)
        if profile is None:
            execution = node.state.execution_result
            fingerprint = normalize_execution_result(
                execution,
                preserve_row_order=(
                    question_requires_order_sensitive_result(node.state.question)
                ),
            )
            if fingerprint is not None:
                exact_groups.setdefault(fingerprint, []).append(node)
            continue

        mixed_partitions.setdefault(
            _mixed_scope_signature(profile),
            [],
        ).append((node, profile))

    groups: list[list[MCTSNode]] = list(exact_groups.values())
    mixed_mode_used = False

    for _signature, entries in mixed_partitions.items():
        if not entries:
            continue

        # One mixed-scope candidate still counts as high-quality evidence, but
        # it cannot create convergence by itself.
        common_columns: dict[str, set[str]] = {}
        scopes = set(entries[0][1])

        for scope in scopes:
            per_candidate = [
                _informative_scope_columns(profile[scope]) for _node, profile in entries
            ]
            if per_candidate:
                common = set(per_candidate[0])
                for columns in per_candidate[1:]:
                    common.intersection_update(columns)
                common_columns[scope] = common

        # Fail closed if any scope loses every informative column. This avoids
        # declaring agreement merely because candidates have the same row count.
        if any(not common_columns.get(scope) for scope in scopes):
            for node, _profile in entries:
                execution = node.state.execution_result
                fingerprint = normalize_execution_result(
                    execution,
                    preserve_row_order=(
                        question_requires_order_sensitive_result(node.state.question)
                    ),
                )
                if fingerprint is not None:
                    exact_groups.setdefault(fingerprint, []).append(node)
            continue

        mixed_mode_used = True
        semantic_groups: dict[str, list[MCTSNode]] = {}

        for node, profile in entries:
            fingerprint = _scope_profile_fingerprint(
                profile,
                common_columns=common_columns,
                preserve_row_order=(
                    question_requires_order_sensitive_result(node.state.question)
                ),
            )
            semantic_groups.setdefault(fingerprint, []).append(node)

        groups.extend(semantic_groups.values())

    # exact_groups may have received fallback mixed nodes after groups was
    # initialized; append only groups not already represented.
    represented = {id(node) for group in groups for node in group}
    for group in exact_groups.values():
        missing = [node for node in group if id(node) not in represented]
        if missing:
            groups.append(missing)
            represented.update(id(node) for node in missing)

    return groups, len(high_quality_nodes), mixed_mode_used


def _best_confidence_group(
    terminal_nodes: list[MCTSNode],
) -> tuple[list[MCTSNode], int, bool]:
    """Return strongest high-quality agreement group and evidence diagnostics."""

    groups, total_high_quality, _mixed_mode_used = _build_confidence_evidence_groups(
        terminal_nodes
    )
    if not groups:
        return [], total_high_quality, False

    groups.sort(
        key=lambda group: (
            len(group),
            len(
                {
                    normalize_sql(node.state.current_sql() or "")
                    for node in group
                    if (node.state.current_sql() or "").strip()
                }
            ),
        ),
        reverse=True,
    )

    best_group = groups[0]
    best_is_mixed_scope = bool(best_group) and all(
        _mixed_scope_execution_profile(node) is not None for node in best_group
    )

    return best_group, total_high_quality, best_is_mixed_scope


def _semantic_quality_for_confidence(
    node: MCTSNode,
) -> float | None:
    """Return the semantic quality used by confidence gating."""

    if not is_valid_terminal_node(node):
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    raw_quality = execution.get("semantic_quality_score")
    if raw_quality is None:
        return None

    try:
        return float(raw_quality)
    except (TypeError, ValueError):
        return None


def _recovery_confidence_snapshot(
    terminal_nodes: list[MCTSNode],
    recovery_nodes: list[MCTSNode],
) -> dict[str, Any]:
    """Build recovery diagnostics using the same scope-aware evidence model."""

    recovery_qualities = [
        quality
        for node in recovery_nodes
        if (quality := _semantic_quality_for_confidence(node)) is not None
    ]
    high_quality_recovery = [
        node
        for node in recovery_nodes
        if _high_quality_confidence_node(node) is not None
    ]

    best_nodes, total_high_quality, mixed_scope_mode = _best_confidence_group(
        terminal_nodes
    )
    matching = len(best_nodes)
    match_ratio = matching / total_high_quality if total_high_quality > 0 else 0.0
    distinct_sql = {
        normalize_sql(node.state.current_sql() or "")
        for node in best_nodes
        if (node.state.current_sql() or "").strip()
    }

    return {
        "recovery_valid": len(recovery_qualities),
        "recovery_high_quality": len(high_quality_recovery),
        "recovery_quality_max": (
            max(recovery_qualities) if recovery_qualities else None
        ),
        "recovery_quality_latest": (
            recovery_qualities[-1] if recovery_qualities else None
        ),
        "total_high_quality": total_high_quality,
        "matching": matching,
        "match_ratio": match_ratio,
        "distinct_sql": len(distinct_sql),
        "mixed_scope_mode": mixed_scope_mode,
    }


def _format_recovery_confidence_snapshot(
    snapshot: dict[str, Any],
) -> str:
    """Format one compact recovery-confidence diagnostic line."""

    quality_max = snapshot["recovery_quality_max"]
    quality_latest = snapshot["recovery_quality_latest"]
    return (
        (
            f"recovery_valid={snapshot['recovery_valid']} | "
            f"recovery_high_quality={snapshot['recovery_high_quality']} | "
            f"latest_quality={quality_latest:.3f} | "
            if quality_latest is not None
            else (
                f"recovery_valid={snapshot['recovery_valid']} | "
                f"recovery_high_quality={snapshot['recovery_high_quality']} | "
                "latest_quality=n/a | "
            )
        )
        + (
            f"max_quality={quality_max:.3f} | "
            if quality_max is not None
            else "max_quality=n/a | "
        )
        + (
            f"threshold={MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:.2f} | "
            f"matching={snapshot['matching']}/{snapshot['total_high_quality']} | "
            f"match_ratio={snapshot['match_ratio']:.2f} | "
            f"distinct_sql={snapshot['distinct_sql']} | "
            f"scope_aware={snapshot.get('mixed_scope_mode', False)}"
        )
    )


def _high_quality_result_fingerprint(
    node: MCTSNode,
) -> tuple[str, float] | None:
    """
    Return the executed-answer fingerprint plus semantic quality.

    Reuse reward.py's execution-result normalization so controller
    convergence and reward consistency agree on what counts as the same
    answer.

    For ordinary unordered questions, equivalent result sets are allowed to
    arrive in different SQLite row orders. For explicitly ordered/ranked
    questions, row order remains part of the answer.
    """

    quality = _high_quality_confidence_node(node)
    if quality is None:
        return None

    execution = node.state.execution_result
    if not isinstance(execution, dict):
        return None

    fingerprint = normalize_execution_result(
        execution,
        preserve_row_order=(
            question_requires_order_sensitive_result(node.state.question)
        ),
    )

    if fingerprint is None:
        return None

    return fingerprint, quality


def is_validated_confidence_healthy(
    terminal_nodes: list[MCTSNode],
    *,
    completed_rollouts: int | None,
) -> bool:
    """Return True when validated evidence is already converging.

    Ordinary queries preserve completed-rollout coverage. For mixed-scope
    answers, invalid rollouts are non-evidence: health is measured over
    high-quality validated evidence so optional projection differences do not
    force unnecessary temperature escalation.
    """

    best_nodes, total_high_quality, mixed_scope_mode = _best_confidence_group(
        terminal_nodes
    )
    matching = len(best_nodes)

    if matching <= 0:
        return False

    if mixed_scope_mode:
        denominator = total_high_quality
    else:
        denominator = (
            completed_rollouts if completed_rollouts is not None else total_high_quality
        )

    if denominator <= 0:
        return False

    match_ratio = matching / denominator

    return (
        matching >= MCTS_HEALTHY_CONFIDENCE_MIN_MATCHING
        and match_ratio >= MCTS_HEALTHY_CONFIDENCE_MIN_MATCH_RATIO
    )


def should_stop_complex_search_early(
    terminal_nodes: list[MCTSNode],
    *,
    completed_rollouts: int,
    requested_rollouts: int,
) -> tuple[bool, str]:
    """Stop only after strong grounded answer agreement.

    Historical behavior is preserved for ordinary queries: matching evidence
    must cover >=60% of completed rollouts. Mixed-scope UNION answers use a
    scope-aware evidence denominator instead. Invalid SQL attempts are not
    treated as contradictory database evidence, and harmless optional context
    columns no longer fragment otherwise identical answers.

    Safety gates remain unchanged:
      * minimum completed rollouts (now at least 6),
      * at least the configured matching count (normally 3),
      * configured agreement ratio (normally 60%),
      * >=2 distinct SQL formulations, OR >=4 same-SQL occurrences.
    """

    if not MCTS_COMPLEX_EARLY_STOP_ENABLED:
        return False, "disabled"

    if requested_rollouts < 12:
        return False, "not-complex-budget"

    effective_min_rollouts = max(
        MCTS_COMPLEX_EARLY_STOP_MIN_ROLLOUTS,
        MCTS_EARLY_STOP_MIN_ROLLOUTS,
    )
    if completed_rollouts < effective_min_rollouts:
        return False, "minimum-rollouts-not-reached"

    best_nodes, total_high_quality, mixed_scope_mode = _best_confidence_group(
        terminal_nodes
    )

    if not best_nodes:
        return False, "no-high-quality-valid-results"

    matching = len(best_nodes)

    if matching < MCTS_COMPLEX_EARLY_STOP_MIN_MATCHING:
        return False, "insufficient-result-agreement"

    denominator = total_high_quality if mixed_scope_mode else max(completed_rollouts, 1)
    match_ratio = matching / max(denominator, 1)

    if match_ratio < MCTS_COMPLEX_EARLY_STOP_MIN_MATCH_RATIO:
        return False, "agreement-ratio-too-low"

    distinct_sql = {
        normalize_sql(node.state.current_sql() or "")
        for node in best_nodes
        if (node.state.current_sql() or "").strip()
    }

    if len(distinct_sql) < 2 and matching < 4:
        return False, "needs-more-independent-evidence"

    denominator_label = "high_quality" if mixed_scope_mode else "completed"
    reason = (
        f"matching={matching}/{denominator} {denominator_label}, "
        f"distinct_sql={len(distinct_sql)}, "
        f"min_quality={MCTS_COMPLEX_EARLY_STOP_MIN_SEMANTIC_QUALITY:.2f}, "
        f"scope_aware={mixed_scope_mode}"
    )
    return True, reason

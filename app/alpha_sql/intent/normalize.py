"""Question normalisation and typo repair for intent detection, plus the
``_has`` keyword-match helper. Called by every detector and by
``build_question_intent``.
"""

from __future__ import annotations

import re


def _is_single_typo_edit(token: str, target: str) -> bool:
    """Return True for one small typo edit, including adjacent transposition.

    This helper is deliberately used only for intent-control words, never for
    database values or entity names.
    """

    if token == target:
        return True

    if abs(len(token) - len(target)) > 1:
        return False

    if len(token) == len(target):
        mismatches = [
            index
            for index, (left, right) in enumerate(zip(token, target))
            if left != right
        ]
        if len(mismatches) == 1:
            return True
        if len(mismatches) == 2:
            first, second = mismatches
            return bool(
                second == first + 1
                and token[first] == target[second]
                and token[second] == target[first]
            )
        return False

    shorter, longer = (token, target) if len(token) < len(target) else (target, token)
    short_index = 0
    long_index = 0
    skipped = False

    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
            long_index += 1
            continue

        if skipped:
            return False
        skipped = True
        long_index += 1

    return True


def _closest_control_word(token: str, targets: tuple[str, ...]) -> str | None:
    """Return a unique one-edit control-word correction, otherwise None."""

    matches = [target for target in targets if _is_single_typo_edit(token, target)]
    if len(matches) == 1:
        return matches[0]
    return None


def _repair_intent_control_typos(normalized: str) -> str:
    """Repair conservative typos only where they control query meaning.

    The correction is context-sensitive instead of global.  That means
    ``all balues`` can become ``all values``, but a real database phrase such
    as ``Gate Valve`` is never rewritten to ``Gate Value``.
    """

    tokens = normalized.split()
    if not tokens:
        return normalized

    request_verbs = (
        "show",
        "list",
        "display",
        "return",
        "give",
        "get",
        "find",
        "include",
    )
    polite_lead = {
        "please",
        "can",
        "could",
        "would",
        "will",
        "you",
        "me",
    }

    # Repair the leading request verb only.  This fixes forms such as ``sshow``
    # or ``shwo`` without spell-correcting arbitrary entity/value text.
    for index in range(min(5, len(tokens))):
        token = tokens[index]
        if token in polite_lead:
            continue
        replacement = _closest_control_word(token, request_verbs)
        if replacement is not None:
            tokens[index] = replacement
        break

    full_row_nouns = (
        "details",
        "information",
        "values",
        "fields",
        "columns",
        "records",
        "rows",
    )

    # Repair full-row intent nouns only inside a short ALL/FULL/COMPLETE window.
    # Plural/control forms are intentional: they avoid the classic false positive
    # ``valve`` -> ``value`` while still fixing ``balues`` -> ``values``.
    for index, token in enumerate(list(tokens)):
        if token not in {"all", "full", "complete"}:
            continue

        start = index + 1
        stop = min(len(tokens), index + 6)
        for candidate_index in range(start, stop):
            candidate = tokens[candidate_index]
            if candidate == "the":
                continue
            replacement = _closest_control_word(candidate, full_row_nouns)
            if replacement is not None:
                tokens[candidate_index] = replacement
                break

    return " ".join(tokens)


def _strip_terminal_ui_role_artifact(question: str) -> str:
    """Remove a trailing chat/UI role marker accidentally appended to a query.

    Some frontend transcript paths can leak a final uppercase role token such
    as ``U`` / ``USER`` / ``AI`` / ``ASSISTANT`` into the raw question text.
    That token is transport/UI metadata, not a database filter value.  Strip it
    only when it appears as the final standalone *uppercase* token so normal
    lowercase database values remain untouched.
    """

    raw = question.strip()
    if not raw:
        return raw

    cleaned = re.sub(
        r"\s+(?:U|USER|AI|ASSISTANT)\s*$",
        "",
        raw,
    ).strip()
    return cleaned or raw


def _normalize_and_repair_question(question: str) -> str:
    question = _strip_terminal_ui_role_artifact(question)
    normalized = " ".join(question.lower().strip().split())

    # Preserve the existing meaning-safe corrections used elsewhere in the
    # project, then apply context-sensitive fuzzy repair for intent words.
    replacements = {
        r"\bdetials?\b": "details",
        r"\bdeatils?\b": "details",
        r"\bpurchace\b": "purchase",
    }
    for pattern, replacement in replacements.items():
        normalized = re.sub(pattern, replacement, normalized)

    return _repair_intent_control_typos(normalized)


def _has(q: str, pattern: str) -> bool:
    return re.search(pattern, q, flags=re.IGNORECASE) is not None

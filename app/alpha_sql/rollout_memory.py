"""
Previous-rollout context for the SQL-generation prompt.

The controller summarises the rollouts completed in earlier parallel rounds and
attaches that summary to each worker thread of the next round. A5 prompts read
it, so the LLM sees what earlier rollouts produced (SQL, validity, errors) in
addition to the UCT statistics the tree already carries.

Workers in the same round share one summary: they never see each other's
in-progress results, matching the round-synchronous tree design.
"""

import threading


_MEMORY_LOCAL = threading.local()


def set_previous_rollouts_prompt(prompt: str | None) -> None:
    """Attach the previous-rollout summary to the current worker thread."""

    _MEMORY_LOCAL.prompt = prompt or None


def get_previous_rollouts_prompt() -> str | None:
    """Return the summary for the current thread, or None outside a rollout."""

    return getattr(_MEMORY_LOCAL, "prompt", None)


def clear_previous_rollouts_prompt() -> None:
    """Detach the summary from the current worker thread."""

    if hasattr(_MEMORY_LOCAL, "prompt"):
        delattr(_MEMORY_LOCAL, "prompt")

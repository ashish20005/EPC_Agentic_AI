"""
Golden (characterization) snapshot helper (plan step 0.5).

``assert_golden(name, value)`` compares ``value`` with
``tests/golden/snapshots/<name>.json``. The comparison is on canonical JSON
text, so it is byte-for-byte.

Snapshots are only written when pytest runs with ``--update-golden``. That
flag may only be used in a change that is explicitly about updating
snapshots, with the lead's approval (CLAUDE.md rule 2). A missing snapshot
fails the test rather than being created silently.

Sets have no stable order across processes (PYTHONHASHSEED), so they are
sorted here, in the snapshot, never in production code (plan §6 Phase 0 gate).
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
from pathlib import Path
from typing import Any

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"

_update_mode = False


def set_update_mode(enabled: bool) -> None:
    global _update_mode
    _update_mode = enabled


def to_jsonable(value: Any) -> Any:
    """Convert app objects into plain JSON values with a deterministic order."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return repr(value)
        return value
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump())
    if isinstance(value, dict):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        items = [to_jsonable(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):  # numpy arrays / scalars
        return to_jsonable(value.tolist())
    return repr(value)


def canonical_json(value: Any) -> str:
    return (
        json.dumps(
            to_jsonable(value),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


def assert_golden(name: str, value: Any) -> None:
    path = SNAPSHOT_DIR / f"{name}.json"
    actual = canonical_json(value)

    if _update_mode:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8", newline="\n")
        return

    if not path.exists():
        raise AssertionError(
            f"Golden snapshot {path.name} does not exist. Create it with "
            "`pytest --update-golden` in a change that is explicitly about "
            "adding snapshots."
        )

    expected = path.read_text(encoding="utf-8")
    if actual != expected:
        import difflib

        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile=f"{path.name} (golden)",
                tofile=f"{path.name} (actual)",
                n=2,
            )
        )
        if len(diff) > 6000:
            diff = diff[:6000] + "\n... (diff truncated)\n"
        raise AssertionError(f"Golden snapshot {path.name} changed:\n{diff}")

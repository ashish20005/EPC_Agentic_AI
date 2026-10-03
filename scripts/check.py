"""
Cross-platform equivalent of ``make check`` (plan step 0.8).

Runs ruff (lint only) and the offline test suite. Usage, from the repo root:

    python -m scripts.check            # lint + offline tests
    python -m scripts.check --gate     # also repeat tests under 3 PYTHONHASHSEEDs
"""

from __future__ import annotations

import os
import subprocess
import sys

OFFLINE_TESTS = [sys.executable, "-m", "pytest", "-q", "-m", "not live_llm and not needs_embeddings"]


def _run(command: list[str], env: dict[str, str] | None = None) -> bool:
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, env=env).returncode == 0


def main() -> int:
    ok = _run([sys.executable, "-m", "ruff", "check", "app", "tests", "research"])
    ok = _run(OFFLINE_TESTS) and ok

    if "--gate" in sys.argv:
        for seed in ("1", "2", "3"):
            env = {**os.environ, "PYTHONHASHSEED": seed}
            print(f"--- PYTHONHASHSEED={seed}")
            ok = _run(OFFLINE_TESTS, env=env) and ok

    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

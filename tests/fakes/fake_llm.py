"""
Test double for the LLM (plan step 0.3).

Until the LLM port exists (Phase 2), the fake is installed by replacing every
reference to ``app.llm.client.generate_chat_completion`` held by an already
imported module (see ``install_fake_llm``). The ``tests/conftest.py`` fixture
imports every ``app`` module first, so no caller is missed.

Three modes:

* ``scripted`` - a callable ``(label, messages) -> str`` decides the reply.
* ``replay``   - replies come from a recordings JSON file keyed by
                 ``request_key(label, messages)``. Unknown keys are recorded
                 in ``misses`` and raise ``LLMConnectionError``, so the
                 production fail-safe paths run exactly as they would offline.
* ``record``   - forwards to the real client and stores every reply, so the
                 recordings can be replayed anywhere. Run this only where the
                 real endpoint exists, and keep recordings made from real
                 prompts or data under ``tests/fixtures/private/``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Callable, Literal

Mode = Literal["scripted", "replay", "record"]
Script = Callable[[str, list[dict[str, str]]], str]


def request_key(label: str, messages: list[dict[str, str]]) -> str:
    """Stable key for one LLM request: label plus a hash of the exact prompt."""

    canonical = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{label or 'unlabelled'}:{digest}"


class FakeLLMClient:
    def __init__(
        self,
        mode: Mode = "scripted",
        script: Script | None = None,
        recordings_path: Path | None = None,
    ) -> None:
        self.mode = mode
        self.script = script
        self.recordings_path = recordings_path
        self.recordings: dict[str, str] = {}
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.misses: list[str] = []
        self._lock = threading.Lock()
        self._real = None

        if mode == "scripted" and script is None:
            raise ValueError("scripted mode needs a script callable.")

        if mode == "replay":
            if recordings_path is None or not recordings_path.exists():
                raise FileNotFoundError(f"No recordings at {recordings_path}")
            self.recordings = json.loads(
                recordings_path.read_text(encoding="utf-8")
            )

    # Same signature as app.llm.client.generate_chat_completion.
    def generate_chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 200,
        retries: int = 0,
        timeout_seconds: float | None = None,
        request_label: str | None = None,
    ) -> str:
        from app.llm.client import LLMConnectionError

        # Mirror the real client's argument validation.
        if not messages:
            raise ValueError("messages cannot be empty.")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")
        if retries < 0:
            raise ValueError("retries cannot be negative.")

        label = request_label or ""
        key = request_key(label, messages)

        with self._lock:
            self.calls.append((label, messages))

        if self.mode == "scripted":
            return self.script(label, messages)

        if self.mode == "replay":
            if key not in self.recordings:
                with self._lock:
                    self.misses.append(key)
                raise LLMConnectionError(f"FakeLLMClient: no recording for {key}")
            return self.recordings[key]

        reply = self._real(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            timeout_seconds=timeout_seconds,
            request_label=request_label,
        )
        with self._lock:
            self.recordings[key] = reply
        return reply

    def save_recordings(self) -> None:
        if self.mode != "record" or self.recordings_path is None:
            return
        self.recordings_path.parent.mkdir(parents=True, exist_ok=True)
        self.recordings_path.write_text(
            json.dumps(self.recordings, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )


def install_fake_llm(fake: FakeLLMClient) -> Callable[[], None]:
    """
    Point every loaded module's ``generate_chat_completion`` at ``fake``.

    Returns an ``uninstall`` callable that restores the originals.
    """

    import app.llm.client as client

    original = client.generate_chat_completion
    fake._real = original
    patched: list[tuple[object, str]] = []

    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith(("app", "scripts", "research", "tests")):
            continue
        for attr, value in list(vars(module).items()):
            if value is original:
                setattr(module, attr, fake.generate_chat_completion)
                patched.append((module, attr))

    def uninstall() -> None:
        for module, attr in patched:
            setattr(module, attr, original)

    return uninstall

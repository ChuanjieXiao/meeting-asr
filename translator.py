"""Sentence-by-sentence translation for the live caption stream.

Whisper transcribes in English; this module turns each committed caption line
into Chinese so the UI can show both. Translation runs off the event loop in a
worker thread and results are cached per source string, because SimulStreaming
re-sends a line every time it grows: without the cache the same sentence would
be translated over and over.
"""
from __future__ import annotations

import json
import threading
import urllib.request

from cfg_loader import config


class Translator:
    """Translates English caption lines to the configured target language."""

    SYSTEM = (
        "Translate the given English meeting sentence into concise, natural "
        "Chinese. Keep product names, acronyms and numbers unchanged "
        "(e.g. Kubernetes, EBITDA, SLA, Q3). "
        "Output ONLY the translated text: no pinyin, no explanation, no quotes, "
        "no markdown, no original sentence."
    )

    def __init__(self, llm=None, target: str = "zh"):
        llm = llm or config.llm
        self.base_url = str(llm.get("base_url") or "")
        self.api_key = str(llm.get("api_key") or "")
        self.model = str(llm.get("model") or "")
        self.timeout = float(llm.get("timeout", 20))
        self.target = target
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        if not self.model:
            return False
        if self.base_url.startswith(("http://localhost", "http://127.0.0.1")):
            return True
        return bool(self.api_key)

    def cached(self, text: str) -> str | None:
        with self._lock:
            return self._cache.get(text)

    def translate(self, text: str) -> str:
        """Blocking call: run this in a thread, never on the event loop."""
        text = text.strip()
        if not text:
            return ""
        hit = self.cached(text)
        if hit is not None:
            return hit
        if not self.available():
            return ""

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": text},
            ],
            "temperature": 0.1,
        }
        if config.llm.get("disable_thinking", True):
            body["enable_thinking"] = False
            body["thinking"] = {"type": "disabled"}

        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
            out = (payload["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:
            return f"(翻译失败: {exc})"

        with self._lock:
            self._cache[text] = out
        return out

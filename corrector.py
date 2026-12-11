"""ASR post-editing: repair recognition errors with an LLM using context.

Why this instead of hotword biasing: priming the decoder with a phrase list
forces it toward those words, which produces hallucinations in silence and
glues prefixes onto unrelated text. Post-editing only rewrites text that was
actually spoken, and can use the surrounding sentence to decide — measured
repairs like "slaw" -> "SLA", "this core" -> "this quarter".

The corrected text is what gets translated, so the Chinese matches the English.
"""
from __future__ import annotations

import json
import threading
import urllib.request

from cfg_loader import config


class Corrector:
    """Rewrites an ASR sentence, fixing obvious mishears. Idempotent and cached."""

    SYSTEM = (
        "You are an ASR post-editor for English business and technical meetings. "
        "Fix obvious speech-recognition errors using the surrounding context: "
        "wrong product or company names, garbled acronyms, misheard words, "
        "broken numbers or units.\n"
        "Rules:\n"
        "- Keep everything that is already correct exactly as it is.\n"
        "- Do not paraphrase, summarise, translate or add content.\n"
        "- If nothing is wrong, return the input unchanged.\n"
        "- Output ONLY the corrected sentence, with no quotes or commentary."
    )

    def __init__(self, llm=None):
        llm = llm or config.llm
        self.base_url = str(llm.get("base_url") or "")
        self.api_key = str(llm.get("api_key") or "")
        self.model = str(llm.get("model") or "")
        self.timeout = float(llm.get("timeout", 20))
        # Recent corrected sentences give the model context for ambiguous words
        # ("Aaragru" makes sense only next to "ARR grew 12 percent").
        self._history: list[str] = []
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        if not self.model:
            return False
        if self.base_url.startswith(("http://localhost", "http://127.0.0.1")):
            return True
        return bool(self.api_key)

    def correct(self, text: str) -> str:
        """Blocking: call from a worker thread."""
        text = text.strip()
        if not text or not self.available():
            return text
        with self._lock:
            hit = self._cache.get(text)
            hist = list(self._history[-3:])
        if hit is not None:
            return hit

        user = text
        if hist:
            user = ("Previous sentences (for context only):\n"
                    + "\n".join(f"- {h}" for h in hist)
                    + f"\n\nFix this sentence:\n{text}")

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": user},
            ],
            # Deterministic: a post-editor must not invent variations.
            "temperature": 0.0,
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
                out = (json.loads(resp.read())["choices"][0]["message"]
                       .get("content") or "").strip().strip('"').strip()
        except Exception:
            out = text       # never block the caption on a failed correction

        if not out:
            out = text
        with self._lock:
            self._cache[text] = out
            self._history.append(out)
        return out

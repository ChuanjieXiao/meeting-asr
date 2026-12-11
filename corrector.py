"""ASR post-editing: repair recognition errors with an LLM using context.

Why this instead of hotword biasing: priming the decoder with a phrase list
forces it toward those words, which produces hallucinations in silence and
glues prefixes onto unrelated text. Post-editing only rewrites text that was
actually spoken, and can use the surrounding sentence to decide - measured
repairs like "slaw" -> "SLA", "this core" -> "this quarter".

Context is per speaker. Measured motivation: the term "slaw" is genuinely
ambiguous - given SLA context the model returns SLA, given SOW context it
returns SOW, and with no context at all it invents "flaw". A single shared
history therefore lets one participant's vocabulary corrupt another's line
(speaker A says "SOW", speaker B's "slaw" then "corrects" to SOW). Keeping each
speaker's own recent lines is the part that actually helps.

Window of 8 sentences: terms recur well beyond the previous three sentences
(measured: an acronym introduced 5-6 lines earlier is often the only clue),
while 8 short lines still cost a few hundred tokens.

The corrected text is what gets translated, so the Chinese matches the English.
"""
from __future__ import annotations

import json
import threading
import urllib.request

from cfg_loader import config


class Corrector:
    """Rewrites an ASR sentence, fixing obvious mishears. Cached per (speaker, text)."""

    SYSTEM = (
        "You are an ASR post-editor for English business and technical meetings. "
        "Fix obvious speech-recognition errors using the surrounding context: "
        "wrong product or company names, garbled acronyms, misheard words, "
        "broken numbers or units.\n"
        "Rules:\n"
        # Measured: "slob" was corrected to SLO by sound-alike match even when
        # the same speaker had already said SLA two lines earlier. The term the
        # speaker has already used is a far stronger signal than phonetic
        # similarity, so it must win.
        "- If a garbled word or acronym plausibly refers to a term this speaker "
        "already used in the previous sentences, use THAT exact term.\n"
        "- Keep everything that is already correct exactly as it is.\n"
        "- Do not paraphrase, summarise, translate or add content.\n"
        "- If nothing is wrong, return the input unchanged.\n"
        "- Output ONLY the corrected sentence, with no quotes or commentary."
    )

    # Sentences of the SAME speaker kept as context. Long enough to carry an
    # acronym introduced several lines earlier, short enough to stay cheap and
    # relevant.
    HISTORY_LEN = 8
    # Unknown speaker id used when the caller does not pass one.
    DEFAULT_SPEAKER = "_"

    def __init__(self, llm=None):
        llm = llm or config.llm
        self.base_url = str(llm.get("base_url") or "")
        self.api_key = str(llm.get("api_key") or "")
        self.model = str(llm.get("model") or "")
        self.timeout = float(llm.get("timeout", 20))
        # Per-speaker recent lines. A shared list measurably corrupts lines
        # when two participants use different vocabulary.
        self._history: dict[str, list[str]] = {}
        # Keyed by (speaker, text): the same sentence from two different
        # speakers can legitimately resolve to different corrections.
        self._cache: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        if not self.model:
            return False
        if self.base_url.startswith(("http://localhost", "http://127.0.0.1")):
            return True
        return bool(self.api_key)

    def correct(self, text: str, speaker: str | None = None) -> str:
        """Blocking: call from a worker thread.

        `speaker` scopes both the context and the cache. Passing None keeps the
        old global behaviour, so existing callers keep working.
        """
        text = text.strip()
        if not text or not self.available():
            return text
        who = speaker or self.DEFAULT_SPEAKER
        key = (who, text)
        with self._lock:
            hit = self._cache.get(key)
            hist = list(self._history.get(who, [])[-self.HISTORY_LEN:])
        if hit is not None:
            return hit

        user = text
        if hist:
            user = ("Previous sentences from the SAME speaker (context only):\n"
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
            self._cache[key] = out
            bucket = self._history.setdefault(who, [])
            bucket.append(out)
            # Bound memory on a very long meeting.
            if len(bucket) > self.HISTORY_LEN * 2:
                del bucket[: -self.HISTORY_LEN]

        return out

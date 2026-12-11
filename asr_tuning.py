"""Runtime tuning for WhisperLiveKit's LocalAgreement backend.

Upstream hardcodes beam_size=5 (and word timestamps) inside the transcribe
call, so neither the config nor the CLI can lower them. For live meetings the
beam search cost is paid over and over: LocalAgreement re-decodes an
overlapping window on every audio chunk, so a greedy (beam=1) decode is roughly
25% faster with the same transcript on English speech.

This module patches the method in place at import time. It is deliberately a
no-op if upstream changes shape: the goal is to never crash the server because
of a monkeypatch.
"""
from __future__ import annotations

import functools
import inspect
import logging

log = logging.getLogger(__name__)


def apply() -> bool:
    try:
        from whisperlivekit.local_agreement import backends as bk
    except Exception as exc:            # upstream layout changed
        log.warning("ASR tuning skipped (import): %s", exc)
        return False

    cls = getattr(bk, "FasterWhisperASR", None)
    if cls is None or not hasattr(cls, "transcribe"):
        log.warning("ASR tuning skipped: FasterWhisperASR.transcribe not found")
        return False

    original = cls.transcribe

    @functools.wraps(original)
    def transcribe(self, audio, init_prompt=""):
        segments, info = self.model.transcribe(
            audio,
            language=self.original_language,
            initial_prompt=init_prompt,
            # Greedy decoding: the dominant cost saver for streaming.
            beam_size=1,
            # word_timestamps must stay True: upstream ts_words() iterates
            # segment.words, which is None when timestamps are off (that made
            # transcription fail with "NoneType is not iterable").
            word_timestamps=True,
            condition_on_previous_text=True,
            vad_filter=False,
            **{k: v for k, v in self.transcribe_kargs.items()
               if k not in {"beam_size", "word_timestamps", "vad_filter"}},
        )
        return list(segments)

    cls.transcribe = transcribe
    log.info("ASR tuning applied: beam_size=1")
    return True

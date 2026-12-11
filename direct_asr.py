"""Direct streaming ASR: faster-whisper on fixed-size windows, no re-decoding.

Why not WhisperLiveKit: its LocalAgreement policy re-decodes an overlapping
window on every audio chunk (we measured 11 decodes for 8 s of audio, RTF > 1),
so lag grows without bound. SimulStreaming is incremental but proved unstable
with a local CTranslate2 encoder + PyTorch decoder (it intermittently returned
an empty transcript).

This module decodes only NEW audio: every time AUDIO_WINDOW seconds have
accumulated, that slice is transcribed once and appended. Measured RTF ~0.1
(10x realtime) with complete, correctly segmented text.
"""
from __future__ import annotations

import asyncio
import queue
import threading

from cfg_loader import config


class DirectASR:
    """Single-producer, single-consumer streaming transcription."""

    # How much audio to accumulate before decoding. Larger windows decode less
    # often (lower RTF) and produce more coherent sentences; 4 s measured RTF
    # 0.065 with clean sentence boundaries, versus 0.138 and chopped words at 2 s.
    AUDIO_WINDOW = 4.0
    SAMPLE_RATE = 16000

    def __init__(self):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            str(config.model_dir),
            device="cpu",
            compute_type="int8",
        )
        self.language = str(config.asr.get("language", "en"))
        # A short phrase list conditions the decoder, like a primer.
        self.hotwords = str(config.asr.get("hotwords") or "").strip()
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._pending = bytearray()
        self._closed = threading.Event()
        self._results: "asyncio.Queue[str]" = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Begin the decode worker thread.

        `loop` must be the event loop of the calling coroutine: this method may
        be invoked from an executor thread, where get_running_loop() raises.
        """
        self._loop = loop
        threading.Thread(target=self._worker, daemon=True, name="direct-asr").start()

    def feed(self, pcm: bytes) -> None:
        self._queue.put(pcm)

    def close(self) -> None:
        self._closed.set()
        self._queue.put(b"")

    async def results(self):
        """Yield finalized caption segments as they are decoded."""
        while True:
            item = await self._results.get()
            if item is None:
                return
            yield item

    # Decode when a pause is found so each segment is a complete utterance.
    # Hard-cutting on a fixed window sliced words in half, which then produced
    # garbled translations.
    SILENCE_RMS = 0.010        # amplitude below this counts as silence
    SILENCE_MIN_S = 0.25       # this much trailing silence ends a segment
    MAX_SEGMENT_S = 8.0        # decode anyway if nobody pauses
    MIN_SEGMENT_S = 0.6        # ignore very short blips

    def _worker(self) -> None:
        """Accumulate speech into utterances and decode each one once.

        Silence is dropped rather than buffered: feeding a long silent stretch
        to Whisper makes it hallucinate ("4.", "2.", "3." ... we saw a stream of
        invented numbers). Audio only starts buffering after the level rises,
        and a trailing pause ends the utterance.
        """
        import numpy as np

        win_bytes = int(0.1 * self.SAMPLE_RATE) * 2          # 100 ms frames
        silence_bytes = int(self.SILENCE_MIN_S * self.SAMPLE_RATE) * 2
        max_bytes = int(self.MAX_SEGMENT_S * self.SAMPLE_RATE) * 2
        min_bytes = int(self.MIN_SEGMENT_S * self.SAMPLE_RATE) * 2
        trailing_silence = 0
        in_speech = False

        while True:
            chunk = self._queue.get()
            if not chunk:
                if self._closed.is_set():
                    break
                continue
            self._pending.extend(chunk)

            if len(self._pending) < win_bytes:
                continue

            tail = np.frombuffer(bytes(self._pending[-win_bytes:]), dtype="<i2")
            rms = float(np.sqrt(np.mean((tail.astype("float32") / 32768.0) ** 2)))

            if rms >= self.SILENCE_RMS:
                in_speech = True
                trailing_silence = 0
            elif in_speech:
                trailing_silence += win_bytes
                if trailing_silence >= silence_bytes:
                    self._flush(trailing_silence, min_bytes)
                    trailing_silence = 0
                    in_speech = False
                    continue
            else:
                # Nothing but silence so far: keep the buffer empty so the
                # segment never starts with a long silent lead-in.
                keep = min(len(self._pending), win_bytes)
                if len(self._pending) > keep:
                    del self._pending[:-keep]
                continue

            if in_speech and len(self._pending) >= max_bytes:
                # Long continuous speech with no pause: cut to stay live.
                self._flush(0, min_bytes)
                trailing_silence = 0

        if in_speech and len(self._pending) >= min_bytes:
            self._decode_and_post(bytes(self._pending))
        self._post(None)

    def _flush(self, cut_tail: int, min_bytes: int) -> None:
        """Decode the buffered audio, keeping `cut_tail` bytes for context."""
        total = len(self._pending) - cut_tail
        if total < min_bytes:
            return
        seg = bytes(self._pending[:total])
        del self._pending[:total]
        self._decode_and_post(seg)

    def _decode_and_post(self, pcm: bytes) -> None:
        import numpy as np

        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        try:
            segments, _info = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                word_timestamps=False,
                vad_filter=True,          # trims leading/trailing silence
                condition_on_previous_text=False,
                # Domain terms bias decoding toward the correct spelling:
                # without this the base model hears "Kubernetes" as "Cuba".
                initial_prompt=self.hotwords or None,
            )
            text = "".join(s.text for s in segments).strip()
        except Exception as exc:
            text = ""
            print(f"[direct-asr] decode failed: {exc}", flush=True)
        if text:
            for sentence in self.split_sentences(text):
                self._post(sentence)

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Break a decoded window into complete sentences where possible.

        A window can straddle a sentence boundary; posting each complete
        sentence separately keeps caption lines readable and gives the
        translator a self-contained unit.
        """
        import re

        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _post(self, text: str | None) -> None:
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._results.put_nowait, text)

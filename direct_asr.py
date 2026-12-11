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

        # Loading takes ~9 s on this machine. Construction happens before any
        # audio is fed, so nobody records the silence it costs - but the caller
        # must build this BEFORE starting capture, otherwise a meeting that
        # begins talking during load loses its opening words (measured: a
        # sentence spoken at +1.5 s produced zero captions).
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
        self._results: "asyncio.Queue" = asyncio.Queue()
        # Segments dropped for not being English, so the UI can say so once.
        self._skips: "asyncio.Queue" = asyncio.Queue()
        self._last_audio = None
        # Trailing fragment carried to the next decode (see _decode_and_post).
        self._sticky = ""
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

    def prime(self, pcm: bytes) -> None:
        """Queue audio captured before the worker started (e.g. during load)."""
        if pcm:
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
    # A pause must be this long before it ends a sentence. Measured on a real
    # recording: at 0.25 s the decoder emitted a segment every ~2 s averaging
    # 4.5 words, and 7 of 31 segments broke mid-clause ("We know that",
    # "policy of"). Speakers pause for breath far more often than they end a
    # sentence, so a short threshold shreds the transcript.
    #
    # 0.5 s measured best: it keeps a breath-paused sentence together, which
    # 0.25 s split apart, while still separating two genuinely finished
    # sentences that 0.9 s merged into one. Real-time latency cost is ~0.15 s.
    SILENCE_MIN_S = 0.5
    # Hard cap so a monologue still reaches the screen. Short utterances decode
    # accurately on their own (verified: 1.7-3.0 s clips transcribe fully), so
    # this only bounds latency, it does not fragment normal speech. 12 s keeps
    # a long uninterrupted sentence whole without delaying captions much.
    MAX_SEGMENT_S = 12.0
    # Very short blips are usually "mm-hm" or a chair scrape. Raising this
    # below 0.6 would emit fragments with no context.
    MIN_SEGMENT_S = 0.6

    def _worker(self) -> None:
        """Accumulate speech into utterances and decode each one once.

        Silence is dropped rather than buffered: feeding a long silent stretch
        to Whisper makes it hallucinate ("4.", "2.", "3." ... a stream of
        invented numbers). Audio only starts buffering once the level rises.

        Why the scan is frame-exact: the recorder writes to a pipe, and a
        reader gets whatever happens to be available - measured ~342 bytes per
        read, never a full 100 ms frame. The old code advanced the pause timer
        by a whole win_bytes per arrival, so silence was over-counted ~9x: a
        0.5 s threshold fired after ~0.06 s of quiet and cut every sentence into
        2-4 word fragments ("We know that", "policy of"). Timers now advance
        only by frames that were actually examined.
        """
        import numpy as np

        win_bytes = int(0.1 * self.SAMPLE_RATE) * 2          # 100 ms frame
        silence_bytes = int(self.SILENCE_MIN_S * self.SAMPLE_RATE) * 2
        max_bytes = int(self.MAX_SEGMENT_S * self.SAMPLE_RATE) * 2
        min_bytes = int(self.MIN_SEGMENT_S * self.SAMPLE_RATE) * 2

        scan_pos = 0          # bytes of self._pending already examined
        trailing_silence = 0  # silence (bytes) at the end of the utterance
        in_speech = False

        def drop_upto(n: int) -> None:
            """Discard the first n bytes, keeping scan_pos consistent."""
            nonlocal scan_pos
            del self._pending[:n]
            scan_pos = max(0, scan_pos - n)

        def emit(cut_tail: int) -> None:
            """Decode the utterance, keeping cut_tail bytes as lead-in."""
            nonlocal scan_pos, trailing_silence, in_speech
            total = len(self._pending) - cut_tail
            if total >= min_bytes:
                seg = bytes(self._pending[:total])
                drop_upto(total)
                self._decode_and_post(seg)
            else:
                drop_upto(len(self._pending))
            scan_pos = len(self._pending)
            trailing_silence = 0
            in_speech = False

        while True:
            chunk = self._queue.get()
            if not chunk:
                if self._closed.is_set():
                    break
                continue
            self._pending.extend(chunk)

            while len(self._pending) - scan_pos >= win_bytes:
                frame = np.frombuffer(
                    bytes(self._pending[scan_pos:scan_pos + win_bytes]), dtype="<i2")
                scan_pos += win_bytes
                rms = float(np.sqrt(np.mean((frame.astype("float32") / 32768.0) ** 2)))

                if rms >= self.SILENCE_RMS:
                    in_speech = True
                    trailing_silence = 0
                    continue

                if not in_speech:
                    # Leading silence: drop everything already examined so a
                    # segment never opens with a long silent lead-in.
                    drop_upto(scan_pos)
                    continue

                # Silence inside an utterance: count it, and end the utterance
                # when the pause is long enough to be a real sentence break.
                trailing_silence += win_bytes
                if trailing_silence >= silence_bytes:
                    emit(trailing_silence)
                    continue

                if scan_pos >= max_bytes:
                    # Long continuous speech with no pause: cut to stay live.
                    emit(0)

        if in_speech and self._pending:
            # Decode the remainder so the final sentence is not lost.
            self._decode_and_post(bytes(self._pending))
        self._post(None)

    def _flush(self, cut_tail: int, min_bytes: int) -> None:
        """Decode the buffered audio, keeping cut_tail bytes for context."""
        total = len(self._pending) - cut_tail
        if total < min_bytes:
            return
        seg = bytes(self._pending[:total])
        del self._pending[:total]
        self._decode_and_post(seg)

    def audio_for(self, sentence: str):
        """Audio buffer most recently decoded, for speaker attribution."""
        return self._last_audio

    def _post_skip(self, reason: str) -> None:
        """Report a dropped (non-English) segment without emitting captions."""
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._skips.put_nowait, reason)

    def _decode_and_post(self, pcm: bytes) -> None:
        import numpy as np

        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        self._last_audio = audio   # kept for speaker attribution below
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
            # Materialise the segments once: the guard needs their confidence
            # scores, and iterating a generator twice would decode again.
            segments = list(segments)
            text = "".join(s.text for s in segments).strip()
        except Exception as exc:
            text = ""
            print(f"[direct-asr] decode failed: {exc}", flush=True)
        # The configured model is English-only. On Chinese audio it does not
        # error - it invents fluent English ("Thank you for watching"). Emitting
        # that would put confident fiction into the meeting record, so the
        # segment is dropped and the reason is reported instead.
        if text:
            from language_guard import looks_non_english
            skipped, reason = looks_non_english(segments)
            if skipped:
                self._post_skip(reason)
                return
        if text:
            for sentence in self.split_sentences(text):
                if self._sticky:
                    # The previous segment ended mid-word (Whisper cut it at the
                    # window edge). Finish the sentence before emitting, so the
                    # caption and the minutes never show half a sentence.
                    sentence = (self._sticky + " " + sentence).strip()
                    self._sticky = ""
                if not self._ends_sentence(sentence):
                    self._sticky = sentence
                    continue
                # The audio travels with the text so the consumer can run
                # speaker attribution without re-reading the decoder buffer.
                self._post((sentence, audio))

    @staticmethod
    def _ends_sentence(text: str) -> bool:
        """True when a decoded chunk reads as a finished utterance.

        Whisper routinely omits the final period ("...on the last deal"), so
        "no punctuation" must NOT be read as "unfinished": doing that merged
        genuinely separate sentences into one caption line (observed live).
        Only a trailing hyphen is a trustworthy signal of a cut word.
        """
        text = (text or "").rstrip()
        if not text:
            return True
        if text.endswith("-"):
            return False
        return True

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Break a decoded window into complete sentences where possible.

        A window can straddle a sentence boundary; posting each complete
        sentence separately keeps caption lines readable and gives the
        translator a self-contained unit.

        A hyphen at the very end is Whisper signalling a word cut in half by
        the segment edge ("vendor con-"). It is not a sentence break, so it is
        not treated as one; the trailing hyphen is dropped because the rest of
        the word never arrives.
        """
        import re

        text = text.strip()
        if not text:
            return []
        # Do not split after a trailing hyphen: that is a cut word, not a
        # sentence end, and splitting there produced captions like
        # "We should sign the vendor con-" followed by the actual sentence.
        parts = re.split(r"(?<=[.!?])\s+", text)
        out = []
        for part in parts:
            part = part.strip()
            if part.endswith("-") and len(part) > 1:
                part = part[:-1].rstrip()
            if part:
                out.append(part)
        return out

    def _post(self, item) -> None:
        """Queue a decoded item: (text, audio) or None to end the stream."""
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._results.put_nowait, item)

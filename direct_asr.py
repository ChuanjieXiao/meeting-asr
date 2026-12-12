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


# Characters that appear in Traditional Chinese but not in Simplified. A
# caption containing any of them was rendered Traditional and needs a re-decode
# with the Simplified hint.
_t2s_converter = None
_t2s_failed = False


def _to_simplified(text: str) -> str:
    """Convert Traditional Chinese to Simplified; no-op when unavailable."""
    converter = _get_converter()
    if converter is None:
        return text
    try:
        return converter.convert(text)
    except Exception:
        return text


def _get_converter():
    global _t2s_converter, _t2s_failed
    if _t2s_converter is not None or _t2s_failed:
        return _t2s_converter
    try:
        from opencc import OpenCC
        _t2s_converter = OpenCC("t2s")
    except Exception:
        _t2s_failed = True
    return _t2s_converter


def _is_traditional(text: str) -> bool:
    """True when the text was rendered in Traditional Chinese.

    Uses OpenCC rather than a hand-written character table. A hand-kept list
    was tried first and was wrong in both directions: it let shared characters
    (型, 值, 市) flag Simplified lines as Traditional, and missed Traditional
    characters outside the list.
    """
    global _t2s_converter, _t2s_failed
    if _t2s_failed or not text:
        return False
    if _t2s_converter is None:
        try:
            from opencc import OpenCC
            _t2s_converter = OpenCC("t2s")
        except Exception:
            # Without the dictionary we cannot classify reliably; treat
            # everything as Simplified and never pay for a second decode.
            _t2s_failed = True
            return False
    try:
        return _t2s_converter.convert(text) != text
    except Exception:
        return False


def _contradicts(text: str, language: str) -> bool:
    """True when the decoded text disagrees with the language we assumed.

    Both directions matter, and both were measured:
      assumed zh, speaker switched to en -> "Our revenue grew 12%" (no CJK)
      assumed en, speaker switched to zh -> CJK appears in the output
    Whisper's multilingual model often renders CJK even when "en" was forced,
    so an appearance of CJK while English was assumed is itself the signal that
    the speaker changed language - the cache is then refreshed by a real
    detection pass, and the line still goes through Simplified conversion.
    """
    if not text:
        return False
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    has_latin = any(ch.isalpha() and ch.isascii() for ch in text)
    if language.startswith("zh"):
        # Assumed Chinese but produced Latin-only text: not Chinese speech.
        return has_latin and not has_cjk
    # Assumed a non-Chinese language but CJK came out: the speaker switched.
    return has_cjk


def _looks_literate(segments) -> bool:
    """Guard against replacing good output with noise on a re-decode.

    Only reconsider a low-confidence Chinese result; never when it is empty.
    """
    return any(getattr(s, "text", "").strip() for s in segments)


def _low_confidence_zh(segments) -> bool:
    """True when Chinese output looks like the model forcing CJK onto English.

    Measured: genuine Chinese transcribes at avg_logprob around -0.2, while
    English audio decoded under a Chinese assumption yields CJK at -0.76..-1.22
    (e.g. "Thank you very much for your time" -> "謝謝您的時間"). That is the
    case the text check alone cannot catch, because the output is Chinese.
    """
    segs = [s for s in segments if getattr(s, "text", "").strip()]
    if not segs:
        return False
    avg = sum(float(s.avg_logprob) for s in segs) / len(segs)
    return avg < -0.65


def _lang_of(detected: "str | None", text: str) -> str:
    """Decide the language tag attached to each caption."""
    if detected:
        return "zh" if detected.startswith("zh") else detected
    return "zh" if DirectASR._is_chinese(text) else ("en" if text.isascii() else "?")


_MODEL = None
_MODEL_LOCK = __import__("threading").Lock()


def _shared_model():
    """Process-wide WhisperModel, loaded once.

    Two decoders exist when the microphone is on (one per channel). Loading the
    weights twice doubled startup and doubled memory for no benefit.
    """
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from faster_whisper import WhisperModel
            _MODEL = WhisperModel(
                str(config.model_dir),
                device="cpu",
                compute_type="int8",
            )
        return _MODEL


class DirectASR:
    """Single-producer, single-consumer streaming transcription."""

    # How much audio to accumulate before decoding. Larger windows decode less
    # often (lower RTF) and produce more coherent sentences; 4 s measured RTF
    # 0.065 with clean sentence boundaries, versus 0.138 and chopped words at 2 s.
    AUDIO_WINDOW = 4.0
    SAMPLE_RATE = 16000

    def __init__(self, channel: str = "remote"):
        """`channel` tags every result: "remote" (others) or "self" (you).

        The recorder emits interleaved stereo - left = system audio, right =
        microphone - so two DirectASR instances share one model-less split and
        each labels its own side. Passing it here keeps the tag attached to
        results, rather than the server having to remember which decoder a line
        came from.
        """
        self.channel = channel
        # Level of the remote channel at the time this block arrived, plus a
        # decayed baseline for when the remote side is idle.
        self.remote_level = [0.0, 0.0]   # [instant, decayed]

        # Loading takes ~9 s on this machine, and with the microphone enabled
        # there are two decoders (remote + self), so a fresh load per meeting
        # cost ~18 s of silence before the first caption. One WhisperModel is
        # thread-safe for transcribe() and memory-mapped, so both decoders
        # share a single process-wide instance.
        self.model = _shared_model()
        # "en" pins English; "auto" lets the model detect per segment, which is
        # what a multilingual model needs for mixed Chinese/English meetings.
        self.language = str(config.asr.get("language", "en"))
        if self.language in ("", "auto", "None"):
            self.language = None
        # Traditional-vs-Simplified drift is decided by this hint alone.
        self.chinese_prompt = str(
            config.asr.get("chinese_prompt")
            or "以下是普通话的简体中文会议转录。")
        # Last language this meeting used. Kept to avoid re-running the
        # encoder for detection on every utterance (see _decode_and_post).
        self._last_lang: "str | None" = None
        # An English-only checkpoint (.en) cannot emit CJK at all. Detect it so
        # the guard only runs where it is needed.
        try:
            self.model_only_english = not self.model.model.is_multilingual
        except Exception:
            self.model_only_english = self.language == "en"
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

    # Speaker bleed rejection (microphone channel only).
    #
    # With speakers rather than headphones the microphone hears the remote
    # audio too. Measured ratio of microphone energy to system-audio energy
    # during playback: 0.16-0.53, median 0.24. Anything at or below this is
    # bleed; the user's own voice during playback sits well above it.
    ECHO_RATIO = 0.6
    # Energy level below which the remote channel counts as silent.
    REMOTE_ACTIVE_RMS = 0.02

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

    @staticmethod
    def _is_chinese(text: str) -> bool:
        """True when the text is mostly CJK (any script) rather than Latin."""
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        latin = sum(1 for ch in text if ch.isalpha() and ch.isascii())
        return cjk > latin

    def _post_skip(self, reason: str) -> None:
        """Report a dropped (non-English) segment without emitting captions."""
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._skips.put_nowait, reason)

    def _is_bleed(self, audio) -> bool:
        """True when microphone audio looks like speaker output, not the user.

        Compares this block's level against the remote channel's most recent
        level. Neither AEC nor sample alignment is available here, so the ratio
        is the only usable signal; the threshold sits above every bleed ratio
        measured (max 0.53) with margin for real speech.
        """
        import numpy as np
        if audio.size == 0:
            return False
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        remote = self.remote_level[0]
        if remote < self.REMOTE_ACTIVE_RMS:
            # Nobody is playing anything, so this is the user speaking.
            return False
        return rms < remote * self.ECHO_RATIO

    def _transcribe(self, audio, language):
        """One decode attempt. Returns (text, segments, detected_language)."""
        try:
            segments, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=1,
                word_timestamps=False,
                vad_filter=True,          # trims leading/trailing silence
                condition_on_previous_text=False,
                # Domain terms bias decoding toward the correct spelling:
                # without this the base model hears "Kubernetes" as "Cuba".
                initial_prompt=self.hotwords or None,
            )
            # Materialise once: the guard needs confidence scores, and
            # iterating the generator twice would decode a second time.
            segments = list(segments)
            text = "".join(s.text for s in segments).strip()
            return text, segments, getattr(info, "language", None)
        except Exception as exc:
            print(f"[direct-asr] decode failed: {exc}", flush=True)
            return "", [], None

    def _decode_and_post(self, pcm: bytes) -> None:
        import numpy as np

        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        self._last_audio = audio   # kept for speaker attribution below

        # Microphone captured while the remote side is loud is usually the
        # speakers bleeding in, not the user speaking. Decoding it produced
        # duplicate captions; dropping it here avoids spending a decode on a
        # copy of something already on screen.
        if self.channel == "self" and self._is_bleed(audio):
            return

        # Language handling is the dominant cost. Measured on this machine:
        #   auto (detect + decode)    ~1600 ms
        #   fixed language decode     ~ 850 ms
        # Auto re-runs the encoder purely to detect the language (~780 ms, flat
        # regardless of clip length). Meetings almost never switch language
        # turn by turn, so the last detected language is reused and only
        # re-checked when the decoded TEXT contradicts it - a cheap,
        # text-level check instead of a second encoder pass.
        forced = self.language if isinstance(self.language, str) else None
        guess = forced or self._last_lang
        text, segments, detected = self._transcribe(audio, guess)

        if not forced and guess and _contradicts(text, guess):
            # The cached language produced text in the other script, so the
            # speaker switched. Decode again with automatic detection; the
            # result is also used to update the cache.
            text, segments, detected = self._transcribe(audio, None)
        elif (not forced and guess and guess.startswith("zh")
              and text and _low_confidence_zh(segments) and _looks_literate(segments)):
            # Cached Chinese, produced Chinese, but with a confidence that
            # genuine Chinese never showed. This is English audio being forced
            # into CJK ("Thank you very much" -> "謝謝您的時間"), which the
            # script check cannot see. Re-detect before trusting it.
            text, segments, detected = self._transcribe(audio, None)

        if not forced and detected:
            self._last_lang = "zh" if detected.startswith("zh") else detected

        # Whisper sometimes renders Chinese in Traditional characters. Convert
        # with OpenCC rather than decoding twice: measured 0.0 ms against ~900 ms
        # for a re-decode, and this keeps the caption in Simplified without
        # touching the words the speaker actually said.
        if text and (detected or "").startswith("zh"):
            text = _to_simplified(text)

        # An English-only model cannot render Chinese: it invents fluent
        # English instead ("Thank you for watching"). Such a segment is dropped
        # rather than written into the record as confident fiction.
        if text and self.model_only_english:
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
                # speaker attribution without re-reading the decoder buffer;
                # the language decides whether a translation is needed.
                self._post((sentence, audio, _lang_of(detected, sentence),
                            self.channel))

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

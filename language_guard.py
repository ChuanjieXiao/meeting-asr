"""Detect audio that the English-only model cannot transcribe.

Why this exists: the configured model is whisper-*.en, which has an English-only
vocabulary. Fed Chinese it does not fail loudly - it fabricates fluent English.
Measured on real Chinese audio:

    我们这季度的年经常性收入增长百分之十二。
    -> "If you want to learn more about the Chinese culture, please visit our website."

    -> "Thank you for watching, and I hope to see you again in the next video!"

Worse than useless in a meeting record: it is confident, plausible, and wrong.

Why not whisper's own language detection: an .en model reports language="en"
with probability 1.00 for every input, Chinese included, because the language
detection head is not trained on a single-language vocabulary. Verified on five
Chinese clips - all reported en/1.00.

So the signal is the decoder's own confidence, which does differ sharply:

    English speech      avg_logprob -0.15 .. -0.50   (median -0.24)
    Chinese speech      avg_logprob -1.03 .. -2.06   (median -1.33)

The gap is wide and clean. Two guards keep it from rejecting legitimate English:
- Short English phrases score lower ("Thanks." measured -0.64), so the
  threshold sits below that.
- Low volume and noise (10 dB SNR, 0.1x gain) barely move the score at all,
  measured -0.20 .. -0.25, so those do not need handling.

The model also falls into known YouTube-outro hallucinations on such input
("thanks for watching", "like and subscribe"). Those are treated as an extra
signal, never on their own: "Thank you for the update" is a legitimate English
sentence and must still pass.
"""
from __future__ import annotations

import re

# Below this average log probability, the decoder was guessing rather than
# reading English. Sits between the measured English worst case (-0.50) and the
# measured Chinese best case (-1.03), with margin on the English side because
# wrongly discarding real speech is the more damaging mistake.
MIN_LOGPROB = -0.75

# Phrases the model emits when it hallucinates on non-English input. Matched
# case-insensitively; used only in combination with low confidence.
_HALLUCINATION = re.compile(
    r"(thank(s| you)? for (watching|joining|tuning)|"
    r"(like|share) and subscribe|subscribe to (my|our|the) channel|"
    r"see you (again )?(in the )?next|"
    r"(hope|i hope) you (enjoy|liked) (this|the) video|"
    r"don't forget to subscribe)",
    re.IGNORECASE)


def looks_non_english(segments, min_logprob: float = MIN_LOGPROB) -> tuple[bool, str]:
    """True when a decode looks like the model guessing on non-English audio.

    `segments` are faster-whisper segments (avg_logprob, text). Returns the
    verdict plus a short reason, for logging and the UI notice.
    """
    segs = [s for s in segments if getattr(s, "text", "").strip()]
    if not segs:
        return False, ""

    logprob = sum(float(s.avg_logprob) for s in segs) / len(segs)
    text = " ".join(s.text for s in segs)
    hallucination = bool(_HALLUCINATION.search(text))

    # Very short fragments cannot be judged by text alone: a 0.5 s Chinese
    # slice measured -0.86 while emitting "Woman Jones.", which carries no
    # filler phrase. Brevity is therefore its own (weak) signal, combined with
    # confidence, so such a slice is dropped rather than turned into a caption.
    words = len(text.split())
    short = words <= 3

    if logprob < min_logprob and hallucination:
        return True, f"low confidence ({logprob:.2f}) and a filler phrase"
    if logprob < min_logprob - 0.15:
        return True, f"very low confidence ({logprob:.2f})"
    if short and logprob < min_logprob:
        # A one-to-three-word caption is almost never worth keeping, and if it
        # was guessed from non-English audio it is actively harmful.
        return True, f"short fragment on low confidence ({logprob:.2f})"
    return False, ""

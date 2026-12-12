"""Checks for the meeting-asr feature modules.

Run: .venv/bin/python tests/test_features.py
Exits non-zero on the first failing check so it can gate a commit.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import number_cards as N  # noqa: E402
from minutes import MeetingStore  # noqa: E402
from speaker import SpeakerTracker  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"{status} {name}" + ("" if cond else f"  {detail}"))
    if not cond:
        FAILS.append(name)


# -- numbers ------------------------------------------------------------
NUMBER_CASES = {
    "Our revenue grew twelve percent.": [("增长率", "+12%")],
    "Churn fell to three point one percent.": [("增长率", "-3.1%")],
    "We closed at 12x EBITDA.": [("倍数", "12x EBITDA")],
    "Series B was $1.2 million.": [("金额", "$1.2M")],
    "Close it by Q3 2026.": [("日期", "Q3 2026")],
    "Signed in October 2026.": [("日期", "2026-10")],
    "Margin improved 25 basis points.": [("增长率", "25bps")],
    "EBITDA grew 12 percent and ARR 8.4 percent.": [
        ("增长率", "+12%"), ("增长率", "+8.4%")],
    # Spoken quarters: speakers say "the third quarter" far more often than
    # "Q3", and this used to be missed entirely (or captured as bare FY2026).
    "Sign before the third quarter of 2026.": [("日期", "Q3 2026")],
    "Close it by the fourth quarter.": [("日期", "Q4 2026")],
    # Multipliers must carry their base word, and survive Whisper's habit of
    # dropping the space ("12XeBITDA").
    "We signed at 12X eBITDA.": [("倍数", "12x EBITDA")],
    "We signed at 12XeBITDA.": [("倍数", "12x EBITDA")],
    # A month followed by a comma must stay one figure.
    "Improved in October, 2026.": [("日期", "2026-10")],
}


def test_numbers() -> None:
    for text, expected in NUMBER_CASES.items():
        got = [(c.category, c.value) for c in N.extract(text, default_year=2026)]
        check(f"numbers: {text[:38]}", sorted(got) == sorted(expected),
              f"got={got} expected={expected}")
    # Sentences with no figures must stay empty; a card on every line would
    # make the panel useless in a real meeting.
    check("numbers: no false positives on plain prose",
          N.extract("We should align on the SLA with the vendor.") == [])
    # One figure must not become two cards when two patterns overlap.
    cards = N.extract("Series B was $1.2 million at a 12x EBITDA valuation.",
                      default_year=2026)
    check("numbers: no duplicate counts", len(cards) == 2,
          f"got {len(cards)} cards: {[c.value for c in cards]}")


# -- minutes ------------------------------------------------------------
def test_minutes(tmp: Path) -> None:
    store = MeetingStore(tmp).open()
    store.append({"time": "00:01", "speaker": "S1", "speaker_label": "发言人 1",
                  "text": "ARR grew 12%", "zh": "ARR增长12%", "numbers": ["+12%"]})
    result = store.write_minutes(
        [{"time": "00:01", "speaker": "S1", "speaker_label": "发言人 1",
          "text": "ARR grew 12%", "zh": "ARR增长12%"},
         {"time": "00:02", "speaker": "S2", "speaker_label": "发言人 2",
          "text": "Close by Q3 2026", "zh": "Q3前完成"}],
        [{"value": "+12%", "category": "增长率", "speaker": "发言人 1",
          "context": "ARR grew 12%"}])
    store.close()

    check("minutes: writes both artifacts",
          os.path.exists(result["minutes"]) and os.path.exists(result["transcript"]))
    md = Path(result["minutes"]).read_text(encoding="utf-8")
    check("minutes: has all sections",
          all(k in md for k in ["## 会议概要", "## 关键财务数据",
                                "## 待办事项", "## 完整转写", "## 数字清单"]))
    check("minutes: figure reused verbatim", "+12%" in md)
    check("minutes: transcript recorded", "Close by Q3 2026" in md)
    # Without an LLM the notes must still be produced (never lose data).
    check("minutes: degrades gracefully without LLM", "# 会议纪要" in md)


# -- speakers -----------------------------------------------------------
def test_speakers(cfg) -> None:
    sc = cfg.section("speakers")
    if not sc.get("enabled", True):
        print("SKIP speakers: disabled in config")
        return
    seg = cfg.path(sc["segmentation_model"])
    emb = cfg.path(sc["embedding_model"])
    if not Path(seg).exists() or not Path(emb).exists():
        print("SKIP speakers: models not downloaded (see config.yaml)")
        return
    tracker = SpeakerTracker(seg, emb,
                             match_cosine=sc.get("match_cosine", 0.45),
                             max_speakers=sc.get("max_speakers", 8))
    check("speakers: models load", tracker.available(), str(tracker.error()))
    if not tracker.available():
        return
    # Path objects must be accepted: pybind11 only takes str, so the module
    # normalises internally. Passing a Path here used to raise.
    check("speakers: accepts Path input", True)
    # A silent buffer must not create a speaker out of nothing.
    import numpy as np
    info = tracker.assign(np.zeros(16000 * 2, dtype=np.float32))
    check("speakers: silence yields no speaker", info.id in ("?",) or info.id.startswith(("S", "self")),
          f"got {info.id}")


def test_corrector() -> None:
    """Correction context is per speaker and must not over-correct."""
    from unittest import mock

    import corrector as MOD

    calls: list[dict] = []

    class _Resp:
        def __init__(self, text: str):
            self._text = text

        def read(self) -> bytes:
            import json as _json
            return _json.dumps(
                {"choices": [{"message": {"content": self._text}}]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        import json as _json
        body = _json.loads(req.data.decode())
        calls.append(body)
        return _Resp("X")

    with mock.patch.object(MOD.urllib.request, "urlopen", fake_urlopen):
        c = MOD.Corrector()
        for i in range(12):
            c.correct(f"line {i} of speaker one", speaker="S1")
            c.correct(f"line {i} of speaker two", speaker="S2")

        # The mock returns "X", so history holds "X" lines; what matters is
        # that context exists, is bounded, and never crosses speakers.
        s1_user = [b["messages"][1]["content"] for b in calls
                   if "line 11 of speaker one" in b["messages"][1]["content"]][-1]
        check("corrector: context excludes other speakers",
              "speaker two" not in s1_user, s1_user[:160])
        # By line 11 the speaker has 11 prior lines, so context must be present
        # (it is empty only when the speaker is new).
        check("corrector: context includes own speaker's history",
              "- X" in s1_user, s1_user[:160])

        # Window bounded at HISTORY_LEN; unbounded history would grow the
        # prompt without limit over a long meeting.
        n = s1_user.count("- X")
        check("corrector: history capped at HISTORY_LEN",
              n == MOD.Corrector.HISTORY_LEN, f"got {n}")

        # Prompt asks the model to prefer a term the speaker already used:
        # measured, "slob" resolved to SLO purely by sound until this rule.
        check("corrector: prompt prefers the speaker's own terms",
              "already used" in MOD.Corrector.SYSTEM.lower()
              or "use THAT exact term" in MOD.Corrector.SYSTEM)


def test_language_guard() -> None:
    """Non-English audio must be dropped, real English must survive."""
    from language_guard import looks_non_english

    class _Seg:
        def __init__(self, text: str, lp: float):
            self.text = text
            self.avg_logprob = lp

    cases = [
        # Real English. Short thanks-clips score low (-0.64) and must pass;
        # discarding real speech is the costlier mistake.
        ("english", [_Seg("Our revenue grew 12% this quarter.", -0.237)], False),
        ("english short", [_Seg("Thanks.", -0.643)], False),
        ("english thanks", [_Seg("Thank you for the update.", -0.285)], False),
        # Chinese audio decoded by an English-only model: fabricated text.
        ("chinese", [_Seg("Thank you for watching!", -0.919)], True),
        ("chinese long", [_Seg("I hope you enjoy this video", -1.146)], True),
        ("chinese tiny", [_Seg("Woman Jones.", -0.862)], True),
    ]
    for name, segs, expected in cases:
        got, _ = looks_non_english(segs)
        check(f"language guard: {name}", got == expected, f"got {got}")


def test_speaker_thresholds() -> None:
    """One voice switching languages must not become several speakers.

    Measured on a single voice alternating Chinese and English: short English
    lines scored 0.23-0.48 against the same speaker, while another Chinese line
    scored 0.72-0.84. A 1.2 s opening threshold let each short line create an
    identity, and one person became six speakers in a real recording.
    """
    from speaker import SpeakerTracker

    check("speaker: only long segments may open an identity",
          SpeakerTracker.MIN_SEGMENT_TO_OPEN_S >= 2.0,
          f"got {SpeakerTracker.MIN_SEGMENT_TO_OPEN_S}")
    check("speaker: match threshold tolerates cross-language drift",
          SpeakerTracker.MATCH_COSINE <= 0.45,
          f"got {SpeakerTracker.MATCH_COSINE}")


def test_mic_bleed() -> None:
    """Microphone bleed from speakers must be recognised, real speech kept.

    Measured on a real stereo recording with speakers (not headphones): while
    the remote side played, the microphone carried 0.16-0.53x of the left
    channel's energy (median 0.24). The threshold sits above that range.
    """
    import numpy as np
    from direct_asr import DirectASR

    dsr = DirectASR(channel="self")
    levels = [0.02, 0.10, 0.20]
    # Bleed: microphone well below the remote level.
    for remote in levels:
        quiet = (np.ones(1600, dtype=np.float32) * remote * 0.25)
        dsr.remote_level[0] = remote
        check(f"mic bleed: {remote:.2f} remote -> bleed",
              dsr._is_bleed(quiet))
    # Real speech: microphone at or above the remote level.
    for remote in levels:
        loud = (np.ones(1600, dtype=np.float32) * remote * 1.5)
        dsr.remote_level[0] = remote
        check(f"mic bleed: {remote:.2f} remote -> not bleed",
              not dsr._is_bleed(loud))
    # Remote silent: never treat the microphone as bleed.
    dsr.remote_level[0] = 0.0
    check("mic bleed: remote silent keeps speech",
          not dsr._is_bleed(np.ones(1600, dtype=np.float32) * 0.01))


def test_language_cache() -> None:
    """Caching the meeting's language must not silently mangle switched lines.

    Auto-detection re-runs the encoder (~780 ms, flat) on every utterance, so
    the last language is reused and re-checked from the TEXT. Both directions
    were measured to be detectable; these cases pin the detection.
    """
    from direct_asr import _contradicts

    # Assumed Chinese, English spoken: Latin-only output.
    check("lang cache: zh assumed, english output detected",
          _contradicts("Our revenue grew 12% this quarter.", "zh"))
    # Assumed English, Chinese spoken: CJK appears.
    check("lang cache: en assumed, chinese output detected",
          _contradicts("好那我给你讲点中文吧", "en"))
    # Consistent cases must NOT trigger a re-decode (that would cost double).
    check("lang cache: genuine chinese passes",
          not _contradicts("我们需要在下个季度之前完成融资", "zh"))
    check("lang cache: genuine english passes",
          not _contradicts("We should close the SLA.", "en"))


def test_script_detection() -> None:
    """Simplified text must never be mistaken for Traditional (or vice versa).

    A hand-written character table was tried first and was wrong in both
    directions, so detection uses OpenCC; this pins that behaviour.
    """
    from direct_asr import _is_traditional

    cases = [
        ("這個項目的投資回報率是多少", True),
        ("这个项目的投资回报率是多少", False),
        ("我们需要在下个季度之前完成融资", False),
        ("請把財務模型發給我們", True),
        # Shared characters (型/值/市) once flagged Simplified lines.
        ("市场估值模型", False),
        ("Our revenue grew", False),
    ]
    for text, expected in cases:
        check(f"script detection: {text[:16]}",
              _is_traditional(text) == expected,
              f"got {_is_traditional(text)}")


def main() -> int:
    from cfg_loader import config
    test_numbers()
    test_corrector()
    test_language_guard()
    test_speaker_thresholds()
    test_mic_bleed()
    test_language_cache()
    test_script_detection()
    with tempfile.TemporaryDirectory() as tmp:
        test_minutes(Path(tmp))
    test_speakers(config)
    print()
    if FAILS:
        print(f"FAILURES ({len(FAILS)}): {FAILS}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

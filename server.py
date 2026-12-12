#!/usr/bin/env python3
"""Web UI for the live meeting transcriber.

Browser <-> this server uses one WebSocket. The server owns the pipeline:
  Core Audio Tap -> PCM -> WhisperLiveKit /asr -> keyword explainer -> browser

The session starts by itself: opening the page begins listening, and it keeps
going until the page is closed. There is no fixed recording length.

Why a server instead of doing it in the browser: the audio source is Core Audio
Tap on the machine, not the browser microphone, and the LLM key must not ship
to the client.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn
import websockets

from cfg_loader import config
from corrector import Corrector
from direct_asr import DirectASR
from minutes import MeetingStore
from number_cards import extract as extract_numbers
from speaker import SpeakerInfo, SpeakerTracker
from translator import Translator

ROOT = os.path.dirname(os.path.abspath(__file__))
WLK_URL = str(config.asr["wlk_url"])

app = FastAPI()


@app.get("/api/defaults")
async def defaults():
    """Values the UI display needs, all driven by config.yaml."""
    return {
        "watchlist": config.watchlist,
        "llm_model": config.llm_model,
        "llm_configured": config.llm_configured(),
        "asr_model": config.model_dir.name,
        "vad": bool(config.asr["vad"]),
        "language": str(config.asr.get("language", "en")),
    }


@app.get("/")
async def index() -> HTMLResponse:
    with open(os.path.join(ROOT, "ui", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


def _capture_failure_reason(stderr: str) -> str:
    """Turn tap-capture's stderr into an actionable message for the UI."""
    if "aggregate device creation failed" in stderr:
        return ("无法占用系统音频设备：可能仍有另一个录音进程在运行。"
                "请关闭其它页面/实例后重试。")
    if "Screen & System Audio Recording" in stderr or "tap_create_global failed" in stderr:
        return ("没有「屏幕与系统音频录制」权限。请到 系统设置 → 隐私与安全性 授权本终端后重试。")
    if "not present" in stderr or "API unavailable" in stderr:
        return "当前系统不支持 Core Audio Tap（需要 macOS 14.2+）。"
    return ""


async def _kill_stale_captures() -> None:
    """Terminate any tap-capture processes left over from an earlier session."""
    proc = await asyncio.create_subprocess_exec(
        "pkill", "-f", "tap-capture",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=5)
    await asyncio.sleep(0.3)   # let Core Audio release the aggregate device


def asr_url(watch: list[str]) -> str:
    language = str(config.asr.get("language", "en"))
    url = f"{WLK_URL}?language={language}"
    bias = ", ".join(watch)
    if bias:
        # Watchlist doubles as ASR context bias, so terms are heard correctly.
        url += "&context=" + urllib.parse.quote(bias)
    return url


async def stream_capture_to_asr(socket: WebSocket, watch: list[str],
                            session=None, output_dir: str | None = None) -> None:
    """Capture system audio, transcribe, attribute speakers, stream to browser.

    Pipeline: Core Audio Tap -> PCM -> DirectASR -> SpeakerTracker + number
    cards -> corrector -> translator -> browser. Every finalized line is also
    appended to the on-disk transcript, so "end meeting" has real evidence to
    summarise rather than whatever still happens to be on screen.

    Speaker attribution and number extraction run in the relay consumer, off
    the event loop, so a diarization pass never stalls the caption stream.
    """
    translator = Translator()
    corrector = Corrector()

    spk_cfg = config.section("speakers")
    tracker = None
    if spk_cfg.get("enabled", True):
        tracker = SpeakerTracker(
            str(config.path(str(spk_cfg.get("segmentation_model", "")))),
            str(config.path(str(spk_cfg.get("embedding_model", "")))),
            match_cosine=float(spk_cfg.get("match_cosine", 0.45)),
            max_speakers=int(spk_cfg.get("max_speakers", 8)),
            self_label=str(spk_cfg.get("self_label", "我")),
        )
        if tracker.error():
            await socket.send_text(json.dumps({
                "type": "warning",
                "msg": "说话人区分不可用：" + str(tracker.error())[:160],
            }, ensure_ascii=False))
    numbers_on = bool(config.section("numbers").get("enabled", True))
    meeting_year = int(time.strftime("%Y"))

    # The UI may pass a folder; relative paths resolve against the project.
    requested_root = None
    if output_dir:
        requested_root = Path(output_dir).expanduser()
        if not requested_root.is_absolute():
            requested_root = config.path(str(output_dir))
    store = MeetingStore(requested_root).open()
    records: dict[int, dict] = {}
    all_figures: list[dict] = []
    loop = asyncio.get_running_loop()
    # Share state with /api/end so "结束会议" summarises this session.
    if session is not None:
        session.records = records
        session.figures = all_figures
        session.store = store

    async def send(payload: dict) -> None:
        with contextlib.suppress(Exception):
            await socket.send_text(json.dumps(payload, ensure_ascii=False))

    async def process_line(idx: int, raw_text: str, info,
                           lang: str = "en") -> None:
        """Enrich one caption line: figures, correction, translation, record.

        The transcript record is written from the RAW text before translation,
        so even a crashed meeting keeps a complete log of what was heard.
        `lang` decides whether a translation is needed at all: a Chinese line
        is already Chinese, so translating it would only add latency and could
        paraphrase what the speaker actually said.
        """
        speaker_label = info.label if info else "发言人 ?"
        cards = []
        if numbers_on:
            cards = [c.as_dict() for c in extract_numbers(
                raw_text, line_id=idx, speaker=speaker_label,
                default_year=meeting_year)]
            if cards:
                all_figures.extend(cards)
                # The UI bolds these spans in the caption instead of listing
                # cards in a side panel.
                await send({"type": "numbers", "id": idx,
                            "highlights": _highlight_spans(raw_text, meeting_year)})

        records[idx] = {
            "time": _clock(idx),
            "speaker": info.id if info else "?",
            "speaker_label": speaker_label,
            "lang": lang,
            "text": raw_text,
            "zh": "",
            "numbers": [c["value"] for c in cards],
        }

        try:
            # Scope correction context to THIS speaker: a shared history lets
            # one participant's vocabulary corrupt another's line (measured:
            # "slaw" resolves to SOV vs SLA purely from whose words precede it).
            fixed = await loop.run_in_executor(
                None, corrector.correct, raw_text,
                (info.id if info else None))
            if fixed and fixed != raw_text:
                records[idx]["text"] = fixed
                # Re-extract against the corrected text: the offsets sent with
                # the first "numbers" message point into the RAW text, and the
                # UI replaces that text with this one, so those spans would
                # highlight the wrong characters. Figures that were misheard
                # and repaired are picked up here too.
                if numbers_on:
                    recovered = [c.as_dict() for c in extract_numbers(
                        fixed, line_id=idx, speaker=speaker_label,
                        default_year=meeting_year)]
                    known = {c["value"] for c in cards}
                    for c in recovered:
                        if c["value"] not in known:
                            all_figures.append(c)
                    if recovered and recovered != cards:
                        records[idx]["numbers"] = sorted(
                            {c["value"] for c in recovered})
                await send({"type": "correction", "id": idx, "text": fixed,
                            "highlights": _highlight_spans(fixed, meeting_year)})
            if lang == "zh":
                # Already Chinese: no translation pass. The caption shows the
                # corrected Chinese as-is.
                await send({"type": "native", "id": idx})
            elif not translator.available():
                # Without a key the UI would show "翻译中…" forever.
                await send({"type": "translation_unavailable", "id": idx})
            else:
                out = await loop.run_in_executor(None, translator.translate, fixed)
                if out:
                    records[idx]["zh"] = out
                    await send({"type": "translation", "id": idx, "text": out})
                else:
                    await send({"type": "translation_unavailable", "id": idx})
        except Exception as exc:
            await send({"type": "translation_unavailable", "id": idx,
                        "reason": str(exc)[:120]})
        store.append(records[idx])

    # A leftover recorder holds the Core Audio aggregate device, and a new tap
    # then fails with 'nope' — which the browser would see as a dropped link.
    await _kill_stale_captures()

    capture_args = [str(config.capture_binary), "--stream"]
    if config.capture_mic:
        capture_args.append("--mic")
    tap = await asyncio.create_subprocess_exec(
        *capture_args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await send({"type": "status", "state": "loading",
                "msg": "正在加载识别模型…"})

    # Order matters: capture starts first and its opening audio is buffered,
    # because constructing DirectASR takes ~9 s here. Building the model before
    # recording dropped the first sentence of every meeting (measured).
    buffer: list[bytes] = []
    collecting = True

    mic_on = bool(config.capture_mic)
    # Stereo frames are twice as wide as mono ones.
    read_bytes = 6400 if mic_on else 3200
    # Leftover bytes when a read ends mid-frame.
    split_carry = [b""]

    def split_channels(chunk: bytes) -> tuple[bytes, bytes]:
        """Split interleaved L/R int16 into two mono streams.

        Reads return arbitrary lengths, so a frame may be cut across two
        chunks; the remainder is carried rather than dropped, otherwise every
        boundary would shift the channels by one sample.
        """
        data = split_carry[0] + chunk
        usable = len(data) - (len(data) % 4)
        split_carry[0] = data[usable:]
        data = data[:usable]
        # Even bytes hold L (system audio), odd bytes hold R (microphone).
        import numpy as np
        arr = np.frombuffer(data, dtype=np.int16).reshape(-1, 2)
        return arr[:, 0].tobytes(), arr[:, 1].tobytes()

    async def pump() -> None:
        """Read the recorder, split channels, feed one decoder per channel.

        With --mic the recorder emits interleaved stereo: left = system audio
        (other participants), right = microphone (you). Reading that as mono
        would mix both sides into one stream and make speaker attribution
        meaningless.
        """
        nonlocal collecting
        assert tap.stdout is not None
        try:
            while True:
                chunk = await tap.stdout.read(read_bytes)
                if not chunk:
                    err = b""
                    if tap.stderr is not None:
                        with contextlib.suppress(Exception):
                            err = await asyncio.wait_for(tap.stderr.read(), timeout=2)
                    reason = _capture_failure_reason(err.decode(errors="replace"))
                    if reason and not stop.is_set():
                        await send({"type": "error", "msg": reason})
                    break
                if mic_on:
                    left, right = split_channels(chunk)
                    # Publish the remote channel's current level so the mic
                    # decoder can tell speakers bleed from the user's voice.
                    if asr_self is not None and left:
                        import numpy as np
                        arr = np.frombuffer(left, dtype=np.int16)
                        asr_self.remote_level[0] = float(
                            np.sqrt(np.mean((arr.astype(np.float64) / 32768.0) ** 2)))
                else:
                    left, right = chunk, b""
                if collecting:
                    buffer.append((left, right))
                else:
                    if left:
                        asr.feed(left)
                    if right and asr_self is not None:
                        asr_self.feed(right)
        finally:
            asr.close()
            if asr_self is not None:
                asr_self.close()

    stop = asyncio.Event()

    # Decoders must exist BEFORE the pump starts: pump() calls asr.feed
    # directly, so starting it first raised NameError on the first chunk and
    # capture died silently. Recording is therefore started only after the
    # decoders are constructed; the recorder subprocess is already running and
    # its output queues in the pipe meanwhile.
    asr = await loop.run_in_executor(None, DirectASR, "remote")
    asr_self = None
    if mic_on:
        # Shares the process-wide model, so this is immediate.
        asr_self = await loop.run_in_executor(None, DirectASR, "self")
    asr.start(loop)
    if asr_self is not None:
        asr_self.start(loop)

    pump_task = asyncio.create_task(pump())
    # Give the pump a moment to start draining before replaying the buffer.
    await asyncio.sleep(0.05)
    # Replay everything captured while the model was loading.
    for left, right in buffer:
        if left:
            asr.feed(left)
        if right and asr_self is not None:
            asr_self.feed(right)
    buffer.clear()
    collecting = False

    await send({"type": "status", "state": "listening",
                "msg": "正在聆听会议音频…",
                "speakers": bool(tracker and tracker.available()),
                "meeting_id": store.meeting_id})


    async def attribute(audio):
        """Speaker for one utterance. Runs off the event loop."""
        if tracker is None or not tracker.available() or audio is None:
            return None
        try:
            return await loop.run_in_executor(None, tracker.assign, audio)
        except Exception:
            return None

    skipped_total = [0]

    async def drain_skips() -> None:
        """Tell the UI when audio was dropped for not being English.

        The English-only model fabricates fluent English on Chinese input, so
        those segments are discarded. Staying silent would look like the
        microphone stopped working.
        """
        while True:
            try:
                reason = asr._skips.get_nowait()
            except asyncio.QueueEmpty:
                return
            skipped_total[0] += 1
            await send({"type": "skipped", "reason": reason,
                        "count": skipped_total[0]})

    # Shared caption counter across both channels, so ids stay unique and in
    # arrival order regardless of which decoder produced the line.
    next_index = [0]
    # Recent lines, used to spot microphone bleed from the speakers.
    recent_remote: list[tuple[float, str]] = []
    # Microphone results waiting to see whether a duplicate arrives.
    pending_self: list[tuple[float, str, object, str]] = []
    # How long a microphone line waits for a possible remote duplicate. Covers
    # the measured gap between the two decoders finishing the same sentence.
    ECHO_HOLD_S = 1.6

    async def flush_pending_self(force: bool = False) -> None:
        """Release held microphone lines, dropping duplicates of remote ones.

        Concurrency guard: both relays call this, and Python awaits inside, so
        without the flag two calls could pop the same item.
        """
        if flush_pending_self._busy:
            return
        flush_pending_self._busy = True
        try:
            now = time.time()
            keep: list[tuple[float, str, object, str]] = []
            for ts, text, audio, lang in pending_self:
                if _is_echo_of_remote(text):
                    await send({"type": "echo_dropped"})
                    continue
                if not force and now - ts < ECHO_HOLD_S:
                    keep.append((ts, text, audio, lang))
                    continue
                await publish_line(text, audio, lang, True)
            pending_self[:] = keep
        finally:
            flush_pending_self._busy = False
    flush_pending_self._busy = False

    def _is_echo_of_remote(text: str) -> bool:
        """True when a microphone line duplicates something just said remotely.

        With speakers (not headphones) the microphone picks up the remote
        audio; measured at ~0.25x the left channel's energy, and it produced a
        full duplicate caption. Energy gating alone is unreliable because the
        two devices are not sample-aligned, so the decoded TEXT is compared
        instead - that is what actually matters to the reader.
        """
        now = time.time()
        # Only compare against lines from the last few seconds: the same words
        # said again a minute later are legitimate.
        recent_remote[:] = [(t, s) for t, s in recent_remote if now - t < 8.0]
        key = _normalise_for_echo(text)
        if not key:
            return False
        a = set(key.split())
        if len(a) < 3:
            # Too short to judge safely; a one-word line is genuinely ambiguous
            # and dropping it could hide something the user said.
            return False
        for _, prev in recent_remote:
            other = _normalise_for_echo(prev)
            if not other:
                continue
            if key == other:
                return True
            # Near-duplicates: ASR renders the same audio slightly differently
            # on each channel ("slot" vs "slar"), so require a high token
            # overlap rather than exact equality.
            b = set(other.split())
            if len(b) >= 3 and len(a & b) / max(len(a), len(b)) >= 0.7:
                return True
        return False

    async def publish_line(text: str, audio, lang: str, is_self: bool) -> None:
        """Emit one caption with its speaker, figures and downstream work."""
        idx = next_index[0]
        next_index[0] += 1
        if is_self:
            # Microphone audio is the user by definition: no clustering needed,
            # and the label must never drift to "发言人 N".
            info = SpeakerInfo("self", tracker.self_label if tracker else "我", 1.0)
        else:
            info = await attribute(audio)
        await send({
            "type": "line", "id": idx, "text": text, "lang": lang,
            "speaker": info.id if info else "?",
            "speaker_label": info.label if info else "发言人 ?",
            "speaker_new": bool(info.is_new) if info else False,
        })
        if info and info.is_new:
            await send({"type": "roster", "speakers": tracker.roster()})
        asyncio.create_task(process_line(idx, text, info, lang))
        await drain_skips()

    async def relay_stream(decoder, is_self: bool) -> None:
        """Push one channel's decoded utterances with speaker and figures."""
        async for item in decoder.results():
            if item is None:
                continue
            text, audio, lang, channel = item

            if is_self:
                # Speakers bleed into the microphone, so a microphone line can
                # duplicate what the other person just said. The microphone
                # usually decodes FASTER, so it arrives first with nothing to
                # compare against. Hold it briefly; if the remote line shows up
                # in that window this was bleed and is dropped, otherwise it is
                # the user speaking and gets published.
                pending_self.append((time.time(), text, audio, lang))
                continue
            recent_remote.append((time.time(), text))
            await publish_line(text, audio, lang, False)
            await flush_pending_self()

    async def relay() -> None:
        """Run the remote and microphone relays concurrently.

        Microphone results are attributed to "我" directly. The speaker
        tracker is not asked about them: its voiceprints are trained on what
        the other participants sound like, and a microphone recording has a
        different channel colouring anyway.
        """
        tasks = [asyncio.create_task(relay_stream(asr, False))]
        if asr_self is not None:
            tasks.append(asyncio.create_task(relay_stream(asr_self, True)))
        await asyncio.gather(*tasks)
        # Release anything still held for echo comparison, or the user's last
        # sentence before "end meeting" would never appear.
        await flush_pending_self(force=True)


    try:
        # pump_task was already started above (before the model load) so that
        # opening speech is buffered instead of dropped. Never start a second
        # pump: two readers on one pipe would steal chunks from each other.
        relay_task = asyncio.create_task(relay())
        done, pending = await asyncio.wait(
            {pump_task, relay_task}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            exc = t.exception()
            if exc is not None and not isinstance(exc, (asyncio.CancelledError,
                                                        WebSocketDisconnect)):
                raise exc
    finally:
        stop.set()
        if tap.returncode is None:
            tap.terminate()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(tap.wait(), timeout=3)
        store.close()
        with contextlib.suppress(Exception):
            await send({"type": "done"})


def _clock(index: int) -> str:
    """Wall-clock stamp for a transcript record."""
    return time.strftime("%H:%M:%S")


def _finished_records(records: dict[int, dict]) -> list[dict]:
    """Transcript lines in caption order."""
    return [records[k] for k in sorted(records)]



_ACTIVE: dict[str, "object"] = {}


class _Session:
    """Live state for the one client connected to this server."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.records: dict[int, dict] = {}
        self.figures: list[dict] = []
        self.store = None


_ECHO_STRIP = re.compile(r"[^\w\u4e00-\u9fff]+")


def _normalise_for_echo(text: str) -> str:
    """Lowercase word/CJK-only form used to compare the two channels."""
    return _ECHO_STRIP.sub(" ", (text or "").lower()).strip()


def _highlight_spans(text: str, year: int) -> list[list[int]]:
    """Character spans to bold in a caption, in document order.

    Sent instead of raw cards so the UI bolds exactly what was recognised.
    Overlapping figures are merged into one span so a "$1.2 million" match
    and a "1.2" match never fight over the same characters.
    """
    spans = sorted((c.start, c.end) for c in extract_numbers(text, default_year=year)
                   if c.start >= 0)
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


@app.get("/api/output_dir")
async def output_dir_info() -> dict:
    """Current output folder plus practical hints for the UI."""
    base = str(config.get_setting("output", "dir", "sessions"))
    resolved = config.path(base)
    return {
        "dir": base,
        "resolved": str(resolved),
        "project_root": str(ROOT),
        "home": str(Path.home()),
        "active": (_ACTIVE.get("session").store.dir if _ACTIVE.get("session")
                   and _ACTIVE["session"].store else None),
    }


@app.post("/api/output_dir")
async def set_output_dir(payload: dict) -> dict:
    """Validate a folder, persist it to config.local.yaml, apply it live.

    Persisting to config.local.yaml (gitignored) rather than config.yaml keeps
    a machine-specific path out of version control, the same reason the API
    key lives there.
    """
    raw = str(payload.get("dir") or "").strip()
    if not raw:
        return {"ok": False, "error": "请填写目录"}
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = config.path(raw)
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".meeting-asr-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except Exception as exc:
        return {"ok": False, "error": f"目录不可写：{exc}"}

    try:
        from cfg_loader import write_local_setting
        write_local_setting("output", "dir", raw)
    except Exception as exc:
        return {"ok": False, "error": f"保存配置失败：{exc}"}

    # Apply to the running meeting too, moving what was already written.
    moved = None
    session = _ACTIVE.get("session")
    if session is not None and session.store is not None:
        moved = session.store.relocate(target)

    return {"ok": True, "dir": raw, "resolved": str(target), "moved": moved}


@app.post("/api/end")
async def end_meeting() -> dict:
    """Stop listening and write the transcript plus generated minutes.

    Called by the UI's "结束会议" button, or directly with curl.
    """
    session = _ACTIVE.get("session")
    if session is None:
        return {"ok": False, "error": "没有进行中的会议"}
    # Close the caption socket; its finally block stops capture and the recorder.
    with contextlib.suppress(Exception):
        await session.ws.close()
    await asyncio.sleep(0.2)
    lines = _finished_records(session.records)
    store = session.store
    if store is None:
        return {"ok": False, "error": "会议记录未初始化"}
    result = await asyncio.get_running_loop().run_in_executor(
        None, lambda: store.write_minutes(lines, session.figures))
    _ACTIVE.pop("session", None)
    return {"ok": True, "lines": len(lines),
            "figures": len(session.figures), **result}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    watch = config.watchlist
    session = _Session(ws)

    # Only one meeting can be captured at a time (Core Audio allows a single
    # aggregate device). If another page is already listening, close it first
    # so its transcript is still finished cleanly instead of being silently
    # orphaned and then summarised as empty by "结束会议".
    previous = _ACTIVE.get("session")
    if previous is not None and previous is not session:
        with contextlib.suppress(Exception):
            await previous.ws.close()
        with contextlib.suppress(Exception):
            await asyncio.sleep(0.3)
    _ACTIVE["session"] = session
    try:
        init: dict = {}
        try:
            init = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=2.0))
            if init.get("watch"):
                watch = [t.strip() for t in str(init["watch"]).split(",") if t.strip()]
        except Exception:
            pass  # client may just connect and start listening
        await stream_capture_to_asr(ws, watch, session,
                                    output_dir=init.get("output_dir") or None)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with contextlib.suppress(Exception):
            await ws.send_text(json.dumps({"type": "error", "msg": str(exc)}))
    finally:
        with contextlib.suppress(Exception):
            await ws.close()


if __name__ == "__main__":
    uvicorn.run(app, host=str(config.ui["host"]), port=int(config.ui["port"]),
                log_level="warning")

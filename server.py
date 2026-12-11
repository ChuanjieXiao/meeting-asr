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
import sys
import urllib.parse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn
import websockets

from cfg_loader import config
from corrector import Corrector
from direct_asr import DirectASR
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
        "pkill", "-f", "tap-capture --stream",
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


async def stream_capture_to_asr(socket: WebSocket, watch: list[str]) -> None:
    """Capture system audio, transcribe it directly, and stream bilingual lines.

    We bypass WhisperLiveKit here: its LocalAgreement policy re-decodes an
    overlapping window on every chunk (measured RTF > 1, so captions fall
    further behind the longer the meeting runs), and SimulStreaming was
    unreliable with locally converted models.
    """
    translator = Translator()
    corrector = Corrector()

    async def process_line(idx: int, raw_text: str) -> None:
        """Correct the ASR sentence, then translate the corrected text.

        Sequential on purpose: translating first would put the raw mishear
        ("slaw") into the Chinese, and the correction would never show up there.
        Both steps run off the event loop.
        """
        loop = asyncio.get_running_loop()
        try:
            fixed = await loop.run_in_executor(None, corrector.correct, raw_text)
            if fixed and fixed != raw_text:
                await socket.send_text(json.dumps({
                    "type": "correction", "id": idx, "text": fixed,
                }))
            out = await loop.run_in_executor(None, translator.translate, fixed)
            if out:
                await socket.send_text(json.dumps({
                    "type": "translation", "id": idx, "text": out,
                }))
        except Exception:
            pass

    # A leftover recorder holds the Core Audio aggregate device, and a new tap
    # then fails with 'nope' — which the browser would see as a dropped link.
    await _kill_stale_captures()

    tap = await asyncio.create_subprocess_exec(
        str(config.capture_binary), "--stream",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await socket.send_text(json.dumps({"type": "status", "state": "listening",
                                       "msg": "正在聆听会议音频…"}))

    asr = DirectASR()
    loop = asyncio.get_running_loop()
    asr.start(loop)
    stop = asyncio.Event()

    async def pump() -> None:
        """Forward raw PCM from the recorder into the decoder."""
        assert tap.stdout is not None
        try:
            while not stop.is_set():
                chunk = await tap.stdout.read(3200)   # 100 ms @ 16 kHz mono
                if not chunk:
                    err = b""
                    if tap.stderr is not None:
                        with contextlib.suppress(Exception):
                            err = await asyncio.wait_for(tap.stderr.read(), timeout=2)
                    reason = _capture_failure_reason(err.decode(errors="replace"))
                    if reason and not stop.is_set():
                        await socket.send_text(json.dumps({"type": "error", "msg": reason}))
                    break
                asr.feed(chunk)
        finally:
            asr.close()

    async def relay() -> None:
        """Push each decoded segment (and its translation) to the browser."""
        async for text in asr.results():
            idx = next_index[0]
            next_index[0] += 1
            await socket.send_text(json.dumps({"type": "line", "id": idx, "text": text}))
            asyncio.create_task(process_line(idx, text))

    next_index = [0]
    try:
        pump_task = asyncio.create_task(pump())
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
        with contextlib.suppress(Exception):
            await socket.send_text(json.dumps({"type": "done"}))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    watch = config.watchlist
    try:
        try:
            init = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=2.0))
            if init.get("watch"):
                watch = [t.strip() for t in str(init["watch"]).split(",") if t.strip()]
        except Exception:
            pass  # client may just connect and start listening
        await stream_capture_to_asr(ws, watch)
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

"""Single source of truth for runtime configuration.

Everything comes from config.yaml next to this file. Environment variables are
still honoured as an *override* so CI and one-off runs do not need to edit the
file, but the file is the primary, documented surface.

Path handling: every relative path in the config is resolved against the
directory holding config.yaml, so the tool works no matter what the current
working directory is when it is launched.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("MEETING_ASR_CONFIG", ROOT / "config.yaml"))

_DEFAULTS: dict[str, Any] = {
    "llm": {
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key": "",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "timeout": 30,
        "temperature": 0.2,
        "max_tokens": 160,
    },
    "asr": {
        "wlk_url": "ws://127.0.0.1:8000/asr",
        "backend": "faster-whisper",
        "backend_policy": "simulstreaming",
        "model_dir": "models/whisper-small.en-ct2",
        # Hotwords disabled: they caused hallucinations. Domain terms are now
        # repaired after recognition by corrector.py instead.
        "hotwords": "",
        # SimulStreaming needs the model in two formats.
        "simulstreaming_encoder_dir": "models/whisper-base.en-ct2",
        "simulstreaming_decoder_dir": "models/whisper-base.en",
        "language": "en",
        "host": "127.0.0.1",
        "port": 8000,
        "vad": True,
        "vac_chunk_size": 0.04,
        # Upstream defaults to DEBUG, which piles up tens of MB of debug output
        # over a long meeting; INFO keeps startup noise to ~1.5 KB.
        "log_level": "INFO",
        # Phrase list that primes the decoder with domain vocabulary.
        "hotwords": "Kubernetes, EBITDA, SLA, ARR, OKR, Q3, p99",
    },
    "capture": {
        "default_seconds": 20,
        "binary": "tap-capture/tap-capture",
    },
    "keywords": {
        "watchlist": [],
        "auto_detect": True,
        "min_length": 3,
    },
    "ui": {"host": "127.0.0.1", "port": 8765},
}

# env var -> (section, key, caster)
_ENV_OVERRIDES = {
    "LLM_BASE_URL": ("llm", "base_url", str),
    "LLM_API_KEY": ("llm", "api_key", str),
    "LLM_MODEL": ("llm", "model", str),
    "WLK_URL": ("asr", "wlk_url", str),
    "UI_PORT": ("ui", "port", int),
}


@dataclass
class Config:
    llm: dict[str, Any] = field(default_factory=dict)
    asr: dict[str, Any] = field(default_factory=dict)
    capture: dict[str, Any] = field(default_factory=dict)
    keywords: dict[str, Any] = field(default_factory=dict)
    ui: dict[str, Any] = field(default_factory=dict)
    source: Path = CONFIG_PATH

    # -- convenient typed accessors -------------------------------------
    @property
    def api_key(self) -> str:
        return str(self.llm.get("api_key") or "").strip()

    @property
    def llm_model(self) -> str:
        return str(self.llm.get("model") or "").strip()

    @property
    def watchlist(self) -> list[str]:
        raw = self.keywords.get("watchlist") or []
        return [str(t).strip() for t in raw if str(t).strip()]

    def path(self, relative: str) -> Path:
        """Resolve a config-relative path to an absolute one."""
        p = Path(relative).expanduser()
        return p if p.is_absolute() else (ROOT / p)

    @property
    def capture_binary(self) -> Path:
        return self.path(str(self.capture.get("binary") or "tap-capture/tap-capture"))

    @property
    def model_dir(self) -> Path:
        return self.path(str(self.asr.get("model_dir") or ""))

    def llm_configured(self) -> bool:
        if not self.llm_model:
            return False
        base = str(self.llm.get("base_url") or "")
        if base.startswith(("http://localhost", "http://127.0.0.1")):
            return True  # local Ollama needs no key
        return bool(self.api_key)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None = None) -> Config:
    p = Path(path or CONFIG_PATH)
    data: dict[str, Any] = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    merged = _deep_merge(_DEFAULTS, data)

    for env_name, (section, key, cast) in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_name)
        if raw:
            try:
                merged[section][key] = cast(raw)
            except (TypeError, ValueError):
                pass

    return Config(
        llm=merged["llm"],
        asr=merged["asr"],
        capture=merged["capture"],
        keywords=merged["keywords"],
        ui=merged["ui"],
        source=p,
    )


# Module-level singleton so every entry point shares one parsed config.
config = load_config()

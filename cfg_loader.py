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
        # "auto" lets a multilingual model detect per segment; an .en model
        # requires "en" (it cannot emit other scripts at all).
        "language": "auto",
        "chinese_prompt": "以下是普通话的简体中文会议转录。",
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
        # Capture the microphone alongside system audio (stereo: L=others,
        # R=self). Off by default so an un-granted permission cannot break
        # capture for someone who only wants to hear the other side.
        "mic": False,
    },
    "keywords": {
        "watchlist": [],
        "auto_detect": True,
        "min_length": 3,
    },
    "ui": {"host": "127.0.0.1", "port": 8765},
    "speakers": {
        "enabled": True,
        # pyannote segmentation + 3D-Speaker CAM++ voiceprint, ONNX only.
        "segmentation_model": "models/diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        "embedding_model": "models/diarization/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        # Measured: same speaker 0.62-0.78, different 0.19-0.21.
        "match_cosine": 0.45,
        "max_speakers": 8,
        "self_label": "我",
    },
    "numbers": {"enabled": True},
    "output": {"dir": "sessions"},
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
    # Sections added after the first release (speakers, numbers, output) live
    # here, so an older config.yaml without them still loads.
    extra: dict[str, Any] = field(default_factory=dict)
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

    def get_setting(self, section: str, key: str, default=None):
        """Lookup for sections added later (speakers/numbers/output).

        A missing section in an older config.yaml degrades to the default
        instead of raising, so upgrading never breaks an existing install.
        """
        data = self.extra.get(section)
        if isinstance(data, dict) and key in data:
            return data[key]
        return default

    def section(self, name: str) -> dict[str, Any]:
        data = self.extra.get(name)
        return data if isinstance(data, dict) else {}

    @property
    def capture_mic(self) -> bool:
        return bool(self.capture.get("mic", False))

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

    # config.local.yaml overlays config.yaml and is gitignored, so secrets
    # (the LLM key) live there instead of in the tracked file. Only used when
    # loading the default config: an explicitly passed path is exact.
    if path is None:
        local = p.with_name("config.local.yaml")
        if local.exists():
            with open(local, encoding="utf-8") as f:
                overlay = yaml.safe_load(f) or {}
            if isinstance(overlay, dict):
                merged = _deep_merge(merged, overlay)

    for env_name, (section, key, cast) in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_name)
        if raw:
            try:
                merged[section][key] = cast(raw)
            except (TypeError, ValueError):
                pass

    known = {"llm", "asr", "capture", "keywords", "ui"}
    return Config(
        llm=merged["llm"],
        asr=merged["asr"],
        capture=merged["capture"],
        keywords=merged["keywords"],
        ui=merged["ui"],
        extra={k: v for k, v in merged.items() if k not in known},
        source=p,
    )


# Module-level singleton so every entry point shares one parsed config.
config = load_config()


def write_local_setting(section: str, key: str, value, *, root: Path | None = None) -> Path:
    """Set one key in config.local.yaml, preserving everything else there.

    config.local.yaml is gitignored on purpose: it holds machine-specific paths
    and the API key. Rewriting the whole file would be simpler but would drop
    unrelated settings a user had put there, so the existing YAML is loaded,
    the single key updated, and the file written back.
    """
    import yaml as _yaml

    path = Path(root) if root else (Path(__file__).resolve().parent / "config.local.yaml")
    data: dict = {}
    if path.exists():
        try:
            loaded = _yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    sect = data.get(section)
    if not isinstance(sect, dict):
        sect = {}
        data[section] = sect
    sect[key] = value

    header = (
        "# 本地私有配置：已被 .gitignore 忽略，不会进入版本库。\n"
        "# 用来放密钥和本机路径，避免写进被 git 跟踪的 config.yaml。\n"
        "# 此文件由程序维护（界面保存目录时会写入），手工编辑也有效。\n\n"
    )
    body = _yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")
    return path

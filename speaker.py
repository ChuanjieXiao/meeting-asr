"""Stable speaker identities for multi-party meetings, via sherpa-onnx.

Why sherpa-onnx instead of hand-rolled clustering: an MFCC-clustering
prototype scored 5-8 of 8 utterances even on clean synthetic voices.
sherpa-onnx ships the production pipeline (pyannote segmentation + 3D-Speaker
CAM++ embeddings) as ONNX, CPU-only, ~35 MB of models.

Why not just call OfflineSpeakerDiarization on everything:
- Diarizing each utterance alone renumbers speakers every call, so every
  label collapses to one voice (measured: a 4-speaker clip reported 1).
- Re-diarizing all audio so far costs O(meeting): 240 s took 14 s (RTF 0.06
  and rising), which would stall a long call; identities also churned.
- A sliding window alone drifted between 2 and 5 speakers per window, because
  each call re-clusters independently.

Architecture: split "who is speaking" into two parts.
  1. OfflineSpeakerDiarization.process() finds speech segments and speaker
     changes inside one utterance. Cheap, because utterances are short.
  2. The longest segment becomes a 512-d CAM++ voiceprint; SpeakerEmbedding
     Manager assigns it to a meeting-wide identity by cosine match/insert, so
     identities survive the whole meeting instead of restarting per call.

Short segments are the failure mode, measured directly: a 0.54 s segment of a
speaker whose clean voiceprints score 0.78 gave only 0.34-0.36 against the same
person. Short clips therefore never OPEN a new identity; they may only match
an existing one. That converts the failure from "a spurious new speaker" to
"attributed to the current speaker", which is recoverable and matches what a
listener would expect.

Measured same-speaker cosine 0.62-0.78, different speakers 0.19-0.21, so
MATCH_COSINE sits at 0.45 inside that gap.

Channel separation: when the recorder emits a separate microphone channel,
that channel is labelled "我" and never diarized. Off unless capture.mic.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class SpeakerInfo:
    """Who said one decoded line."""

    id: str                 # "self", "S1"/"S2"..., or "?"
    label: str              # display name, e.g. "发言人 1"
    confidence: float       # cosine similarity to the matched identity
    is_new: bool = False

    def as_dict(self) -> dict:
        return {"id": self.id, "label": self.label,
                "confidence": round(self.confidence, 3), "is_new": self.is_new}


class SpeakerTracker:
    """Meeting-wide speaker identity assignment from utterance audio."""

    MATCH_COSINE = 0.45
    # A segment must be at least this long before it may create an identity.
    # A segment must be at least this long before it may create an identity.
    # Raised from 1.2 s: across languages a single voice loses most of its
    # separability under two seconds (measured 0.23-0.48 vs the same speaker),
    # and a wrong extra speaker is more visible than a slightly late one.
    MIN_SEGMENT_TO_OPEN_S = 2.0
    # Segments below this are too short to fingerprint at all.
    MIN_SEGMENT_S = 0.4
    MAX_SPEAKERS = 8
    MIN_UTTERANCE_S = 0.4

    def __init__(self, seg_model: str, emb_model: str,
                 match_cosine: float | None = None,
                 max_speakers: int | None = None,
                 self_label: str = "我"):
        if match_cosine is not None:
            self.MATCH_COSINE = float(match_cosine)
        if max_speakers is not None:
            self.MAX_SPEAKERS = max(1, int(max_speakers))
        self.self_label = self_label
        self._lock = threading.Lock()
        self._last: SpeakerInfo | None = None
        self._names: list[str] = []
        self._counts: list[int] = []
        # pybind11 only accepts str paths; config.path() hands back Path objects,
        # so normalise here rather than making every caller remember to wrap.
        self._seg_model = str(seg_model)
        self._emb_model = str(emb_model)
        self._error: str | None = None
        self._diarizer = self._extractor = self._manager = None
        self._build()

    def _build(self) -> None:
        try:
            import sherpa_onnx
            cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=self._seg_model)),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=self._emb_model),
                # Loose clustering: the real decision is the cosine match in
                # SpeakerEmbeddingManager. num_clusters=-1 avoids forcing a
                # speaker count onto a single short utterance.
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=-1, threshold=0.8),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(cfg)
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=self._emb_model))
            self._manager = sherpa_onnx.SpeakerEmbeddingManager(self._extractor.dim)
            self._error = None
        except Exception as exc:
            self._error = str(exc)
            self._diarizer = self._extractor = self._manager = None

    def available(self) -> bool:
        return self._manager is not None

    def error(self) -> str | None:
        return self._error

    # -- public API ----------------------------------------------------
    def assign(self, audio: np.ndarray, is_self_channel: bool = False) -> SpeakerInfo:
        """Label one utterance of float32 mono audio at 16 kHz."""
        if is_self_channel:
            info = SpeakerInfo("self", self.self_label, 1.0)
            with self._lock:
                self._last = info
            return info

        audio = np.asarray(audio, dtype=np.float32).ravel()
        if audio.size / SAMPLE_RATE < self.MIN_UTTERANCE_S or not self.available():
            return self._carry()

        try:
            found = self._longest_segment(audio)
        except Exception as exc:
            self._error = str(exc)
            return self._carry()
        if found is None:
            return self._carry()
        (lo, hi), span = found

        try:
            stream = self._extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio[lo:hi])
            stream.input_finished()
            vec = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        except Exception as exc:
            self._error = str(exc)
            return self._carry()

        with self._lock:
            name = self._manager.search(vec, threshold=self.MATCH_COSINE)
            is_new = False
            if not name:
                if span >= self.MIN_SEGMENT_TO_OPEN_S and len(self._names) < self.MAX_SPEAKERS:
                    name = f"S{len(self._names) + 1}"
                    self._manager.add(name, vec)
                    self._names.append(name)
                    self._counts.append(0)
                    is_new = True
                elif self._names:
                    # Too short or too dissimilar to open a NEW identity.
                    # Measured on one voice alternating languages: short
                    # English lines score 0.23-0.48 against the same speaker,
                    # lower than another Chinese line scores (0.72-0.84). With
                    # a 1.2 s opening threshold those short lines each created a
                    # speaker - one person became six in a real recording.
                    # Reusing the closest identity keeps the cast honest.
                    name = self._closest_name(vec)
            if name:
                idx = self._names.index(name)
                self._counts[idx] += 1
                info = SpeakerInfo(name, self._display(idx + 1),
                                   self._score(idx, vec), is_new)
            else:
                info = self._carry()
            self._last = info
            return info

    def roster(self) -> list[dict]:
        with self._lock:
            return [{"id": name, "label": self._display(i + 1),
                     "utterances": self._counts[i]}
                    for i, name in enumerate(self._names)]

    def reset(self) -> None:
        with self._lock:
            self._names.clear()
            self._counts.clear()
            self._last = None
            self._build()

    def _carry(self) -> SpeakerInfo:
        last = self._last
        if last is not None:
            return SpeakerInfo(last.id, last.label, last.confidence)
        return SpeakerInfo("?", "发言人 ?", 0.0)

    # -- internals -----------------------------------------------------
    def _longest_segment(self, audio: np.ndarray):
        """(sample range, duration) of the longest speech segment."""
        result = self._diarizer.process(audio)
        best = None
        best_len = 0.0
        for seg in result.sort_by_start_time():
            span = float(seg.end - seg.start)
            if span <= best_len:
                continue
            lo = max(0, int(seg.start * SAMPLE_RATE))
            hi = min(len(audio), int(seg.end * SAMPLE_RATE))
            if hi <= lo:
                continue
            best, best_len = (lo, hi), span
        if best is None or best_len < self.MIN_SEGMENT_S:
            return None
        return best, best_len

    def _score(self, idx: int, vec: np.ndarray) -> float:
        try:
            return float(self._manager.score(self._names[idx], vec))
        except Exception:
            return 0.0

    def _closest_name(self, vec: np.ndarray) -> "str | None":
        best, best_sim = None, -1.0
        for name in self._names:
            try:
                sim = float(self._manager.score(name, vec))
            except Exception:
                continue
            if sim > best_sim:
                best, best_sim = name, sim
        return best

    def _display(self, num: int) -> str:
        return f"发言人 {num}"

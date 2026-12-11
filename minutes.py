"""Meeting persistence and minutes generation.

On "end meeting" the caller hands over the final transcript; this module writes
two artifacts into sessions/<meeting-id>/:

  transcript.jsonl   one JSON object per caption line: time, speaker, English,
                     Chinese, the numbers attached to it. Plain text, greppable,
                     and the source of truth if the summary ever looks wrong.
  minutes.md         human-facing notes, produced by the LLM.

Why keep both: the summary is a lossy convenience, the transcript is evidence.
An FA often needs to quote exactly what a founder said about a valuation
multiple months later, and that must not depend on a model's paraphrase.

Grounding rules for the summary prompt:
- Numbers must come from the extracted cards, never be re-derived or invented.
  The prompt receives the cards verbatim and is told to reuse those strings.
- Speakers are labelled by their diarized identity; the prompt must not merge
  or invent people.
- If the LLM is unavailable the Markdown is still written, built from the
  transcript alone, so ending a meeting never loses data.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from cfg_loader import config


SYSTEM = """You are a meeting-minutes writer for a financial advisor (FA).
You write in Chinese, in a concise, professional tone suitable for an internal
memo or a client-facing note.

Rules:
- Use ONLY facts present in the transcript. Never invent numbers, names,
  commitments or opinions.
- For every amount, multiple, growth rate and date, reuse the exact normalised
  value from the FINANCIAL FIGURES list (e.g. "$1.2M", "12x EBITDA", "+12%").
  Do not recompute or reformat them.
- Attribute statements to the speaker label shown in the transcript.
- Separate confirmed facts from open questions.

Output EXACTLY this Markdown structure and nothing else:

## 会议概要
Three to five sentences on what this meeting was about and its outcome.

## 关键财务数据
A bullet list of the figures that matter, each with who said it.

## 讨论要点
A bullet list, grouped by topic.

## 待办事项
A checkbox list. Each item is an action, who owns it if stated, and any due
date. If no owner or date was stated, say so rather than guessing.
- [ ] 

## 风险与待确认
Bullet list of open questions and risks.
"""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _safe_id(stamp: str) -> str:
    return stamp.replace(":", "").replace("-", "").replace("T", "-")


class MeetingStore:
    """Writes the transcript incrementally, then the minutes at the end."""

    def __init__(self, root: Path | None = None):
        base = config.get_setting("output", "dir", "sessions")
        # root may be absolute (typed in the UI) or relative to the project.
        self.root = Path(root).expanduser() if root else config.path(str(base))
        self.meeting_id = _safe_id(_now_iso())
        self.dir = self.root / self.meeting_id
        self.lines_path = self.dir / "transcript.jsonl"
        self.minutes_path = self.dir / "minutes.md"
        self.started = _now_iso()
        self._fh = None
        self._lock = __import__("threading").Lock()

    # -- lifecycle -----------------------------------------------------
    def open(self) -> "MeetingStore":
        self.dir.mkdir(parents=True, exist_ok=True)
        self._fh = self.lines_path.open("a", encoding="utf-8")
        return self

    def relocate(self, root: Path) -> dict:
        """Move this meeting to a new root, carrying the transcript along.

        The UI lets the folder change mid-meeting. Writing the rest to a new
        place while the earlier lines sit in the old one would split a single
        meeting across two folders, so the written transcript is moved too.
        """
        new_root = Path(root).expanduser()
        if new_root == self.root:
            return {"moved": False, "dir": str(self.dir)}
        new_dir = new_root / self.meeting_id
        with self._lock:
            had_transcript = self.lines_path.exists()
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            new_dir.mkdir(parents=True, exist_ok=True)
            if had_transcript:
                try:
                    import shutil
                    shutil.move(str(self.lines_path), str(new_dir / "transcript.jsonl"))
                except Exception:
                    # Copy if a move is impossible (e.g. different volumes).
                    import shutil
                    shutil.copy2(str(self.lines_path),
                                 str(new_dir / "transcript.jsonl"))
                    self.lines_path.unlink(missing_ok=True)
            old_dir = self.dir
            self.root = new_root
            self.dir = new_dir
            self.lines_path = new_dir / "transcript.jsonl"
            self.minutes_path = new_dir / "minutes.md"
            self._fh = self.lines_path.open("a", encoding="utf-8")
        # Remove the old folder only if it is now empty: leaving an empty
        # folder behind suggests the files are still there.
        if old_dir != new_dir:
            with self._lock:
                try:
                    if old_dir.is_dir() and not any(old_dir.iterdir()):
                        old_dir.rmdir()
                except OSError:
                    pass
        return {"moved": had_transcript, "dir": str(self.dir), "old_dir": str(old_dir)}

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                finally:
                    self._fh = None

    # -- transcript ----------------------------------------------------
    def append(self, record: dict) -> None:
        """Append one caption line. Flushed immediately so a crash loses little."""
        with self._lock:
            if self._fh is None:
                return
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._fh.flush()

    # -- minutes -------------------------------------------------------
    def write_minutes(self, lines: list[dict], figures: list[dict],
                      ended_at: str | None = None) -> dict:
        """Render Markdown minutes, using the LLM when available."""
        ended = ended_at or _now_iso()
        summary = self._summarise(lines, figures)
        md = self._render(lines, figures, summary, ended)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.minutes_path.write_text(md, encoding="utf-8")
        return {
            "meeting_id": self.meeting_id,
            "dir": str(self.dir),
            "minutes": str(self.minutes_path),
            "transcript": str(self.lines_path),
            "llm_summary": summary is not None,
        }

    def _llm_available(self) -> bool:
        return config.llm_configured()

    def _summarise(self, lines: list[dict], figures: list[dict]) -> "str | None":
        """Call the LLM; return None when unavailable or on error."""
        if not lines or not self._llm_available():
            return None
        transcript = []
        for ln in lines:
            spk = ln.get("speaker_label") or "未知"
            transcript.append(f"[{spk}] {ln.get('text', '')}")
        figure_lines = []
        for f in figures:
            ctx = f.get("context", "")
            figure_lines.append(
                f"- {f.get('value')}  (类别: {f.get('category')}, "
                f"说话人: {f.get('speaker') or '未知'}, 原句: {ctx})")
        user = (("TRANSCRIPT:\n" + "\n".join(transcript))
                + "\n\nFINANCIAL FIGURES (reuse these values verbatim):\n"
                + ("\n".join(figure_lines) if figure_lines else "(none)"))

        llm = config.llm
        body = {
            "model": str(llm.get("model") or ""),
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        if llm.get("disable_thinking", True):
            body["enable_thinking"] = False
            body["thinking"] = {"type": "disabled"}
        req = urllib.request.Request(
            str(llm.get("base_url")).rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {llm.get('api_key')}"}
                   if llm.get("api_key") else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=float(llm.get("timeout", 30))) as resp:
                payload = json.loads(resp.read())
            out = (payload["choices"][0]["message"].get("content") or "").strip()
            return out or None
        except Exception:
            return None

    def _render(self, lines: list[dict], figures: list[dict],
                summary: "str | None", ended: str) -> str:
        """Full Markdown document; falls back to a transcript-derived body."""
        head = [
            f"# 会议纪要 {self.meeting_id}",
            "",
            f"- 开始: {self.started}",
            f"- 结束: {ended}",
            f"- 发言条数: {len(lines)}",
            f"- 发言人: {len({ln.get('speaker') for ln in lines if ln.get('speaker')})}",
            "",
        ]
        if summary:
            body = summary
        else:
            body = self._fallback_body(lines, figures)
        tail = ["", "---", "", "## 数字清单", ""]
        if figures:
            tail.append("| 数值 | 类别 | 说话人 | 原句 |")
            tail.append("|---|---|---|---|")
            for f in figures:
                ctx = str(f.get("context", "")).replace("|", "／")
                tail.append(f"| {f.get('value')} | {f.get('category')} | "
                            f"{f.get('speaker') or '未知'} | {ctx} |")
        else:
            tail.append("_本次会议未识别到结构化数字。_")
        tail += ["", "## 完整转写", ""]
        for ln in lines:
            spk = ln.get("speaker_label") or "未知"
            tail.append(f"- **[{ln.get('time', '')}] {spk}** {ln.get('text', '')}")
            zh = ln.get("zh") or ""
            if zh:
                tail.append(f"  - {zh}")
        return "\n".join(head + [body] + tail) + "\n"

    def _fallback_body(self, lines: list[dict], figures: list[dict]) -> str:
        """Deterministic notes when no LLM is configured."""
        speakers = {}
        for ln in lines:
            spk = ln.get("speaker_label") or "未知"
            speakers[spk] = speakers.get(spk, 0) + 1
        by_line = [f"- {spk}: {n} 条" for spk, n in sorted(speakers.items())]
        return "\n".join([
            "## 会议概要",
            "_未配置 LLM，以下为基于转写的机械统计，未做语义提炼。_",
            "",
            f"共记录 {len(lines)} 条发言，识别到 {len(speakers)} 位发言人。",
            "",
            "## 发言人分布",
            *by_line,
            "",
            "## 关键财务数据",
            *([f"- {f.get('value')} ({f.get('category')}, {f.get('speaker') or '未知'})"
               for f in figures] or ["_无_"]),
            "",
            "## 待办事项",
            "- [ ] （需要 LLM 生成，或人工整理）",
        ])

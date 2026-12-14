"""Subtitle boundary check: shared endpoints double-draw one frame.

ffmpeg ``drawtext between(t,a,b)`` is inclusive at BOTH ends. If one
cue ends at X and the next starts at X, the frame right after X draws
both sentences garbled on top of each other. We shipped that bug once
and only caught it checking boundary frames by number.

This module parses an SRT file, flags shared endpoints / overlaps /
non-positive durations, and can write a fixed copy where every cue that
touches the next one ends ``guard`` seconds earlier (default 0.02 s,
about half a frame at 24 fps).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TIME = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
)

DEFAULT_GUARD_S = 0.02


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"index": self.index, "start": round(self.start, 3),
                "end": round(self.end, 3), "text": self.text}


def _to_seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _format(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def parse_srt(content: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", content.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        match = None
        text_lines = []
        for ln in lines:
            m = _TIME.search(ln)
            if m and match is None:
                match = m
            elif match is not None:
                text_lines.append(ln)
        if match is None:
            continue
        g = match.groups()
        cues.append(Cue(
            index=len(cues) + 1,
            start=_to_seconds(*g[:4]),
            end=_to_seconds(*g[4:]),
            text="\n".join(text_lines),
        ))
    return cues


def check_cues(cues: list[Cue]) -> list[dict]:
    """Return boundary problems: shared endpoints, overlaps, bad durations."""
    problems: list[dict] = []
    for cue in cues:
        if cue.end <= cue.start:
            problems.append({
                "type": "non_positive_duration",
                "cue": cue.index,
                "at": round(cue.start, 3),
                "detail": f"cue {cue.index} ends at or before it starts",
            })
    ordered = sorted(cues, key=lambda c: c.start)
    for prev, nxt in zip(ordered, ordered[1:]):
        if nxt.start < prev.end - 1e-9:
            problems.append({
                "type": "overlap",
                "cue": prev.index,
                "next_cue": nxt.index,
                "at": round(nxt.start, 3),
                "detail": f"cue {nxt.index} starts {prev.end - nxt.start:.3f}s "
                          f"before cue {prev.index} ends",
            })
        elif abs(nxt.start - prev.end) <= 1e-9:
            problems.append({
                "type": "shared_endpoint",
                "cue": prev.index,
                "next_cue": nxt.index,
                "at": round(prev.end, 3),
                "detail": f"cue {prev.index} ends exactly when cue {nxt.index} "
                          f"starts ({prev.end:.3f}s): drawtext between() will "
                          f"double-draw the boundary frame",
            })
    return problems


def fix_cues(cues: list[Cue], guard: float = DEFAULT_GUARD_S) -> list[Cue]:
    """Pull back the end of any cue that touches/overlaps the next one."""
    ordered = sorted(cues, key=lambda c: c.start)
    fixed: list[Cue] = []
    for i, cue in enumerate(ordered):
        end = cue.end
        if i + 1 < len(ordered) and ordered[i + 1].start <= end + 1e-9:
            end = min(end, ordered[i + 1].start - guard)
            end = max(end, cue.start + 0.001)
        fixed.append(Cue(cue.index, cue.start, round(end, 3), cue.text))
    return fixed


def render_srt(cues: list[Cue]) -> str:
    parts = []
    for i, cue in enumerate(cues, 1):
        parts.append(f"{i}\n{_format(cue.start)} --> {_format(cue.end)}\n{cue.text}")
    return "\n\n".join(parts) + "\n"


def check_file(path: str | Path) -> dict:
    cues = parse_srt(Path(path).read_text(encoding="utf-8-sig"))
    problems = check_cues(cues)
    return {"file": str(path), "cues": len(cues), "problems": problems,
            "ok": not problems}

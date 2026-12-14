"""Narration word check via faster-whisper (CPU, int8).

Transcribe the generated/TTS audio and diff it against the script before
publishing. Use the ``base`` model or larger when numbers matter: in our
testing ``tiny`` misheard "8000" as "8.5" and "32" as "3.2", which would
have shipped wrong product specs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


@dataclass
class Transcript:
    text: str
    language: str
    segments: list[dict]

    def to_dict(self) -> dict:
        return {"text": self.text, "language": self.language, "segments": self.segments}


def transcribe(
    clip: str | Path,
    language: str | None = None,
    model_size: str = "base",
) -> Transcript:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(clip), language=language)
    rows = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
    ]
    return Transcript(
        text=" ".join(r["text"] for r in rows).strip(),
        language=info.language,
        segments=rows,
    )


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def similarity(expected: str, heard: str) -> float:
    """0..1 text similarity between script and transcript (normalised)."""
    a, b = _normalise(expected), _normalise(heard)
    if not a or not b:
        return 0.0
    return round(SequenceMatcher(None, a, b).ratio(), 3)


def missing_numbers(expected: str, heard: str) -> list[str]:
    """Numbers present in the script but not heard -- the costly mistakes."""
    want = re.findall(r"\d+(?:[.,]\d+)?", expected)
    got = set(re.findall(r"\d+(?:[.,]\d+)?", heard))
    return [n for n in want if n not in got]

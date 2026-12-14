"""Unit tests for the pure-logic parts (no model downloads needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_video_qc.face import cosine, verdict
from ai_video_qc.mouth import classify, openness_from_points, summarise, MouthSample
from ai_video_qc.transcribe import missing_numbers, similarity


def test_openness_geometry():
    # mouth width 100, lip gap 30 -> 0.30 (clearly open)
    assert openness_from_points((50, 35), (50, 65), (0, 50), (100, 50)) == 0.3
    # lips together -> 0
    assert openness_from_points((50, 50), (50, 50), (0, 50), (100, 50)) == 0.0


def test_classify_thresholds():
    assert classify(0.30) == "open"
    assert classify(0.007) == "closed"
    assert classify(0.10) == "ambiguous"
    assert classify(None) == "noface"


def test_summarise_flags_closed_windows():
    samples = [
        MouthSample(0.0, 0.30, "open"),
        MouthSample(0.2, 0.01, "closed"),
        MouthSample(0.4, None, "noface"),
    ]
    summary = summarise(samples)
    assert summary["counts"] == {"open": 1, "closed": 1, "noface": 1}
    assert summary["closed_windows"] == [0.2, 0.4]


def test_face_verdicts():
    assert verdict(0.82) == "same"
    assert verdict(0.59) == "different"
    assert verdict(0.65) == "uncertain"
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_transcript_checks():
    script = "Battery 8000 mAh, only 32 grams"
    heard_ok = "battery 8000 mah only 32 grams"
    heard_bad = "battery 8.5 mah only 3.2 grams"
    assert similarity(script, heard_ok) > 0.9
    assert missing_numbers(script, heard_ok) == []
    assert missing_numbers(script, heard_bad) == ["8000", "32"]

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


from ai_video_qc.chroma import alpha_stats, verdict as chroma_verdict
from ai_video_qc.subtitles import check_cues, fix_cues, parse_srt, render_srt

SRT_SHARED = """1
00:00:00,000 --> 00:00:02,500
First line

2
00:00:02,500 --> 00:00:05,000
Second line

3
00:00:05,500 --> 00:00:07,000
Third line
"""


def test_subtitle_shared_endpoint_detected_and_fixed():
    cues = parse_srt(SRT_SHARED)
    assert len(cues) == 3
    problems = check_cues(cues)
    assert [p["type"] for p in problems] == ["shared_endpoint"]
    assert problems[0]["at"] == 2.5
    fixed = fix_cues(cues)
    assert fixed[0].end == 2.48
    assert check_cues(fixed) == []
    # round-trips through render/parse
    assert check_cues(parse_srt(render_srt(fixed))) == []


def test_subtitle_overlap_and_bad_duration():
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:03,000\nA\n\n"
        "2\n00:00:02,000 --> 00:00:02,000\nB\n"
    )
    types = {p["type"] for p in check_cues(cues)}
    assert types == {"overlap", "non_positive_duration"}


def test_chroma_body_alpha():
    # subject 4x4 fully opaque on transparent background -> clean
    plane = [[0] * 8 for _ in range(8)]
    for y in range(2, 6):
        for x in range(2, 6):
            plane[y][x] = 255
    stats = alpha_stats(plane)
    assert stats["mean_alpha"] == 1.0 and stats["verdict"] == "clean"
    # key eating the subject: interior at 45% alpha -> damaged,
    # even though most of the frame is transparent
    for y in range(2, 6):
        for x in range(2, 6):
            plane[y][x] = 115
    stats = alpha_stats(plane)
    assert stats["mean_alpha"] < 0.5 and stats["verdict"] == "damaged"
    assert chroma_verdict(0.9) == "check"
    assert alpha_stats([[0, 0], [0, 0]])["verdict"] == "empty"

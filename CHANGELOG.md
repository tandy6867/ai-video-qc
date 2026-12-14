# Changelog

## 0.2.0 — 2026-12-14

- `subtitles`: SRT boundary check — shared endpoints (the drawtext
  double-drawn frame), overlaps, non-positive durations; `--fix`
  writes a corrected SRT with touching ends pulled back 0.02 s.
- `chroma`: chroma-key alpha check measuring mean alpha inside the
  subject bounding box (clean >= 0.95, damaged < 0.80), catching keys
  that eat the product while whole-frame transparency looks fine.
- Tests for both checks, including the production failure shapes.

## 0.1.0 — 2026-12-14

- First public release, extracted from a production short-video QC workflow.
- `mouth`: MediaPipe FaceLandmarker mouth-openness timeline with
  open/closed/ambiguous classification and `--fail-on-closed` CI gate.
- `transcribe`: faster-whisper narration check with script similarity
  and missing-number detection.
- `face`: InsightFace same-person check across shots.
- `report`: combined JSON quality report.
- Field notes: subtitle boundary frames, chroma-key body-alpha
  measurement, Whisper model-size guidance for numbers.

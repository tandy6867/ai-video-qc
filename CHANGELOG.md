# Changelog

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

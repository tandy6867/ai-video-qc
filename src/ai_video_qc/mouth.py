"""Mouth-openness timeline via MediaPipe Tasks FaceLandmarker (CPU).

For every sampled frame we measure

    openness = distance(inner upper lip, inner lower lip) / mouth width

using FaceMesh landmarks 13 / 14 (inner lips) and 61 / 291 (corners).
Normalising by mouth width makes the number roughly scale-invariant, so
the same thresholds work for close-ups and medium shots:

    openness > 0.15   mouth clearly open (speaking)
    openness < 0.05   mouth closed
    in between        ambiguous -- look at the frame

The check this enables: no narration sentence should play over frames
where the mouth is closed or no face is visible. Audio energy alone is
not a substitute -- a clip can have loud audio while the generated
presenter's mouth never moves.
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
ENV_MODEL = "AI_VIDEO_QC_FACE_LANDMARKER"

OPEN_THRESHOLD = 0.15
CLOSED_THRESHOLD = 0.05


@dataclass
class MouthSample:
    t: float
    openness: float | None  # None when no face / no frame
    status: str  # "open" | "closed" | "ambiguous" | "noface" | "noframe"

    def to_dict(self) -> dict:
        return {"t": round(self.t, 3), "openness": self.openness, "status": self.status}


def classify(openness: float | None) -> str:
    if openness is None:
        return "noface"
    if openness > OPEN_THRESHOLD:
        return "open"
    if openness < CLOSED_THRESHOLD:
        return "closed"
    return "ambiguous"


def openness_from_points(upper, lower, left_corner, right_corner) -> float:
    """Pure geometry, kept separate so it can be unit-tested without MediaPipe."""
    gap = math.dist(upper, lower)
    width = math.dist(left_corner, right_corner)
    return gap / max(width, 1e-6)


def default_model_path() -> Path:
    env = os.environ.get(ENV_MODEL)
    if env:
        return Path(env).expanduser()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "ai-video-qc" / "face_landmarker.task"


def ensure_model(path: Path | None = None) -> Path:
    """Return the FaceLandmarker model path, downloading it once if needed."""
    path = path or default_model_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)  # noqa: S310 - fixed Google URL
    return path


def mouth_timeline(
    video: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    fps: float = 5.0,
    model_path: str | Path | None = None,
) -> list[MouthSample]:
    """Sample mouth openness between start_s and end_s (default: whole clip)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = ensure_model(Path(model_path) if model_path else None)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    if end_s is None:
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        rate = cap.get(cv2.CAP_PROP_FPS) or 24.0
        end_s = frames / rate if frames > 0 else start_s

    samples: list[MouthSample] = []
    t = start_s
    try:
        while t <= end_s + 1e-6:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                samples.append(MouthSample(t, None, "noframe"))
                t += 1.0 / fps
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(image)
            if not result.face_landmarks:
                samples.append(MouthSample(t, None, "noface"))
                t += 1.0 / fps
                continue
            lm = result.face_landmarks[0]
            h, w = frame.shape[:2]

            def pt(i: int) -> tuple[float, float]:
                return (lm[i].x * w, lm[i].y * h)

            value = openness_from_points(pt(13), pt(14), pt(61), pt(291))
            samples.append(MouthSample(t, round(value, 3), classify(value)))
            t += 1.0 / fps
    finally:
        cap.release()
        landmarker.close()
    return samples


def summarise(samples: list[MouthSample]) -> dict:
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.status] = counts.get(s.status, 0) + 1
    speaking = counts.get("open", 0)
    total = len(samples) or 1
    return {
        "samples": len(samples),
        "counts": counts,
        "open_ratio": round(speaking / total, 3),
        "closed_windows": [
            round(s.t, 2) for s in samples if s.status in ("closed", "noface")
        ],
    }

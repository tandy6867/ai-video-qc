"""Same-person check across shots via InsightFace embeddings (CPU).

AI video generators quietly swap the presenter's face between segments.
Embed the largest face in a frame from each shot and compare cosine
similarity:

    > 0.7   same person
    < 0.6   likely a different person -- reshoot or recast
    between check visually; warm/night lighting and profile angles
            depress the score even for the same person

Only use this on faces you generated or have rights to process. It is a
consistency check for your own productions, not an identification tool.
"""

from __future__ import annotations

import math
from pathlib import Path

SAME_THRESHOLD = 0.7
DIFFERENT_THRESHOLD = 0.6


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return round(dot / (na * nb), 3)


def verdict(score: float) -> str:
    if score > SAME_THRESHOLD:
        return "same"
    if score < DIFFERENT_THRESHOLD:
        return "different"
    return "uncertain"


def _largest_face_embedding(app, frame):
    faces = app.get(frame)
    if not faces:
        return None
    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    )
    return face.normed_embedding


def frame_at(video: str | Path, t_s: float):
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"no frame at {t_s}s in {video}")
        return frame
    finally:
        cap.release()


def compare_frames(frame_a, frame_b, model_name: str = "buffalo_l") -> dict:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    emb_a = _largest_face_embedding(app, frame_a)
    emb_b = _largest_face_embedding(app, frame_b)
    if emb_a is None or emb_b is None:
        return {"similarity": None, "verdict": "noface"}
    score = cosine(list(emb_a), list(emb_b))
    return {"similarity": score, "verdict": verdict(score)}


def compare_videos(
    video_a: str | Path,
    t_a: float,
    video_b: str | Path,
    t_b: float,
    model_name: str = "buffalo_l",
) -> dict:
    return compare_frames(
        frame_at(video_a, t_a), frame_at(video_b, t_b), model_name=model_name
    )

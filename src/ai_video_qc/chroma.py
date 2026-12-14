"""Chroma-key alpha check: measure alpha INSIDE the subject, not the frame.

Keying a green-screen product shot, one filter produced 87.7%
transparent pixels overall -- looked fine -- while the product body
itself averaged alpha 0.45, rendering dark and speckled on composite.
A tighter key gave body alpha 1.00. Whole-frame transparency hides the
damage; mean alpha inside the subject's bounding box exposes it.

Feed this the keyed result (PNG/WebP still, or a frame with an alpha
channel). Verdicts, from production measurements:

    body mean alpha >= 0.95   clean key (subject fully opaque)
    0.80 .. 0.95              check edges/interior visually
    < 0.80                    key is eating the subject -- re-key tighter
"""

from __future__ import annotations

from pathlib import Path

CLEAN_THRESHOLD = 0.95
DAMAGED_THRESHOLD = 0.80


def verdict(mean_alpha: float) -> str:
    if mean_alpha >= CLEAN_THRESHOLD:
        return "clean"
    if mean_alpha >= DAMAGED_THRESHOLD:
        return "check"
    return "damaged"


def alpha_stats(alpha_rows, bbox=None) -> dict:
    """Pure stats over a 2-D alpha plane (rows of 0..255 ints).

    bbox is (x, y, w, h); default is the bounding box of pixels with
    alpha > 10, so interior holes still count against the subject.
    """
    rows = [list(r) for r in alpha_rows]
    height = len(rows)
    width = len(rows[0]) if height else 0
    if bbox is None:
        xs, ys = [], []
        for y, row in enumerate(rows):
            for x, v in enumerate(row):
                if v > 10:
                    xs.append(x)
                    ys.append(y)
        if not xs:
            return {"verdict": "empty", "mean_alpha": 0.0, "bbox": None,
                    "opaque_ratio": 0.0, "transparent_ratio": 1.0}
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    x, y, w, h = bbox
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, width - x), min(h, height - y)
    values = [rows[yy][xx] for yy in range(y, y + h) for xx in range(x, x + w)]
    if not values:
        return {"verdict": "empty", "mean_alpha": 0.0, "bbox": list(bbox),
                "opaque_ratio": 0.0, "transparent_ratio": 1.0}
    mean = sum(values) / len(values) / 255.0
    return {
        "bbox": [x, y, w, h],
        "mean_alpha": round(mean, 3),
        "opaque_ratio": round(sum(1 for v in values if v >= 250) / len(values), 3),
        "transparent_ratio": round(sum(1 for v in values if v <= 5) / len(values), 3),
        "verdict": verdict(mean),
    }


def check_image(path: str | Path, bbox=None) -> dict:
    """Alpha stats for a still image with an alpha channel."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if img.ndim != 3 or img.shape[2] < 4:
        return {"file": str(path), "verdict": "no_alpha_channel",
                "detail": "image has no alpha channel; key it first, and do "
                          "not route the keyed layer through H.264 (drops alpha)"}
    alpha = img[:, :, 3]
    result = alpha_stats(alpha.tolist(), bbox=bbox)
    result["file"] = str(path)
    return result

"""Small image helpers shared by the web pages, the CLI, the gallery mirror and Telegram."""

from __future__ import annotations

import cv2
import numpy as np

BOX_COLOUR = (0, 176, 255)     # BGR: the orange of a drawn box (detector find, extra-camera region)
ROI_COLOUR = (0, 255, 0)


def shrink(img: np.ndarray, max_side: int) -> np.ndarray:
    """`img` with its longer side at most `max_side` px (area resampling); never enlarged."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def encode(img: np.ndarray, ext: str = ".jpg", quality: int = 85) -> bytes | None:
    """The image as JPEG (or PNG) bytes; None when OpenCV cannot encode it."""
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else [])
    return buf.tobytes() if ok else None


def draw_box(img: np.ndarray, box: tuple[float, float, float, float], thickness: int = 2) -> None:
    """Draw `box` (x, y, w, h as fractions of `img`) on `img`, in place."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    cv2.rectangle(img, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), BOX_COLOUR, thickness)


def roi_overlay(grey: np.ndarray, roi) -> np.ndarray:
    """A lores grey frame as BGR with the ROI polygon drawn on it."""
    img = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    pts = np.array(roi, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=ROI_COLOUR, thickness=1)
    return img

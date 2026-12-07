"""General-purpose face detectors used inside the infant box (cascade ROI).

Both detectors are small, run on the CPU in a few milliseconds and are downloaded on first use
into ``models/``. They were trained on adult faces; to cope with the arbitrary head orientation
of an infant seen from above, every search region is also tried rotated by 90, 180 and 270
degrees, and the box is rotated back into the original image.

Boxes are (x, y, w, h, score) in the coordinates of the image passed in (RGB).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

MEDIAPIPE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                 "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")

DetBox = tuple[float, float, float, float, float]


def _download(url: str, name: str) -> Path:
    path = MODELS_DIR / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


class MediaPipeFaceDetector:
    name = "mediapipe"

    def __init__(self, min_score: float = 0.4):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        path = _download(MEDIAPIPE_URL, "blaze_face_short_range.tflite")
        opts = vision.FaceDetectorOptions(base_options=mpp.BaseOptions(model_asset_path=str(path)),
                                          min_detection_confidence=min_score)
        self.mp, self.det = mp, vision.FaceDetector.create_from_options(opts)

    def __call__(self, rgb: np.ndarray) -> list[DetBox]:
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        out = []
        for d in self.det.detect(img).detections:
            b = d.bounding_box
            out.append((float(b.origin_x), float(b.origin_y), float(b.width), float(b.height),
                        float(d.categories[0].score)))
        return out


class YuNetFaceDetector:
    name = "yunet"

    def __init__(self, min_score: float = 0.5):
        path = _download(YUNET_URL, "face_detection_yunet_2023mar.onnx")
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), min_score, 0.3, 5)

    def __call__(self, rgb: np.ndarray) -> list[DetBox]:
        h, w = rgb.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces]


DETECTORS = {"mediapipe": MediaPipeFaceDetector, "yunet": YuNetFaceDetector}

_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def unrotate_box(box: DetBox, angle: int, w: int, h: int) -> DetBox:
    """Map a box found in the image rotated clockwise by ``angle`` back to the original (w x h) image."""
    x, y, bw, bh, s = box
    corners = np.array([[x, y], [x + bw, y], [x, y + bh], [x + bw, y + bh]], dtype=float)
    if angle == 0:
        pts = corners
    elif angle == 90:     # rotated size (h, w): (xr, yr) -> (yr, h - 1 - xr)
        pts = np.stack([corners[:, 1], h - corners[:, 0]], axis=1)
    elif angle == 180:
        pts = np.stack([w - corners[:, 0], h - corners[:, 1]], axis=1)
    elif angle == 270:    # (xr, yr) -> (w - 1 - yr, xr)
        pts = np.stack([w - corners[:, 1], corners[:, 0]], axis=1)
    else:
        raise ValueError(angle)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return float(x1), float(y1), float(x2 - x1), float(y2 - y1), s


def detect_any_rotation(detector, rgb: np.ndarray, angles=(0, 90, 180, 270)) -> Optional[DetBox]:
    """Best face over the four orientations, in the coordinates of ``rgb``."""
    h, w = rgb.shape[:2]
    best: Optional[DetBox] = None
    for a in angles:
        img = rgb if a == 0 else cv2.rotate(rgb, _ROT[a])
        for b in detector(img):
            b = unrotate_box(b, a, w, h)
            if best is None or b[4] > best[4]:
                best = b
    return best


def detect_all_rotations(detector, rgb: np.ndarray, angles=(0, 90, 180, 270)) -> list[DetBox]:
    """All faces over the four orientations, in the coordinates of ``rgb``."""
    h, w = rgb.shape[:2]
    out: list[DetBox] = []
    for a in angles:
        img = rgb if a == 0 else cv2.rotate(rgb, _ROT[a])
        out.extend(unrotate_box(b, a, w, h) for b in detector(img))
    return out

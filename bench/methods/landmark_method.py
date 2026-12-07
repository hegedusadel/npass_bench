"""Landmark-based rule system (MediaPipe Face Landmarker), video version.

Builds on the laboratory notebooks ``MakeLandmarksOnIMages.ipynb`` (landmark
extraction, rotation retries) and ``heurisztikaAlapuSIrashozvagyFajdalmasArckifejezeshez.ipynb``
(CryHeuristicDetector rules). Changes compared with the notebooks:

* runs on the face crop of every sampled frame of a clip, not on single images;
* the crop is given to MediaPipe in RGB (the notebook passed OpenCV's BGR);
* the crop is upscaled to at least ``min_side`` pixels and retried rotated by
  90/180/270 degrees - top-view infants often lie sideways;
* rules that need a 'neutral baseline' (mouth corners, chin, nostrils) are not
  used inside a clip, because the first frame of a clip is not necessarily neutral;
* besides the heuristic, MediaPipe's blendshape coefficients are mapped to the
  facial actions of the Neonatal Facial Coding System (NFCS);
* the share of frames with detected landmarks is reported (robustness).

Scores (``params["score"]``):
  heuristic   - fraction of the baseline-free rules of the notebook satisfied (0..1)
  nfcs_blend  - mean of NFCS-like blendshape groups: brow lowering, eye squeeze,
                nasolabial furrow (nose sneer), open / stretched mouth (0..1)
  nfcs_count  - fraction of these four actions above ``au_threshold`` (0..1)
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .base import ClipScore, Method, register

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# MediaPipe Face Mesh indices used by the laboratory notebook
LMK = {
    "upper_lip": 13, "lower_lip": 14, "mouth_left": 78, "mouth_right": 308,
    "mouth_corner_left": 61, "mouth_corner_right": 291,
    "left_eye_top": 159, "left_eye_bottom": 145, "left_eye_left": 33, "left_eye_right": 133,
    "right_eye_top": 386, "right_eye_bottom": 374, "right_eye_left": 362, "right_eye_right": 263,
    "chin": 152, "nostril_left": 98, "nostril_right": 327,
}

NFCS_GROUPS = {  # NFCS facial action -> MediaPipe blendshape names (left/right averaged, max within group)
    "brow_lowering": [("browDownLeft", "browDownRight")],
    "eye_squeeze": [("eyeSquintLeft", "eyeSquintRight")],
    "nasolabial_furrow": [("noseSneerLeft", "noseSneerRight")],
    "mouth_open_stretch": [("jawOpen",), ("mouthStretchLeft", "mouthStretchRight")],
}


def frame_features(pts: np.ndarray) -> dict:
    """Geometric features of one face (pts: N x 2 pixel coordinates), as in CryHeuristicDetector."""
    p = {k: pts[i] for k, i in LMK.items()}
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
    le = (p["left_eye_left"] + p["left_eye_right"]) / 2
    re = (p["right_eye_left"] + p["right_eye_right"]) / 2
    io = float(np.linalg.norm(le - re)) + 1e-6
    mouth_open = d("upper_lip", "lower_lip") / io
    mouth_width = d("mouth_left", "mouth_right") / io
    eye_l = d("left_eye_top", "left_eye_bottom") / (d("left_eye_left", "left_eye_right") + 1e-6)
    eye_r = d("right_eye_top", "right_eye_bottom") / (d("right_eye_left", "right_eye_right") + 1e-6)
    mouth_center = (p["mouth_left"] + p["mouth_right"]) / 2
    return {
        "mouth_open": mouth_open,
        "mouth_aspect_ratio": mouth_open / (mouth_width + 1e-6),
        "eye_open": (eye_l + eye_r) / 2,
        "symmetry": abs(float(p["mouth_corner_left"][1] - p["mouth_corner_right"][1])) / io,
        "_mouth_center": mouth_center,
        "_io": io,
    }


def heuristic_score(feats: list[dict], th: dict) -> float:
    """Baseline-free rules of CryHeuristicDetector, evaluated per frame and averaged over the clip."""
    if not feats:
        return float("nan")
    scores = []
    closed_run = 0
    for i, f in enumerate(feats):
        s = 0
        s += f["mouth_open"] > th["mouth_open"]
        s += f["mouth_aspect_ratio"] > th["mouth_aspect_ratio"]
        closed_run = closed_run + 1 if f["eye_open"] < th["eye_closed"] else 0
        s += closed_run >= th["min_closed_frames"]
        s += f["symmetry"] > th["symmetry"]
        if i > 0:  # mouth movement between consecutive sampled frames (replaces the LK optical flow)
            move = float(np.linalg.norm(f["_mouth_center"] - feats[i - 1]["_mouth_center"])) / f["_io"]
            s += move > th["mouth_motion"]
        scores.append(s / 5.0)
    return float(np.mean(scores))


def nfcs_actions(blend: dict) -> dict:
    out = {}
    for action, groups in NFCS_GROUPS.items():
        vals = [np.mean([blend.get(n, 0.0) for n in g]) for g in groups]
        out[action] = float(max(vals))
    return out


@register("landmark")
class LandmarkMethod(Method):
    name = "landmark"

    def __init__(self, device: str = "cpu", model_path: Optional[str] = None, min_side: int = 256,
                 min_face_conf: float = 0.3, try_rotations: bool = True, clahe: bool = False):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        path = Path(model_path) if model_path else Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading MediaPipe face landmarker to {path} ...")
            urllib.request.urlretrieve(MODEL_URL, path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(path)),
            output_face_blendshapes=True,
            num_faces=1,
            min_face_detection_confidence=min_face_conf,
            min_face_presence_confidence=min_face_conf,
        )
        self.mp = mp
        self.detector = vision.FaceLandmarker.create_from_options(opts)
        self.min_side, self.try_rotations = min_side, try_rotations
        # Contrast-limited histogram equalisation of the luminance: helps in dim / blue-light incubators
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
        self._cache: OrderedDict[str, list] = OrderedDict()

    # --- landmark extraction -------------------------------------------------
    def _detect(self, rgb: np.ndarray):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.detector.detect(img)
        if not res.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        pts = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)
        blend = {c.category_name: float(c.score) for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
        return pts, blend

    def extract(self, crop: np.ndarray):
        """Landmarks (in the upright orientation where they were found) and blendshapes, or None."""
        h, w = crop.shape[:2]
        s = max(1.0, self.min_side / min(h, w))
        img = cv2.resize(crop, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC) if s > 1 else crop
        if getattr(self, "clahe", None) is not None:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            lab[..., 0] = self.clahe.apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        rotations = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
        for rot in rotations if self.try_rotations else rotations[:1]:
            r = self._detect(img if rot is None else cv2.rotate(img, rot))
            if r is not None:
                return r
        return None

    def _extract_all(self, crops: list[np.ndarray]) -> list:
        h = hashlib.blake2b(digest_size=16)
        for c in crops:
            h.update(str(c.shape).encode())
            h.update(np.ascontiguousarray(c).data)
        key = h.hexdigest()
        if key not in self._cache:
            self._cache[key] = [self.extract(c) for c in crops]
            if len(self._cache) > 32:
                self._cache.popitem(last=False)
        return self._cache[key]

    # --- scoring --------------------------------------------------------------
    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0, "n_detected": 0})
        found = [r for r in self._extract_all(crops) if r is not None]
        extra = {"n_frames": len(crops), "n_detected": len(found)}
        if not found:
            return ClipScore(float("nan"), extra=extra)  # no landmarks: not assessable
        kind = params.get("score", "nfcs_blend")
        actions = [nfcs_actions(b) for _, b in found]
        mean_actions = {k: float(np.mean([a[k] for a in actions])) for k in NFCS_GROUPS}
        extra.update({f"au_{k}": round(v, 4) for k, v in mean_actions.items()})
        feats = [frame_features(p) for p, _ in found]
        for k in ("mouth_open", "mouth_aspect_ratio", "eye_open", "symmetry"):
            extra[f"f_{k}"] = round(float(np.mean([f[k] for f in feats])), 4)
        moves = [float(np.linalg.norm(feats[i]["_mouth_center"] - feats[i - 1]["_mouth_center"])) / feats[i]["_io"]
                 for i in range(1, len(feats))]
        extra["f_mouth_motion"] = round(float(np.mean(moves)), 4) if moves else 0.0
        if kind == "heuristic":
            th = {"mouth_open": 0.3, "mouth_aspect_ratio": 0.3, "eye_closed": 0.2, "min_closed_frames": 2,
                  "symmetry": 0.05, "mouth_motion": 0.05, **params.get("thresholds", {})}
            score = heuristic_score(feats, th)
        elif kind == "nfcs_blend":
            score = float(np.mean(list(mean_actions.values())))
        elif kind == "nfcs_count":
            t = float(params.get("au_threshold", 0.3))
            score = float(np.mean([np.mean([v > t for v in a.values()]) for a in actions]))
        else:
            raise ValueError(f"unknown landmark score {kind!r}")
        return ClipScore(score, extra=extra)


# The Otsu crease method lives in its own module; importing it here registers it
# whenever the landmark family is loaded by create_method().
from . import otsu_method  # noqa: E402,F401

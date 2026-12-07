"""Otsu-based skin-crease ("tension") score - wrapper around the laboratory's OTSU_alap module.

The laboratory module (``OTSU_alap/otsu_expression.py``, written in the host lab) works on one frame:
DarkPose finds the eyes (and the nose), regions under both eyes and at the glabella are cut out
aligned with the eye axis, edges are enhanced and an Otsu threshold separates crease pixels from
smooth skin. Rules reject eyelid/eyebrow contours and eyelashes; the result is a 0..1
``cry_score`` per frame, or no score if the eyes are not found reliably.

This wrapper runs it on the face crops of a clip, exactly like every other method of the
benchmark, and aggregates the frame scores. Frames without reliable eyes are left out; a clip
without any scored frame is not assessable (NaN). Per-region scores are kept in ``extra`` so that
the contribution of the under-eye and glabella regions can be analysed.

params:
  aggregation        mean | max | median | topNN (default mean)
  conf_threshold     eye keypoint confidence (default 0.2)
  under_eye_weight   weight of the under-eye regions vs the glabella (default 0.7, as in the module)
  min_side           crops are upscaled so that their shorter side is at least this (default 384)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .base import ClipScore, Method, aggregate, register

REGIONS = ("under_left_eye", "under_right_eye", "glabella")


@register("otsu_crease")
class OtsuCreaseMethod(Method):
    def __init__(self, otsu_dir: str = "../OTSU_alap", device: str = "cpu"):
        d = Path(otsu_dir)
        if not d.is_absolute():
            d = (Path(__file__).resolve().parents[2] / otsu_dir).resolve()
        if not (d / "otsu_expression.py").is_file():
            raise FileNotFoundError(f"OTSU_alap not found at {d} (set init.otsu_dir in the config)")
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        import torch
        from otsu_expression import assess_expression  # noqa: E402  (laboratory module)
        from pose_estimator import PoseEstimator  # noqa: E402

        self.assess = assess_expression
        self.pose = PoseEstimator(device=torch.device(device))
        self._cache: dict[int, tuple] = {}

    def _frame(self, crop_rgb: np.ndarray, conf: float, min_side: int):
        h, w = crop_rgb.shape[:2]
        s = max(1.0, min_side / max(1, min(h, w)))
        img = cv2.resize(crop_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC) if s > 1 else crop_rgb
        key = hash((img.shape, img[::8, ::8].tobytes(), conf))
        if key not in self._cache:
            kp, sc = self.pose.infer_rgb(img)
            res = self.assess(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), kp, sc, conf_threshold=conf)
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[key] = (res.reason, {k: (v.valid, v.score) for k, v in res.regions.items()})
        return self._cache[key]

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        conf = float(params.get("conf_threshold", 0.2))
        w_under = float(params.get("under_eye_weight", 0.7))
        min_side = int(params.get("min_side", 384))
        extra = {"n_frames": len(crops), "n_scored": 0}
        if not crops:
            return ClipScore(float("nan"), extra=extra)
        scores, per_region = [], {r: [] for r in REGIONS}
        for c in crops:
            reason, regions = self._frame(c, conf, min_side)
            if reason == "low_eye_confidence" or not regions:
                continue
            under = [regions[r][1] for r in REGIONS[:2] if r in regions and regions[r][0]]
            gl = regions.get("glabella")
            parts, weights = [], []
            if under:
                parts.append(float(np.mean(under))); weights.append(w_under)
            if gl is not None and gl[0]:
                parts.append(float(gl[1])); weights.append(1.0 - w_under)
            if not parts or sum(weights) <= 0:
                continue
            scores.append(float(np.dot(parts, weights) / sum(weights)))
            for r in REGIONS:
                if r in regions and regions[r][0]:
                    per_region[r].append(float(regions[r][1]))
        extra["n_scored"] = len(scores)
        for r, v in per_region.items():
            extra[f"r_{r}"] = round(float(np.mean(v)), 4) if v else None
        if not scores:
            return ClipScore(float("nan"), extra=extra)  # eyes not found: not assessable
        return ClipScore(aggregate(scores, params.get("aggregation", "mean")), extra=extra)


from . import legacy_ablation  # noqa: E402,F401  (registers clip_legacy_ablation)

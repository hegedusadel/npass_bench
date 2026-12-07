"""Landmark method logic with a stub detector (MediaPipe not needed)."""
from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.methods import landmark_method as lm  # noqa: E402


def face(mouth_open=2.0, eye_open=8.0, mouth_shift=0.0):
    """478 points; only the indices used by the rules matter. Inter-ocular distance = 40 px."""
    pts = np.zeros((478, 2), np.float32)
    L = lm.LMK
    for side, cx in (("left", 30.0), ("right", 70.0)):
        pts[L[f"{side}_eye_left"]] = (cx - 10, 40)
        pts[L[f"{side}_eye_right"]] = (cx + 10, 40)
        pts[L[f"{side}_eye_top"]] = (cx, 40 - eye_open / 2)
        pts[L[f"{side}_eye_bottom"]] = (cx, 40 + eye_open / 2)
    pts[L["mouth_left"]] = (35 + mouth_shift, 80)
    pts[L["mouth_right"]] = (65 + mouth_shift, 80)
    pts[L["mouth_corner_left"]] = (33, 80)
    pts[L["mouth_corner_right"]] = (67, 80)
    pts[L["upper_lip"]] = (50, 80 - mouth_open / 2)
    pts[L["lower_lip"]] = (50, 80 + mouth_open / 2)
    return pts


TH = {"mouth_open": 0.3, "mouth_aspect_ratio": 0.3, "eye_closed": 0.2, "min_closed_frames": 2,
      "symmetry": 0.05, "mouth_motion": 0.05}


def test_features_normalised_by_interocular():
    f = lm.frame_features(face(mouth_open=20))
    assert f["mouth_open"] == pytest.approx(0.5, abs=1e-3)       # 20 / 40
    assert f["eye_open"] == pytest.approx(0.4, abs=1e-3)         # 8 / 20


def test_heuristic_calm_vs_crying():
    calm = [lm.frame_features(face()) for _ in range(6)]
    cry = [lm.frame_features(face(mouth_open=24, eye_open=1, mouth_shift=(i % 2) * 6)) for i in range(6)]
    s_calm, s_cry = lm.heuristic_score(calm, TH), lm.heuristic_score(cry, TH)
    assert s_calm == 0.0 and s_cry > 0.6


def test_nfcs_actions_mapping():
    a = lm.nfcs_actions({"browDownLeft": 0.8, "browDownRight": 0.6, "jawOpen": 0.1,
                         "mouthStretchLeft": 0.5, "mouthStretchRight": 0.7})
    assert a["brow_lowering"] == pytest.approx(0.7)
    assert a["mouth_open_stretch"] == pytest.approx(0.6)   # max(jaw 0.1, stretch 0.6)
    assert a["eye_squeeze"] == 0.0


class StubLandmark(lm.LandmarkMethod):
    """Finds a face only when the crop is wider than tall (i.e. after rotating a 'sideways' crop)."""

    def __init__(self):
        self.min_side, self.try_rotations, self._cache, self.calls = 64, True, OrderedDict(), 0

    def _detect(self, rgb):
        self.calls += 1
        h, w = rgb.shape[:2]
        if w <= h:
            return None
        painful = rgb.mean() > 100
        blend = {"browDownLeft": 0.8, "browDownRight": 0.8, "eyeSquintLeft": 0.7, "eyeSquintRight": 0.7,
                 "noseSneerLeft": 0.5, "noseSneerRight": 0.5, "jawOpen": 0.6} if painful else {}
        return face(mouth_open=24 if painful else 2), blend


def test_rotation_retry_coverage_and_scores():
    m = StubLandmark()
    sideways_pain = [np.full((80, 40, 3), 200, np.uint8)] * 4   # taller than wide -> needs rotation
    upright_calm = [np.full((40, 80, 3), 20, np.uint8)] * 4
    r_pain = m.score_clip(sideways_pain, {"score": "nfcs_blend"})
    r_calm = m.score_clip(upright_calm, {"score": "nfcs_blend"})
    assert r_pain.extra["n_detected"] == 4 and r_pain.p_pain > 0.5 > r_calm.p_pain
    calls = m.calls
    r2 = m.score_clip(sideways_pain, {"score": "nfcs_count", "au_threshold": 0.3})
    assert m.calls == calls                      # landmarks cached across configurations
    assert r2.p_pain == pytest.approx(1.0)
    m.try_rotations = False
    m._cache.clear()
    r3 = m.score_clip(sideways_pain, {"score": "heuristic"})
    assert r3.extra["n_detected"] == 0 and np.isnan(r3.p_pain)

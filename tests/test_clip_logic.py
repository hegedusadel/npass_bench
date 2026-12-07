"""CLIP method logic with a stub backbone (no torch / weights needed)."""

from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.methods import clip_method as cm  # noqa: E402


class StubBackbone(cm._ClipBackbone):
    """Text i gets a fixed unit vector; images point towards 'pain' if red-dominant."""

    def __init__(self):
        self.logit_scale = 100.0
        self._text_cache, self._img_cache, self.last_hit = {}, OrderedDict(), False
        self.n_embed_calls = 0

    def text_emb(self, prompts):
        vecs = []
        for t in prompts:
            painful = any(w in t.lower() for w in ("pain", "grimac", "distress"))
            v = np.array([1.0, 0.0, 0.0]) if painful else np.array([0.0, 1.0, 0.0])
            if "sleeping baby" == t.lower():
                v = np.array([0.0, 0.0, 1.0])
            vecs.append(v)
        return np.array(vecs)

    def _embed_images(self, images, batch):
        self.n_embed_calls += 1
        out = []
        for im in images:
            r, b = im[..., 0].mean(), im[..., 2].mean()
            v = np.array([r, b, 0.0]) + 1e-6
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def make(method_cls):
    m = method_cls.__new__(method_cls)
    m.bb = StubBackbone()
    return m


RED = np.zeros((10, 10, 3), np.uint8); RED[..., 0] = 200
BLUE = np.zeros((10, 10, 3), np.uint8); BLUE[..., 2] = 200


def test_flatten_prompts_validates():
    texts, owners = cm.flatten_prompts({"pain": ["a"], "calm": ["b", "c"]})
    assert texts == ("a", "b", "c") and owners == ["pain", "calm", "calm"]
    with pytest.raises(ValueError):
        cm.flatten_prompts({"pain": ["a"]})
    with pytest.raises(ValueError):
        cm.flatten_prompts({"pain": ["a"], "calm": ["b"], "hungry": ["c"]})


def test_class_probs_sum_to_one():
    probs = np.array([[0.2, 0.3, 0.5]])
    cp = cm.class_probs(probs, ["pain", "calm", "calm"])
    assert cp["pain"][0] == pytest.approx(0.2) and cp["calm"][0] == pytest.approx(0.8)


def test_clip_scores_and_cache():
    m = make(cm.ClipMethod)
    params = {"prompts": {"pain": ["baby in pain"], "calm": ["calm baby", "happy baby"]}}
    red = m.score_clip([RED] * 4, params)
    blue = m.score_clip([BLUE] * 4, params)
    assert red.p_pain > 0.9 > 0.1 > blue.p_pain
    assert red.extra["cached"] is False
    again = m.score_clip([RED] * 4, {**params, "aggregation": "max"})
    assert again.extra["cached"] is True and m.bb.n_embed_calls == 2
    assert np.isnan(m.score_clip([], params).p_pain)


def test_legacy_rule():
    m = make(cm.ClipLegacyMethod)
    res = m.score_clip([RED] * 3 + [BLUE], {"pain_prob_threshold": 0.40})
    assert res.label == "pain" and res.extra["frac_pain"] == pytest.approx(0.75)
    res = m.score_clip([BLUE] * 4, {})
    assert res.label == "calm"

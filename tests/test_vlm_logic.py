"""VLM prompt construction and few-shot example selection (no model weights needed)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.methods import vlm_method as vm  # noqa: E402

PIL = pytest.importorskip("PIL")


def make_exemplars(tmp_path):
    from PIL import Image

    for sub in ("A", "B", "C"):
        for lab in ("pain", "calm"):
            for i in range(2):
                Image.new("RGB", (40, 40), (200 if lab == "pain" else 20, 50, 50)).save(tmp_path / f"{sub}__{lab}__seg_{i}.jpg")
    (tmp_path / "junk.jpg").write_bytes(b"")  # ignored: wrong name pattern
    return vm.load_exemplars(tmp_path)


def test_choose_exemplars_excludes_infant_and_balances(tmp_path):
    ex = make_exemplars(tmp_path)
    assert len(ex) == 12
    for sub in ("A", "B", "C"):
        picked = vm.choose_exemplars(ex, sub, 2)
        assert len(picked) == 4
        assert all(e["subject"] != sub for e in picked)
        assert sorted(e["label"] for e in picked) == ["calm", "calm", "pain", "pain"]
    assert vm.choose_exemplars(ex, "A", 2) == vm.choose_exemplars(ex, "A", 2)  # deterministic


def make_method(tmp_path=None):
    m = vm.QwenVLMethod.__new__(vm.QwenVLMethod)
    m.exemplars = make_exemplars(tmp_path) if tmp_path else []
    m._ex_cache = {}
    m.current_clip = SimpleNamespace(segment=SimpleNamespace(subject="A"))
    return m


def test_zero_shot_message():
    m = make_method()
    crops = [np.full((300, 200, 3), i * 20, np.uint8) for i in range(8)]
    msgs = m.build_messages(crops, {"n_frames": 4, "image_side": 112})
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    imgs = [c for c in msgs[0]["content"] if c["type"] == "image"]
    assert len(imgs) == 4 and max(imgs[0]["image"].size) == 112
    assert "4 frames" in msgs[0]["content"][-1]["text"]


def test_few_shot_messages(tmp_path):
    m = make_method(tmp_path)
    crops = [np.zeros((50, 50, 3), np.uint8)] * 3
    msgs = m.build_messages(crops, {"k_shot": 2, "n_frames": 4})
    roles = [x["role"] for x in msgs]
    assert roles == ["user", "assistant"] * 4 + ["user"]
    answers = [x["content"][0]["text"] for x in msgs if x["role"] == "assistant"]
    assert sorted(answers) == ["No", "No", "Yes", "Yes"]
    assert len([c for c in msgs[-1]["content"] if c["type"] == "image"]) == 3  # fewer crops than n_frames
    with pytest.raises(RuntimeError):
        make_method().build_messages(crops, {"k_shot": 1})

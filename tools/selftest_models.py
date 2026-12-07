#!/usr/bin/env python3
"""Check that the model-based methods load and run on this machine.

Downloads the weights on first run (internet needed once), scores a random
clip with every method, and prints load time and per-clip time.

    python tools/selftest_models.py
    python tools/selftest_models.py --methods clip xclip --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.methods.base import create_method  # noqa: E402

PROMPTS = {
    "pain": ["a newborn baby grimacing in pain"],
    "calm": ["a calm sleeping newborn baby"],
    "not_assessable": ["an image in which no face is visible"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["clip", "clip_legacy", "xclip"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    warm = [rng.integers(0, 255, (180, 160, 3), dtype=np.uint8) for _ in range(8)]
    crops = [rng.integers(0, 255, (180, 160, 3), dtype=np.uint8) for _ in range(8)]  # new images: no cache hit
    ok = True
    for name in args.methods:
        try:
            t0 = time.perf_counter()
            m = create_method(name, device=args.device)
            t_load = time.perf_counter() - t0
            params = {"prompts": PROMPTS} if name in ("clip", "xclip") else {}
            m.score_clip(warm, params)  # warm-up (first call is always slower)
            t0 = time.perf_counter()
            res = m.score_clip(crops, params)
            t_clip = time.perf_counter() - t0
            assert 0.0 <= res.p_pain <= 1.0, res
            print(f"OK   {name:12s} load {t_load:6.1f} s | {t_clip:6.3f} s / 8-frame clip | p_pain={res.p_pain:.3f} p_na={res.p_na}")
        except Exception as e:  # report every method, then fail
            ok = False
            print(f"FAIL {name:12s} {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

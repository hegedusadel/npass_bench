#!/usr/bin/env python3
"""Pain score over a whole recording (figure for the thesis) - uses the cache of tools/pseudo_label.py.

The windows sampled over the whole video (cascade face localisation, CLIP and SigLIP 2 frame scores)
are already in runs/pl_cache/<video>_s10_w100.npz. This plots the window scores against time and
shades the hand-labelled pain and calm segments of that video. No image is shown - only the curve.

    python tools/timeline_plot.py configs/robustness_cascade.yaml 20EN_konnyu.mp4
Output: runs/timeline_<video>.png and .pdf
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def to_s(v: str) -> float:
    parts = [float(x) for x in str(v).strip().split(":")]
    sec = 0.0
    for x in parts:
        sec = sec * 60 + x
    return sec


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bench.config import load_config

    cfg = load_config(sys.argv[1])
    video = sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "s10_w100"
    cdir = Path(cfg["_path"]).parent
    runs = cdir / cfg.get("output_dir", "../runs")
    z = np.load(runs / "pl_cache" / f"{Path(video).stem}_{tag}.npz", allow_pickle=True)
    meta = z["meta"].tolist()
    win = np.array([m["window"] for m in meta])
    t = np.array([m["t"] for m in meta])
    segs = []
    with open((cdir / cfg["segments"]).resolve(), encoding="utf-8") as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            if r["video"] == video:
                segs.append((to_s(r["start"]), to_s(r["end"]), r["label"]))

    plt.rcParams.update({"font.size": 10, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for a, b, lab in segs:
        ax.axvspan(a / 60, b / 60, color="#D55E00" if lab == "pain" else "#009E73", alpha=0.15, lw=0)
    for k, col, name in (("clip", "#0072B2", "CLIP"), ("siglip2", "#CC79A7", "SigLIP 2")):
        s = np.asarray(z[k])
        w = np.unique(win)
        tw = np.array([t[win == u].min() for u in w]) / 60
        sw = np.array([s[win == u].mean() for u in w])
        o = np.argsort(tw)
        ax.plot(tw[o], sw[o], "-o", ms=2.5, lw=1.0, color=col, label=name)
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color="#D55E00", alpha=0.3), Patch(color="#009E73", alpha=0.3)]
    l += ["painful segment", "calm segment"]
    ax.legend(h, l, ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_xlabel("time (min)")
    ax.set_ylabel("pain score")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    out = runs / f"timeline_{Path(video).stem}"
    fig.savefig(f"{out}.png", dpi=300)
    fig.savefig(f"{out}.pdf")
    print(f"saved {out}.png / .pdf  ({len(np.unique(win))} windows with a face, {len(segs)} labelled segments)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

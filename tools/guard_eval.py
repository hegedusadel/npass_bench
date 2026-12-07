"""Threshold rules on simulated single-state and mixed videos.

For every infant with both labels, three 'videos' are simulated from its clips:
mixed (all clips), calm only, pain only. The first n calm clips form the infant's
resting baseline and are left out of the test.

    python tools/guard_eval.py runs/<run>/scores.csv [config_id]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.metrics import otsu_threshold  # noqa: E402

CID = sys.argv[2] if len(sys.argv) > 2 else "clip|prompts=simple|pad_ratio=0.45|aggregation=mean"
s = pd.read_csv(sys.argv[1])
d = s[(s.config_id == CID) & s.label.isin(["pain", "calm"])]


def eta(x, t):
    a, b = x[x < t], x[x >= t]
    if not len(a) or not len(b):
        return 0.0
    return len(a) * len(b) / len(x) ** 2 * (a.mean() - b.mean()) ** 2 / x.var()


def run(rule, gapmin=0.1, k=2.0, n=5):
    out = []
    for sub, g in d.groupby("subject"):
        g = g.sort_values(["segment_id", "clip_idx"])
        calm = g[g.label == "calm"]
        if len(calm) < n + 2 or not (g.label == "pain").any():
            continue
        base = calm.head(n)
        rest = g.drop(base.index)
        mu, sd = base.p_pain.mean(), max(base.p_pain.std(), 1e-3)
        for scen, gg in [("mixed", rest), ("calm only", rest[rest.label == "calm"]), ("pain only", rest[rest.label == "pain"])]:
            x = gg.p_pain.to_numpy(float)
            t = otsu_threshold(x)
            a, b = x[x < t], x[x >= t]
            gap = b.mean() - a.mean()
            thr = {"otsu": t, "otsu+gap": t if gap >= gapmin else np.inf,
                   "baseline": mu + k * sd, "max(otsu,baseline)": max(t, mu + k * sd)}[rule]
            pred, y = x >= thr, (gg.label == "pain").to_numpy()
            out.append((sub, scen, round(eta(x, t), 2), round(gap, 3),
                        pred[~y].mean() if (~y).any() else np.nan, pred[y].mean() if y.any() else np.nan))
    return pd.DataFrame(out, columns=["subject", "video", "eta", "gap", "false_alarm", "recall"])


print(CID)
print(run("otsu")[["subject", "video", "eta", "gap"]].to_string(index=False))
for rule in ["otsu", "otsu+gap", "baseline", "max(otsu,baseline)"]:
    print(f"\n== {rule}")
    print(run(rule).groupby("video")[["false_alarm", "recall"]].mean().round(2).to_string())

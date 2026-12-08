#!/usr/bin/env python3
"""Within-iCOPEvid supervised baseline: ResNet-18 linear probe, leave-one-infant-out over 49 infants.

Uses the face crops cached by tools/icope_eval.py (runs/pl_cache/icope_face_*.npz) - run that first.
For each infant, a logistic regression on frozen ResNet-18 features is trained on the frames of the
other 48 infants and scores the held-out infant's videos (mean over frames). Answers: with many infants
from the SAME setting, does a supervised model beat the zero-shot models (compare metrics_zero_shot.csv)?

    python tools/icope_loso.py configs/robustness_cascade.yaml
"""

from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main() -> int:
    import torch
    import torchvision as tv
    import cnn_loso as C
    from bench.config import load_config

    cfg = load_config(sys.argv[1])
    runs = Path(cfg["_path"]).parent / cfg.get("output_dir", "../runs")
    files = sorted((runs / "pl_cache").glob("icope_face_*.npz"))
    if not files:
        print("no cached iCOPEvid crops - run tools/icope_eval.py first")
        return 1
    X, vid, subj, lab = [], [], [], []
    for i, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        if len(z["X"]) == 0:
            continue
        folder = f.stem.split("_")[2].lower()            # icope_face_<Pain|Nopain>_<stem>
        y = 0 if re.search(r"no[ _-]?pain|non[ _-]?pain", folder) else 1
        m = re.search(r"(S\d+)", f.stem, re.I)
        X.append(z["X"])
        vid += [i] * len(z["X"])
        subj += [m.group(1).upper() if m else f.stem] * len(z["X"])
        lab += [y] * len(z["X"])
    X = np.concatenate(X)
    vid, subj, lab = np.array(vid), np.array(subj), np.array(lab)
    print(f"{len(X)} frames, {len(set(vid.tolist()))} videos, {len(set(subj.tolist()))} infants")
    F = C.features(torch, C.build_backbone(torch, tv), X)
    pv = {}
    for k, u in enumerate(sorted(set(subj.tolist()))):
        tr, te = subj != u, subj == u
        p, _ = C.train_linear(torch, F[tr], lab[tr].astype(np.float32), F[te])
        for v in np.unique(vid[te]):
            pv[int(v)] = float(p[vid[te] == v].mean())
    vids = sorted(pv)
    y = np.array([lab[vid == v][0] for v in vids])
    s = np.array([pv[v] for v in vids])
    su = np.array([subj[vid == v][0] for v in vids])
    within = [C.auc(y[su == u], s[su == u]) for u in np.unique(su) if len(set(y[su == u])) == 2]
    a_all, a_in = C.auc(y, s), float(np.mean(within))
    print(f"ResNet-18 linear probe, leave-one-infant-out on iCOPEvid: AUC all {a_all:.3f}, "
          f"within infant {a_in:.3f} ({len(within)} infants)")
    out = runs / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_icope_loso")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "videos", "infants", "auc_all", "auc_within_infant"])
        w.writerow(["resnet18_linear_loso", len(vids), len(set(su.tolist())), round(a_all, 4), round(a_in, 4)])
    print(f"Results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

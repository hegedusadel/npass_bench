#!/usr/bin/env python3
"""Supervised CNN baseline (ResNet-18) with leave-one-subject-out evaluation.

The CNN is the one method of the comparison that has to be *trained* on our own data. With only
five annotated infants, the only honest evaluation is leave-one-subject-out (LOSO): for every
infant, a model is trained on the face crops of the other infants and tested on the held-out
infant, so no infant is ever seen in training and test at the same time.

Two variants, both starting from an ImageNet-pretrained ResNet-18 (He et al., 2016):
  linear    the network is frozen; a logistic-regression head is trained on its 512-d features
            (a "linear probe" - the least data-hungry way to adapt a CNN)
  finetune  the last residual stage (layer4) and a new head are fine-tuned with augmentation
            (random 90-degree rotations and flips - infants lie in any orientation in the top
            view -, random resized crops, colour jitter) and class-balanced loss

Data: exactly the clips, frames and manual face boxes of the calibration runs (same config file),
so the results go into the same comparison. Frame probabilities are averaged per clip.

    python tools/cnn_loso.py configs/calibration.yaml --smoke     # 2-3 min check
    python tools/cnn_loso.py configs/calibration.yaml             # full run, ~1 h on a laptop CPU

Writes <output_dir>/<timestamp>_cnn/: scores.csv and summary.csv in the format of calibrate.py,
folds.csv (per-fold training log) and config.yaml. The crop cache (faces!) stays in runs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIELDS = [
    "config_id", "run_name", "method", "segment_id", "subject", "label", "split",
    "clip_idx", "t_start", "t_end", "n_frames", "n_roi", "p_pain", "p_na",
    "method_label", "time_roi_s", "time_method_s", "extra",
]


# --------------------------------------------------------------------------- pure helpers (tested)
def loso_folds(subjects: np.ndarray, labels: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """One fold per subject: (held_out, train_idx, test_idx). A fold is kept only if its training
    part contains both classes."""
    folds = []
    for s in sorted(set(subjects.tolist())):
        test = np.where(subjects == s)[0]
        train = np.where(subjects != s)[0]
        if len(set(labels[train].tolist())) == 2 and len(test):
            folds.append((s, train, test))
    return folds


def clip_scores(frame_prob: np.ndarray, clip_key: np.ndarray) -> dict:
    """Mean frame probability per clip key."""
    out: dict = {}
    for k in np.unique(clip_key):
        out[k] = float(np.mean(frame_prob[clip_key == k]))
    return out


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y), np.asarray(s, float)
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):          # average ranks for ties
        idx = s == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------- data
def collect_crops(cfg_path: str, pad: float, size: int, limit_clips: int | None, cache: Path):
    """Face crops of every frame of every pain/calm clip, resized to size x size (RGB uint8)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        print(f"crops from cache {cache} ({len(z['X'])} frames)")
        return z["X"], z["meta"].tolist()
    import cv2
    from bench.config import load_config
    from bench.data import iter_clips, load_segments
    from bench.roi import crop, make_roi_provider

    cfg = load_config(cfg_path)
    cfg_dir = Path(cfg["_path"]).parent
    video_root = cfg.get("video_root")
    segments = load_segments((cfg_dir / cfg["segments"]).resolve(),
                             (cfg_dir / video_root) if video_root else None, split=cfg.get("split", "calib"))
    roi_cfg = dict(cfg.get("roi", {}) or {"provider": "manual"})
    kind = roi_cfg.pop("provider", "manual")
    if "bundle_dir" in roi_cfg:
        roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
    roi = make_roi_provider(kind, **roi_cfg)
    samp = cfg.get("sampling", {}) or {}
    X, meta = [], []
    for seg in segments:
        if seg.label not in ("pain", "calm"):
            continue
        print(f"  [{seg.segment_id}] {seg.label}")
        for clip in iter_clips(seg, samp.get("clip_len_s", 4.0), samp.get("fps", 2.0), samp.get("max_side", 960)):
            if limit_clips is not None and clip.index >= limit_clips:
                break
            regions = roi.regions(clip)
            n = 0
            for frame, region in zip(clip.frames, regions):
                if region is None:
                    continue
                c = crop(frame, region.box(pad))
                if c is None:
                    continue
                X.append(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA))
                n += 1
                meta.append({"segment_id": seg.segment_id, "subject": seg.subject, "label": seg.label,
                             "split": seg.split, "clip_idx": clip.index, "t_start": round(clip.t_start, 2),
                             "t_end": round(clip.t_end, 2), "n_frames": len(clip.frames)})
    X = np.stack(X).astype(np.uint8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, meta=np.array(meta, dtype=object))
    print(f"{len(X)} frames collected, cached in {cache}")
    return X, meta


# --------------------------------------------------------------------------- models
def build_backbone(torch, tv):
    m = tv.models.resnet18(weights=tv.models.ResNet18_Weights.IMAGENET1K_V1)
    return m


def to_tensor(torch, X: np.ndarray):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    return (t - mean) / std


def features(torch, net, X: np.ndarray, batch: int = 64) -> np.ndarray:
    body = torch.nn.Sequential(*list(net.children())[:-1]).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            f = body(to_tensor(torch, X[i:i + batch])).flatten(1)
            out.append(f.numpy())
    return np.concatenate(out)


def train_linear(torch, F_tr, y_tr, F_te, weight_decay=1e-3, epochs=300):
    """Logistic regression on standardised features, class-balanced, full-batch Adam."""
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-6
    a = torch.tensor((F_tr - mu) / sd, dtype=torch.float32)
    b = torch.tensor(y_tr, dtype=torch.float32)
    head = torch.nn.Linear(a.shape[1], 1)
    pos = float(b.sum()); neg = float(len(b) - pos)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0)))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(a).squeeze(1), b)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = torch.sigmoid(head(torch.tensor((F_te - mu) / sd, dtype=torch.float32)).squeeze(1)).numpy()
    return p, float(loss.item())


def augment(torch, x):
    """x: (B,3,H,W) normalised. Random 90-degree rotation, flip, resized crop, brightness/contrast."""
    B, _, H, W = x.shape
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, dims=(2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=(3,))
    s = float(torch.empty(1).uniform_(0.75, 1.0))
    h, w = int(H * s), int(W * s)
    i, j = int(torch.randint(0, H - h + 1, (1,))), int(torch.randint(0, W - w + 1, (1,)))
    x = torch.nn.functional.interpolate(x[:, :, i:i + h, j:j + w], size=(H, W), mode="bilinear", align_corners=False)
    gain = torch.empty(B, 1, 1, 1).uniform_(0.8, 1.2)
    bias = torch.empty(B, 1, 1, 1).uniform_(-0.2, 0.2)
    return x * gain + bias


def train_finetune(torch, tv, X_tr, y_tr, X_te, epochs=6, batch=32, seed=0, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build_backbone(torch, tv)
    net.fc = torch.nn.Linear(net.fc.in_features, 1)
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith("layer4") or name.startswith("fc")
    opt = torch.optim.AdamW([
        {"params": net.layer4.parameters(), "lr": 3e-4},
        {"params": net.fc.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    pos = float(y_tr.sum()); neg = float(len(y_tr) - pos)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0)))
    y = torch.tensor(y_tr, dtype=torch.float32)
    for ep in range(epochs):
        net.train()
        for m in net.modules():          # frozen stages keep their ImageNet BatchNorm statistics
            if isinstance(m, torch.nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
        perm = np.random.permutation(len(X_tr))
        total, t0 = 0.0, time.perf_counter()
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x = augment(torch, to_tensor(torch, X_tr[idx]))
            opt.zero_grad()
            loss = loss_fn(net(x).squeeze(1), y[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        log(f"      epoch {ep + 1}/{epochs}  loss {total / len(perm):.3f}  ({time.perf_counter() - t0:.0f} s)")
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_te), 64):
            out.append(torch.sigmoid(net(to_tensor(torch, X_te[i:i + 64])).squeeze(1)).numpy())
    return np.concatenate(out), total / len(perm)


# --------------------------------------------------------------------------- main
def learning_curve(torch, tv, X, subjects, labels, keys, out_dir):
    """Linear probe trained on every combination of k of the other infants, tested on the held-out
    infant (clip-level AUC within that infant). Only held-out infants with both classes are scored."""
    from itertools import combinations

    net = build_backbone(torch, tv)
    F = features(torch, net, X)
    subs = sorted(set(subjects.tolist()))
    rows = []
    for held in subs:
        te = np.where(subjects == held)[0]
        if len(set(labels[te].tolist())) < 2:
            continue
        others = [s for s in subs if s != held]
        for k in range(1, len(others) + 1):
            for combo in combinations(others, k):
                tr = np.where(np.isin(subjects, combo))[0]
                if len(set(labels[tr].tolist())) < 2:
                    continue          # a training set needs both classes
                p, _ = train_linear(torch, F[tr], labels[tr], F[te])
                cs = clip_scores(p, keys[te])
                ck = np.array(list(cs.keys()))
                cy = np.array([labels[te][keys[te] == c][0] for c in ck])
                rows.append({"held_out": held, "k_infants": k, "train_infants": "+".join(combo),
                             "train_frames": len(tr), "clip_auc": round(auc(cy, np.array(list(cs.values()))), 4)})
    with open(out_dir / "learning_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nlearning curve (linear probe, clip AUC within the held-out infant, mean over combinations):")
    for k in sorted({r["k_infants"] for r in rows}):
        v = [r["clip_auc"] for r in rows if r["k_infants"] == k and not np.isnan(r["clip_auc"])]
        print(f"  {k} training infant(s): mean AUC {np.mean(v):.3f}  min {np.min(v):.3f}  (n={len(v)})")
    print(f"\nResults: {out_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="experiment YAML whose segments / sampling / ROI are used (e.g. configs/calibration.yaml)")
    ap.add_argument("--pad", type=float, default=0.45, help="face box padding (as pad_ratio)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--mode", choices=["both", "linear", "finetune"], default="both")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--smoke", action="store_true", help="2 clips per segment, 1 epoch: checks that everything runs")
    ap.add_argument("--learning-curve", action="store_true",
                    help="linear probe trained on 1, 2, ... of the other infants (every combination); "
                         "writes learning_curve.csv - shows how the result depends on the number of infants")
    args = ap.parse_args(argv)

    import torch
    import torchvision as tv
    if args.threads:
        torch.set_num_threads(args.threads)

    from bench.config import load_config
    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    runs_dir = cfg_dir / cfg.get("output_dir", "runs")
    roi_kind = str((cfg.get("roi", {}) or {}).get("provider", "manual")).lower()
    tag = "smoke" if args.smoke else f"pad{args.pad}_s{args.size}"
    if roi_kind != "manual" and not args.smoke:
        tag = f"{roi_kind}_{tag}"          # separate crop cache per face localisation
    X, meta = collect_crops(args.config, args.pad, args.size, 2 if args.smoke else None,
                            runs_dir / f"cnn_crops_{tag}.npz")
    epochs = 1 if args.smoke else args.epochs
    subjects = np.array([m["subject"] for m in meta])
    labels = np.array([1 if m["label"] == "pain" else 0 for m in meta])
    keys = np.array([f'{m["segment_id"]}#{m["clip_idx"]}' for m in meta])
    folds = loso_folds(subjects, labels)
    print(f"{len(X)} frames, {len(set(keys))} clips, folds: {[f[0] for f in folds]}")

    out_dir = runs_dir / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_cnn_lc" if args.learning_curve else "_cnn"))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_path"], out_dir / "config.yaml")
    modes = ["linear", "finetune"] if args.mode == "both" else [args.mode]
    if args.learning_curve:
        return learning_curve(torch, tv, X, subjects, labels, keys, out_dir)

    net = build_backbone(torch, tv)
    t0 = time.perf_counter()
    F = features(torch, net, X) if "linear" in modes else None
    t_feat = (time.perf_counter() - t0) / max(1, len(X))
    if F is not None:
        print(f"ResNet-18 features: {F.shape}, {t_feat * 1000:.1f} ms/frame")

    frame_prob = {m: np.full(len(X), np.nan) for m in modes}
    fold_log = []
    for s, tr, te in folds:
        print(f"  fold: test={s}  train={len(tr)} frames ({int(labels[tr].sum())} pain)  test={len(te)} frames")
        if "linear" in modes:
            t1 = time.perf_counter()
            p, loss = train_linear(torch, F[tr], labels[tr], F[te])
            frame_prob["linear"][te] = p
            fold_log.append({"mode": "linear", "held_out": s, "train_frames": len(tr), "test_frames": len(te),
                             "final_loss": round(loss, 4), "train_s": round(time.perf_counter() - t1, 1),
                             "frame_auc": round(auc(labels[te], p), 4)})
        if "finetune" in modes:
            t1 = time.perf_counter()
            p, loss = train_finetune(torch, tv, X[tr], labels[tr], X[te], epochs=epochs)
            frame_prob["finetune"][te] = p
            fold_log.append({"mode": "finetune", "held_out": s, "train_frames": len(tr), "test_frames": len(te),
                             "final_loss": round(loss, 4), "train_s": round(time.perf_counter() - t1, 1),
                             "frame_auc": round(auc(labels[te], p), 4)})
        print("    " + "  ".join(f'{r["mode"]}: frame AUC {r["frame_auc"]}' for r in fold_log if r["held_out"] == s))

    with open(out_dir / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_log[0].keys()))
        w.writeheader()
        w.writerows(fold_log)

    # one row per clip, in the format of calibrate.py
    first = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    n_roi = {k: int((keys == k).sum()) for k in first}
    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for mode in modes:
            cs = clip_scores(frame_prob[mode], keys)
            cid = f"cnn_resnet18|mode={mode}|pad_ratio={args.pad}" + (f"|roi={roi_kind}" if roi_kind != "manual" else "")
            for k, i in first.items():
                m = meta[i]
                w.writerow({"config_id": cid, "run_name": f"cnn_{mode}", "method": "cnn", **m,
                            "n_roi": n_roi[k], "p_pain": cs[k], "p_na": None, "method_label": None,
                            "time_roi_s": 0.0, "time_method_s": round(t_feat * n_roi[k], 4),
                            "extra": json.dumps({"evaluation": "leave-one-subject-out"})})

    import pandas as pd
    scores = pd.read_csv(out_dir / "scores.csv")
    try:
        from bench.analysis import summarize
        summary = summarize(scores)
        summary.to_csv(out_dir / "summary.csv", index=False)
    except Exception as e:  # summary is a convenience; scores.csv is what matters
        print(f"(summary skipped: {e})")
    y = (scores.label == "pain").astype(int).values
    for mode in modes:
        g = scores[scores.config_id.str.contains(f"mode={mode}")]
        yy = (g.label == "pain").astype(int).values
        per = {s: round(auc((x.label == "pain").astype(int).values, x.p_pain.values), 3)
               for s, x in g.groupby("subject") if x.label.nunique() == 2}
        print(f"{mode:9s} clip AUC (LOSO) {auc(yy, g.p_pain.values):.3f}   per infant {per}")
    print(f"\nResults: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""External validation on iCOPEvid (Brahnam et al.) - runs locally, the videos never leave the computer.

Two experiments, both WITHOUT retuning anything on iCOPEvid:

  A  zero-shot transfer: the frozen best configurations of this thesis (CLIP ViT-B/32 and SigLIP 2,
     "simple" prompts, cascade face localisation, crop p=0.45) score every iCOPEvid video
     (all frames at 2 fps, mean and top-25 % aggregation). Reported: AUC over all videos, mean AUC
     within the infants, and for each non-pain stimulus (Rest, Friction, Move, ...) how often the
     pain video of the same infant was ranked above it.
  B  cross-dataset CNN: the ResNet-18 (linear probe and layer4 fine-tuning, same recipe as
     tools/cnn_loso.py) is trained on ALL iCOPEvid frames with their human labels (49 infants)
     and tested on the hand-labelled NICU calibration clips of this thesis (manual and cascade
     crops) - i.e. more infants with real labels, tested on our own data.

    python tools/icope_eval.py configs/robustness_cascade.yaml --icope ..\\iCOPEvid --smoke
    python tools/icope_eval.py configs/robustness_cascade.yaml --icope ..\\iCOPEvid

Folder layout: <icope>/Pain/S001_Pain_1_[0]_20s.mp4, <icope>/Nopain/S001_Rest_1_[0]_20s.mp4, ...
Outputs in runs/<ts>_icope/: videos.csv, metrics_zero_shot.csv, per_stimulus.csv, cnn_cross.csv.
Crops are cached in runs/pl_cache/icope_*.npz (faces - local only, never upload).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def parse_name(path: Path) -> dict:
    """S001_Friction_1_[0]_20s.mp4 -> subject S001, stimulus Friction; label from the folder."""
    m = re.match(r"(s\d+)_([a-z]+)", path.name, re.I)
    subj = m.group(1).upper() if m else path.stem
    stim = m.group(2).capitalize() if m else "Other"
    folder = path.parent.name.lower()
    label = 0 if re.search(r"no[ _-]?pain|non[ _-]?pain", folder) else (1 if "pain" in folder else None)
    return {"subject": subj, "stimulus": stim, "label": label}


def topk_mean(v: np.ndarray, frac: float = 0.25) -> float:
    if len(v) == 0:
        return float("nan")
    k = max(1, int(round(len(v) * frac)))
    return float(np.sort(v)[-k:].mean())


def face_only_crops(frames, dets, pad: float, size: int, min_score: float = 0.5, search: int = 320):
    """Face detectors (all four orientations) on the whole frame - iCOPEvid videos are close-ups, for
    which the top-view infant detector of the cascade is not needed. Median face box per 4-s window
    (8 frames), as in the cascade; a window with fewer than 2 detections is skipped."""
    import cv2
    from bench.face_detect import detect_all_rotations
    from bench.roi import crop, expand_box

    out = []
    for w0 in range(0, len(frames), 8):
        win = frames[w0:w0 + 8]
        boxes = []
        for f in win:
            H, W = f.shape[:2]
            sc = max(1.0, search / min(H, W)) if min(H, W) < search else search / min(H, W)
            img = cv2.resize(f, (round(W * sc), round(H * sc)))
            best = None
            for d in dets:
                for x, y, bw, bh, score in detect_all_rotations(d, img):
                    if score >= min_score and (best is None or score > best[3]):
                        best = ((x + bw / 2) / sc, (y + bh / 2) / sc, max(bw, bh) / sc, score)
            if best:
                boxes.append(best)
        if len(boxes) < 2:
            continue
        cx, cy, side = (float(np.median([b[i] for b in boxes])) for i in range(3))
        for f in win:
            H, W = f.shape[:2]
            c = crop(f, expand_box((cx - side / 2, cy - side / 2, side, side), pad, W, H))
            if c is not None:
                out.append(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(out).astype(np.uint8) if out else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="config with the cascade ROI (configs/robustness_cascade.yaml)")
    ap.add_argument("--icope", required=True, help="iCOPEvid folder with Pain/ and Nopain/")
    ap.add_argument("--manual-config", default="configs/calibration.yaml")
    ap.add_argument("--pad", type=float, default=0.45)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--localiser", choices=["face", "cascade"], default="face",
                    help="face: face detectors on the whole frame (default, iCOPEvid is close-up); "
                         "cascade: the top-view cascade of the thesis")
    ap.add_argument("--whole-frame-fallback", action="store_true",
                    help="use the whole frame when no face is found (default: frame skipped)")
    ap.add_argument("--smoke", action="store_true", help="6 videos, 1 epoch")
    args = ap.parse_args(argv)

    import torch
    import torchvision as tv
    import cnn_loso as C
    import pseudo_label as P
    from bench.config import load_config
    from bench.roi import make_roi_provider

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    runs = cfg_dir / cfg.get("output_dir", "../runs")
    vids = sorted(p for p in Path(args.icope).rglob("*") if p.suffix.lower() in P.VIDEO_EXT)
    info = {v: parse_name(v) for v in vids}
    vids = [v for v in vids if info[v]["label"] is not None]
    if args.smoke:
        pain = [v for v in vids if info[v]["label"] == 1][:3]
        nop = [v for v in vids if info[v]["label"] == 0][:3]
        vids = pain + nop
    print(f"{len(vids)} videos ({sum(info[v]['label'] for v in vids)} pain), "
          f"{len({info[v]['subject'] for v in vids})} infants")

    # ---- crops (cascade) + teacher scores, cached per video
    cdir = runs / "pl_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    roi = None
    args.stride, args.max_windows = 4.0, 5          # 5 windows x 8 frames = every frame at 2 fps over 20 s
    Xs, rows, frame_owner = [], [], []
    for i, v in enumerate(vids):
        cache = cdir / f"icope_{args.localiser}_{v.parent.name}_{v.stem}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            Xv, T = z["X"], {k: z[k] for k in P.TEACHERS}
        else:
            if args.localiser == "face":
                import cv2
                if roi is None:
                    from bench.face_detect import DETECTORS
                    roi = [DETECTORS["mediapipe"](0.4), DETECTORS["yunet"](0.5)]
                frames, _ = P.read_window(cv2.VideoCapture(str(v)), 0.0, 40, 0.5)
                Xv = face_only_crops(frames, roi, args.pad, args.size)
                print(f"  {v.name}: {0 if Xv is None else len(Xv)}/{len(frames)} frames with a face window")
            else:
                if roi is None:
                    rc = dict(cfg.get("roi", {}) or {})
                    rc.pop("provider", None)
                    rc["bundle_dir"] = (cfg_dir / rc["bundle_dir"]).resolve()
                    roi = make_roi_provider("cascade", **rc)
                Xv, _ = P.collect_video(roi, v, info[v]["subject"], args)
            if Xv is None and args.whole_frame_fallback:
                import cv2
                frames, _ = P.read_window(cv2.VideoCapture(str(v)), 0.0, 40, 0.5)
                Xv = np.stack([cv2.resize(f, (args.size, args.size)) for f in frames]) if frames else None
            if Xv is None:
                Xv = np.zeros((0, args.size, args.size, 3), np.uint8)
                T = {k: np.zeros(0) for k in P.TEACHERS}
            else:
                T = P.teacher_scores(Xv)
            np.savez_compressed(cache, X=Xv, **T)
        r = {"video": v.name, **info[v], "n_frames": len(Xv)}
        for k in P.TEACHERS:
            r[f"{k}_mean"] = float(np.mean(T[k])) if len(Xv) else float("nan")
            r[f"{k}_top25"] = topk_mean(np.asarray(T[k]))
        rows.append(r)
        Xs.append(Xv)
        frame_owner += [len(rows) - 1] * len(Xv)
        print(f"  [{i + 1}/{len(vids)}] {v.name}: {len(Xv)} face crops")

    out = runs / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_icope")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- A: zero-shot metrics
    ok = [r for r in rows if r["n_frames"] > 0]
    y = np.array([r["label"] for r in ok])
    subj = np.array([r["subject"] for r in ok])
    metr, stim_rows = [], []
    print(f"\nA  zero-shot transfer ({len(ok)}/{len(rows)} videos with a face):")
    for k in P.TEACHERS:
        for agg in ("mean", "top25"):
            s = np.array([r[f"{k}_{agg}"] for r in ok])
            within = [C.auc(y[subj == u], s[subj == u]) for u in np.unique(subj) if len(set(y[subj == u])) == 2]
            m = {"model": k, "aggregation": agg, "videos": len(ok), "coverage": round(len(ok) / len(rows), 3),
                 "auc_all": round(C.auc(y, s), 4), "auc_within_infant": round(float(np.nanmean(within)), 4),
                 "infants_with_both": len(within)}
            metr.append(m)
            print(f"   {k:8s} {agg:6s} AUC all {m['auc_all']:.3f}  within infant {m['auc_within_infant']:.3f}")
            # pain video vs each non-pain stimulus of the same infant: share ranked higher
            for st in sorted({r["stimulus"] for r in ok if r["label"] == 0}):
                wins, n = 0.0, 0
                for u in np.unique(subj):
                    pi = [i for i in range(len(ok)) if subj[i] == u and y[i] == 1]
                    ni = [i for i in range(len(ok)) if subj[i] == u and y[i] == 0 and ok[i]["stimulus"] == st]
                    for a in pi:
                        for b in ni:
                            wins += 1.0 if s[a] > s[b] else (0.5 if s[a] == s[b] else 0.0)
                            n += 1
                if n:
                    stim_rows.append({"model": k, "aggregation": agg, "stimulus": st, "pairs": n,
                                      "pain_ranked_higher": round(wins / n, 4)})
    for name, data in (("metrics_zero_shot.csv", metr), ("per_stimulus.csv", stim_rows)):
        if not data:
            continue
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    # ---- B: CNN trained on iCOPEvid (human labels), tested on the NICU clips
    X = np.concatenate([x for x in Xs if len(x)])
    yf = np.array([rows[o]["label"] for o in frame_owner], dtype=np.float32)
    print(f"\nB  CNN trained on {len(X)} iCOPEvid frames ({int(yf.sum())} pain) from "
          f"{len({rows[o]['subject'] for o in frame_owner})} infants, tested on the NICU clips")
    tests = {}
    for name, cpath in (("cascade", args.config), ("manual", args.manual_config)):
        tcfg = load_config(cpath)
        kind = str((tcfg.get("roi", {}) or {}).get("provider", "manual")).lower()
        tag = f"pad{args.pad}_s{args.size}" if kind == "manual" else f"{kind}_pad{args.pad}_s{args.size}"
        tdir = Path(tcfg["_path"]).parent / tcfg.get("output_dir", "runs")
        tests[name] = C.collect_crops(cpath, args.pad, args.size, 2 if args.smoke else None,
                                      tdir / (f"cnn_crops_smoke_{kind}.npz" if args.smoke else f"cnn_crops_{tag}.npz"))
    net = C.build_backbone(torch, tv)
    F_tr = C.features(torch, net, X)
    res = []
    for mode in ("linear", "finetune"):
        t0 = time.perf_counter()
        Xte = np.concatenate([tests["cascade"][0], tests["manual"][0]])
        if mode == "linear":
            p, loss = C.train_linear(torch, F_tr, yf, C.features(torch, net, Xte))
        else:
            p, loss = C.train_finetune(torch, tv, X, yf, Xte, epochs=1 if args.smoke else args.epochs)
        nc = len(tests["cascade"][0])
        for name, pp in (("cascade", p[:nc]), ("manual", p[nc:])):
            meta = tests[name][1]
            keys = np.array([f'{m["segment_id"]}#{m["clip_idx"]}' for m in meta])
            cs = C.clip_scores(pp, keys)
            first = {}
            for i, kk in enumerate(keys):
                first.setdefault(kk, i)
            per = {}
            for u in sorted({meta[i]["subject"] for i in first.values()}):
                ks = [kk for kk, i in first.items() if meta[i]["subject"] == u]
                yy = np.array([1 if meta[first[kk]]["label"] == "pain" else 0 for kk in ks])
                if len(set(yy)) == 2:
                    per[u] = round(C.auc(yy, np.array([cs[kk] for kk in ks])), 4)
            yall = np.array([1 if meta[i]["label"] == "pain" else 0 for i in first.values()])
            r = {"mode": mode, "test_crops": name, "train_frames": len(X), "final_loss": round(loss, 4),
                 "train_s": round(time.perf_counter() - t0, 1),
                 "auc_all": round(C.auc(yall, np.array([cs[kk] for kk in first])), 4),
                 "auc_per_infant_mean": round(float(np.mean(list(per.values()))), 4), **per}
            res.append(r)
            print(f"   {mode:8s} {name:8s} per-infant {per}  mean {r['auc_per_infant_mean']:.3f}  all {r['auc_all']:.3f}")
    keys_all = sorted({k for r in res for k in r})
    with open(out / "cnn_cross.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys_all)
        w.writeheader()
        w.writerows(res)
    print(f"\nResults: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

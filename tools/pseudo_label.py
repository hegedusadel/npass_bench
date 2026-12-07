#!/usr/bin/env python3
"""Data-centric CNN: CLIP-annotated training data from the whole videos (supervisor's proposal).

Instead of training the CNN only on the few hand-labelled segments, every available top-view video
is sampled over its whole length, the face is located automatically (cascade), and the frames are
labelled by the zero-shot teachers (CLIP + SigLIP 2, rank fusion). A ResNet-18 is then fine-tuned on
these pseudo-labels and evaluated - leave-one-infant-out - on the HAND-labelled calibration clips
of the held-out infant, i.e. on labels that the teachers never produced.

Three stages, each cached in runs/ (faces stay local - runs/ is excluded from git):
  collect   4-s windows (8 frames at 2 fps) every --stride seconds of every video, cascade face box,
            224x224 crops                                   -> runs/pl_crops.npz
  label     CLIP and SigLIP 2 frame scores ("simple" prompts), fused per window (mean of ranks);
            a window is labelled pain / calm only if it is confident both within its own video
            and over all videos; the uncertain middle is discarded   -> runs/pl_labels.csv
  train     for each infant with hand-labelled pain AND calm clips: fine-tune ResNet-18 (layer4 + head)
            on the pseudo-labelled windows of all OTHER infants, test on its hand-labelled clips
            (cascade and manual crops)                      -> runs/<ts>_cnn_pl/

    python tools/pseudo_label.py configs/robustness_cascade.yaml --smoke   # ~10 min check
    python tools/pseudo_label.py configs/robustness_cascade.yaml           # full run, ~2-3 h

Videos: every *.mp4 / *.mkv / *.avi in --videos-dir (default: the config's video_root). The infant of
a video is taken from segments.csv; other videos get the first part of the file name (before "_")
unless listed in --subjects (a CSV with columns video,subject). Only top-view videos belong there,
and the same infant must always get the same code - otherwise the held-out infant leaks into training.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SIMPLE = {
    "pain": ["a photo of a crying newborn baby in pain", "a newborn baby grimacing in pain"],
    "calm": ["a photo of a calm newborn baby", "a photo of a sleeping newborn baby"],
}
TEACHERS = {"clip": "openai/clip-vit-base-patch32", "siglip2": "google/siglip2-base-patch16-224"}
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".webm", ".ts")


# --------------------------------------------------------------------------- pure helpers (tested)
def pct_rank(x: np.ndarray) -> np.ndarray:
    """Percentile rank in (0, 1]; ties share the mean rank."""
    from scipy.stats import rankdata

    x = np.asarray(x, float)
    return rankdata(x, method="average") / len(x)


def pseudo_labels(score: np.ndarray, video: np.ndarray, pain_q: float, calm_q: float) -> np.ndarray:
    """1 = pain, 0 = calm, -1 = discarded. Pain: in the top pain_q of all windows AND in the top
    half of its own video; calm: in the bottom calm_q of all windows AND in the bottom 60 % of its
    video. Requiring both keeps a calm-only video from contributing 'pain' windows (and vice versa)."""
    g = pct_rank(score)
    w = np.zeros(len(score))
    for v in np.unique(video):
        m = video == v
        w[m] = pct_rank(score[m])
    lab = np.full(len(score), -1)
    lab[(g > 1 - pain_q) & (w > 0.5)] = 1
    lab[(g <= calm_q) & (w <= 0.6)] = 0
    return lab


def subject_of(video_name: str, seg_map: dict, extra: dict) -> str:
    if video_name in extra:
        return extra[video_name]
    if video_name in seg_map:
        return seg_map[video_name]
    return Path(video_name).stem.split("_")[0]


# --------------------------------------------------------------------------- stage 1: collect
def read_window(cap, t0: float, n: int, step: float):
    import cv2

    frames, times = [], []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, (t0 + k * step) * 1000)
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        times.append(t0 + k * step)
    return frames, times


def collect_video(roi, v: Path, subj: str, args):
    """Crops of the sampled 4-s windows of one video: X (n,224,224,3), meta (window = local index)."""
    import cv2
    from bench.data import Clip
    from bench.roi import crop

    cap = cv2.VideoCapture(str(v))
    if not cap.isOpened():
        print(f"  cannot open {v.name} - skipped")
        return None, []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    stride = args.stride if dur > 60 else max(2.0, args.stride / 5)    # short videos (shorts): denser
    starts = np.arange(0, max(0.0, dur - 4.0) + 1e-6, stride)
    if len(starts) > args.max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, args.max_windows).round().astype(int)]
    if args.smoke:
        starts = starts[:: max(1, len(starts) // 4)][:4]
    X, meta, kept, t_start = [], [], 0, time.perf_counter()
    for w, t0 in enumerate(starts):
        frames, times = read_window(cap, float(t0), 8, 0.5)
        if len(frames) < 4:
            continue
        clip = Clip(SimpleNamespace(segment_id=v.stem, subject=subj, roi=None), w, float(t0),
                    float(t0) + 4.0, frames, times, 1.0)
        regions = roi.regions(clip)
        n0 = len(X)
        for k, (f, r) in enumerate(zip(frames, regions)):
            if r is None:
                continue
            c = crop(f, r.box(args.pad))
            if c is None:
                continue
            X.append(cv2.resize(c, (args.size, args.size), interpolation=cv2.INTER_AREA))
            meta.append({"video": v.name, "subject": subj, "window": w, "t": round(times[k], 2)})
        kept += len(X) > n0
    cap.release()
    print(f"  {v.name} ({subj}): {dur / 60:.1f} min, {kept}/{len(starts)} windows with a face "
          f"({time.perf_counter() - t_start:.0f} s)")
    if not X:
        return None, []
    return np.stack(X).astype(np.uint8), meta


# --------------------------------------------------------------------------- stage 2: label
def teacher_scores(X: np.ndarray, device: str = "cpu") -> dict:
    from bench.methods.clip_method import _ClipBackbone, class_probs, flatten_prompts

    texts, owners = flatten_prompts(SIMPLE)
    out = {}
    for name, mid in TEACHERS.items():
        t0 = time.perf_counter()
        bb = _ClipBackbone.get(mid, device)
        ps = []
        for i in range(0, len(X), 256):
            emb = bb._embed_images(list(X[i:i + 256]), 16)
            cp = class_probs(bb.probs(emb, texts), owners)
            ps.append(cp["pain"] / (cp["pain"] + cp["calm"]))
        out[name] = np.concatenate(ps)
        print(f"  teacher {name}: {(time.perf_counter() - t0) / len(X) * 1000:.0f} ms/frame")
    return out


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="config with the cascade ROI (configs/robustness_cascade.yaml)")
    ap.add_argument("--manual-config", default="configs/calibration.yaml",
                    help="config of the manual-box crops for the second test set")
    ap.add_argument("--videos-dir", default=None, help="folder of the top-view videos (default: video_root)")
    ap.add_argument("--extra-videos-dir", action="append", default=[],
                    help="additional folder of TRAINING-ONLY videos (e.g. public videos); repeatable")
    ap.add_argument("--name", default="", help="suffix of the output folder (e.g. own, youtube)")
    ap.add_argument("--subjects", default=None, help="CSV video,subject for videos not in segments.csv")
    ap.add_argument("--stride", type=float, default=10.0, help="seconds between 4-s windows")
    ap.add_argument("--max-windows", type=int, default=200, help="per video")
    ap.add_argument("--pain-q", type=float, default=0.30)
    ap.add_argument("--calm-q", type=float, default=0.40)
    ap.add_argument("--label-mode", choices=["global", "video"], default="global",
                    help="global: confident over all windows AND within the video (default); video: top pain_q "
                         "and bottom calm_q of EACH video, so every infant contributes both labels and the "
                         "label cannot be predicted from the infant's identity")
    ap.add_argument("--pad", type=float, default=0.45)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=6000, help="frames per fold (random subset)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export", action="store_true",
                    help="also write the pseudo-labelled frames as an image folder in the format of the lab's "
                         "ResNet-18 notebook (runs/infant_crying_dataset/: images/crying, images/not_crying, "
                         "metadata.csv) - LOCAL ONLY, never upload it (Colab, Drive) - and stop")
    args = ap.parse_args(argv)

    import torch
    import torchvision as tv
    import cnn_loso as C
    from bench.config import load_config

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    runs = cfg_dir / cfg.get("output_dir", "../runs")
    vdir = Path(args.videos_dir) if args.videos_dir else (cfg_dir / cfg["video_root"])
    videos = sorted(p for p in vdir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    for d in args.extra_videos_dir:
        videos += sorted(p for p in Path(d).iterdir() if p.suffix.lower() in VIDEO_EXT)
    seg_map = {}
    with open((cfg_dir / cfg["segments"]).resolve(), encoding="utf-8") as f:
        for row in csv.DictReader(l for l in f if not l.startswith("#")):
            seg_map[row["video"]] = row["subject"]
    extra = {}
    if args.subjects:
        with open(args.subjects, encoding="utf-8") as f:
            extra = {r["video"]: r["subject"] for r in csv.DictReader(f)}
    subjects = {v.name: subject_of(v.name, seg_map, extra) for v in videos}
    print("videos and infants:")
    for v in videos:
        print(f"  {v.name:30s} -> {subjects[v.name]}")

    tag = "smoke" if args.smoke else f"s{int(args.stride)}_w{args.max_windows}"
    cdir = runs / "pl_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    roi = None
    Xs, meta, Ts = [], [], {k: [] for k in TEACHERS}
    for v in videos:
        cache = cdir / f"{v.stem}_{tag}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            Xv, mv = z["X"], z["meta"].tolist()
            Tv = {k: z[k] for k in TEACHERS}
            print(f"  {v.name}: {len(Xv)} frames from cache")
        else:
            if roi is None:
                from bench.roi import make_roi_provider
                roi_cfg = dict(cfg.get("roi", {}) or {})
                if roi_cfg.pop("provider", None) != "cascade":
                    raise SystemExit("the config must use the cascade ROI (configs/robustness_cascade.yaml)")
                roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
                roi = make_roi_provider("cascade", **roi_cfg)
            Xv, mv = collect_video(roi, v, subjects[v.name], args)
            if Xv is None:
                continue
            Tv = teacher_scores(Xv)
            np.savez_compressed(cache, X=Xv, meta=np.array(mv, dtype=object), **Tv)
        Xs.append(Xv)
        for m in mv:
            m = dict(m)
            m["window"] = f'{m["video"]}#{m["window"]}'
            meta.append(m)
        for k in TEACHERS:
            Ts[k].append(Tv[k])
    X = np.concatenate(Xs)
    T = {k: np.concatenate(Ts[k]) for k in TEACHERS}
    ids = {}
    win = np.array([ids.setdefault(m["window"], len(ids)) for m in meta])
    for m, u in zip(meta, win):
        m["window"] = int(u)
    print(f"{len(X)} frames, {len(ids)} windows, {len(set(m['subject'] for m in meta))} infants/sources")

    # window-level teacher score: rank fusion of the two teachers, averaged over the window's frames
    fused = np.mean([pct_rank(T[k]) for k in TEACHERS], axis=0)
    wins = np.unique(win)
    first = {}
    for i, u in enumerate(win):
        first.setdefault(int(u), i)
    w_score = np.bincount(win, weights=fused)[wins] / np.bincount(win)[wins]
    w_video = np.array([meta[first[int(u)]]["video"] for u in wins])
    if args.label_mode == "video":
        w_lab = np.full(len(w_score), -1)
        for v in np.unique(w_video):
            m = np.where(w_video == v)[0]
            r = pct_rank(w_score[m])
            w_lab[m[r > 1 - args.pain_q]] = 1
            w_lab[m[r <= args.calm_q]] = 0
    else:
        w_lab = pseudo_labels(w_score, w_video, args.pain_q, args.calm_q)
    lab_of = dict(zip(wins.tolist(), w_lab.tolist()))
    y_all = np.array([lab_of[int(u)] for u in win])
    subj_all = np.array([m["subject"] for m in meta])
    print("pseudo-labels per infant (windows pain / calm / discarded):")
    stats = []
    for s in sorted(set(subj_all.tolist())):
        ws = [u for u in wins if meta[first[int(u)]]["subject"] == s]
        l = np.array([lab_of[int(u)] for u in ws])
        stats.append({"subject": s, "windows": len(ws), "pain": int((l == 1).sum()), "calm": int((l == 0).sum()),
                      "discarded": int((l == -1).sum())})
        print(f"  {s}: {len(ws)} windows -> {stats[-1]['pain']} / {stats[-1]['calm']} / {stats[-1]['discarded']}")

    if args.export:
        import cv2
        root = runs / "infant_crying_dataset"
        for c in ("crying", "not_crying"):
            (root / "images" / c).mkdir(parents=True, exist_ok=True)
        rows = []
        for i, m in enumerate(meta):
            if y_all[i] < 0:
                continue
            c = "crying" if y_all[i] == 1 else "not_crying"
            rel = f"images/{c}/{m['subject']}_w{m['window']:05d}_t{m['t']:.1f}.jpg"
            cv2.imwrite(str(root / rel), cv2.cvtColor(X[i], cv2.COLOR_RGB2BGR))
            rows.append({"filepath": rel, "label": c, "subject_id": m["subject"]})
        with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["filepath", "label", "subject_id"])
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} images exported to {root} (faces - keep them on this computer)")
        return 0

    # hand-labelled test sets (crops cached by cnn_loso.py; created here if missing)
    tests = {}
    for name, cpath in (("cascade", args.config), ("manual", args.manual_config)):
        tcfg = load_config(cpath)
        kind = str((tcfg.get("roi", {}) or {}).get("provider", "manual")).lower()
        ttag = f"pad{args.pad}_s{args.size}" if kind == "manual" else f"{kind}_pad{args.pad}_s{args.size}"
        tdir = Path(tcfg["_path"]).parent / tcfg.get("output_dir", "runs")
        tests[name] = C.collect_crops(cpath, args.pad, args.size, 2 if args.smoke else None,
                                      tdir / (f"cnn_crops_smoke_{kind}.npz" if args.smoke else f"cnn_crops_{ttag}.npz"))

    out_dir = runs / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_cnn_pl" + (f"_{args.name}" if args.name else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pseudo_label_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    (out_dir / "settings.json").write_text(json.dumps(vars(args), indent=2))

    eval_subj = sorted({m["subject"] for m in tests["manual"][1]} & {m["subject"] for m in tests["cascade"][1]})
    rng = np.random.default_rng(0)
    rows, fold_log = [], []
    for held in eval_subj:
        te_lab = {n: {m["label"] for m in tests[n][1] if m["subject"] == held} for n in tests}
        if any(len(v) < 2 for v in te_lab.values()):
            continue                                   # needs pain and calm clips (QAA1 has only pain)
        tr = np.where((subj_all != held) & (y_all >= 0))[0]
        if len(tr) > args.max_train:
            tr = np.sort(rng.choice(tr, args.max_train, replace=False))
        if args.smoke:
            tr = tr[:200]
        print(f"fold: test={held}  train={len(tr)} pseudo-labelled frames ({int(y_all[tr].sum())} pain) "
              f"from {sorted(set(subj_all[tr].tolist()))}")
        t1 = time.perf_counter()
        Xte = {n: tests[n][0][[i for i, m in enumerate(tests[n][1]) if m["subject"] == held]] for n in tests}
        # one training run, scored on both test sets
        sizes = {n: len(Xte[n]) for n in tests}
        p, loss = C.train_finetune(torch, tv, X[tr], y_all[tr].astype(np.float32),
                                   np.concatenate([Xte["cascade"], Xte["manual"]]),
                                   epochs=1 if args.smoke else args.epochs)
        parts = {"cascade": p[:sizes["cascade"]], "manual": p[sizes["cascade"]:]}
        for n in tests:
            idx = [i for i, m in enumerate(tests[n][1]) if m["subject"] == held]
            mt = [tests[n][1][i] for i in idx]
            keys = np.array([f'{m["segment_id"]}#{m["clip_idx"]}' for m in mt])
            cs = C.clip_scores(parts[n], keys)
            first = {}
            for i, k in enumerate(keys):
                first.setdefault(k, i)
            for k, i in first.items():
                m = mt[i]
                rows.append({"config_id": f"cnn_resnet18|mode=pseudo_label|roi={n}", "run_name": "cnn_pseudo_label",
                             "method": "cnn", **m, "n_roi": int((keys == k).sum()), "p_pain": cs[k], "p_na": None,
                             "method_label": None, "time_roi_s": 0.0, "time_method_s": 0.0,
                             "extra": json.dumps({"evaluation": "leave-one-subject-out", "labels": "CLIP+SigLIP2 pseudo"})})
            y = np.array([1 if mt[first[k]]["label"] == "pain" else 0 for k in first])
            a = C.auc(y, np.array([cs[k] for k in first]))
            fold_log.append({"held_out": held, "test_crops": n, "train_frames": len(tr), "final_loss": round(loss, 4),
                             "train_s": round(time.perf_counter() - t1, 1), "clip_auc": round(a, 4)})
            print(f"    {n:8s} clip AUC within {held}: {a:.3f}")

    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=C.FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_log[0].keys()))
        w.writeheader()
        w.writerows(fold_log)
    for n in tests:
        v = [r["clip_auc"] for r in fold_log if r["test_crops"] == n]
        print(f"{n:8s} per-infant AUC {[round(x, 3) for x in v]}  mean {np.nanmean(v):.3f}")
    print(f"\nResults: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

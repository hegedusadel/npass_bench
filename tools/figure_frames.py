#!/usr/bin/env python3
"""Example frames for the thesis figures, with the eyes masked by a black bar.

Runs locally only. The images show patients: they are written to runs/figures_masked/ (excluded
from git by .gitignore), are looked at only by the author, and only the chosen, masked images go
into the thesis (with the research group's permission).

For a few clips per segment (default 2) it writes:
  full/   the whole frame: manual face box (white), Önlab pipeline box (orange), cascade box (green)
  face/   the face crop used by the methods (manual box, pad 0.45), eyes masked
  otsu/   the face crop with the Otsu regions of the laboratory module (under-eye: cyan,
          glabella: yellow) and a narrower bar, so the regions stay visible

The eyes are located by DarkPose on the face crop (the same keypoints the Otsu module uses). If both
eyes are not found reliably, NO image is written for that frame - an unmasked face is never saved.
Always check that the bar really covers both eyes before using an image.

    python tools/figure_frames.py configs/robustness_cascade.yaml
    python tools/figure_frames.py configs/robustness_cascade.yaml --per-seg 3
    # pick the most typical clips with the scores of an earlier run (pain: highest, calm: lowest):
    python tools/figure_frames.py configs/robustness_cascade.yaml --scores runs/<run>/scores.csv --match siglip2
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEYE, REYE = 1, 2  # COCO keypoint indices


# --------------------------------------------------------------------------- pure helpers (tested)
def eye_bar(le, re, thick: float = 0.55, ext: float = 0.6) -> Optional[np.ndarray]:
    """Polygon (4x2 int32) of a bar along the eye axis covering both eyes.

    thick: bar height as a fraction of the eye distance; ext: overhang beyond each eye, same unit.
    """
    le, re = np.asarray(le, float), np.asarray(re, float)
    d = float(np.linalg.norm(re - le))
    if d < 4:
        return None
    u = (re - le) / d
    n = np.array([-u[1], u[0]])
    a, b = le - u * ext * d, re + u * ext * d
    h = n * thick * d / 2
    return np.round(np.stack([a - h, b - h, b + h, a + h])).astype(np.int32)


def eyes_ok(kp, sc, img_w: int, min_conf: float = 0.3) -> bool:
    """Both eyes confident and at a plausible distance for a face crop."""
    if kp is None or sc is None:
        return False
    if float(sc[LEYE]) < min_conf or float(sc[REYE]) < min_conf:
        return False
    d = float(np.linalg.norm(np.asarray(kp[LEYE][:2], float) - np.asarray(kp[REYE][:2], float)))
    return 0.08 * img_w <= d <= 0.7 * img_w


def pick_clips(rows: list[dict], label: str, n: int) -> list[int]:
    """Clip indices of one segment: highest p_pain for pain segments, lowest for calm ones."""
    rows = [r for r in rows if r.get("p_pain") not in ("", "nan", None)]
    rows.sort(key=lambda r: float(r["p_pain"]), reverse=(label == "pain"))
    out = []
    for r in rows:
        i = int(r["clip_idx"])
        if i not in out:
            out.append(i)
        if len(out) == n:
            break
    return out


def even_clips(duration_s: float, clip_len_s: float, n: int) -> list[int]:
    total = max(1, int(duration_s // clip_len_s))
    if n >= total:
        return list(range(total))
    return sorted({int((k + 0.5) * total / n) for k in range(n)})


# --------------------------------------------------------------------------- drawing
def draw_box(img, box, colour, t=3):
    if box is None:
        return
    x, y, w, h = (int(round(v)) for v in box)
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, t)


def masked(img_bgr, kp, thick, ext):
    out = img_bgr.copy()
    poly = eye_bar(kp[LEYE][:2], kp[REYE][:2], thick, ext)
    if poly is None:
        return None
    cv2.fillPoly(out, [poly], (0, 0, 0))
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="a config with roi provider cascade (e.g. configs/robustness_cascade.yaml)")
    ap.add_argument("--per-seg", type=int, default=2, help="clips per segment (default 2)")
    ap.add_argument("--scores", default=None, help="scores.csv of an earlier run to pick typical clips")
    ap.add_argument("--match", default=None, help="substring of the config_id to use from --scores")
    ap.add_argument("--otsu-dir", default="../OTSU_alap")
    ap.add_argument("--pad", type=float, default=0.45, help="padding of the face crop (as in the main results)")
    ap.add_argument("--no-boxes", action="store_true", help="skip the Önlab/cascade boxes (no bundle needed)")
    args = ap.parse_args()

    from bench.config import load_config
    from bench.data import iter_clips, load_segments
    from bench.roi import crop, expand_box, make_roi_provider

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    video_root = cfg.get("video_root")
    segments = load_segments((cfg_dir / cfg["segments"]).resolve(),
                             (cfg_dir / video_root) if video_root else None, split=cfg.get("split", "calib"))
    samp = cfg.get("sampling", {}) or {}
    clip_len = float(samp.get("clip_len_s", 4.0))

    # DarkPose + the laboratory Otsu module (eyes and Otsu regions on the face crop)
    otsu_dir = Path(args.otsu_dir)
    if not otsu_dir.is_absolute():
        otsu_dir = (ROOT / otsu_dir).resolve()
    sys.path.insert(0, str(otsu_dir))
    import torch
    from otsu_expression import assess_expression  # noqa: E402
    from pose_estimator import PoseEstimator  # noqa: E402

    pose = PoseEstimator(device=torch.device("cpu"))

    # Önlab pipeline box and cascade box (optional)
    casc = None
    if not args.no_boxes:
        roi_cfg = dict(cfg.get("roi", {}) or {})
        if roi_cfg.pop("provider", None) == "cascade":
            roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
            casc = make_roi_provider("cascade", **roi_cfg)
        else:
            print("config has no cascade ROI - only the manual box is drawn")

    picks: dict[str, list[int]] = {}
    if args.scores:
        with open(args.scores, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = sorted({r["config_id"] for r in rows if not args.match or args.match in r["config_id"]})
        if not ids:
            print(f"no config_id contains {args.match!r} in {args.scores}")
            return 1
        print(f"picking clips by scores of: {ids[0]}")
        rows = [r for r in rows if r["config_id"] == ids[0]]
        for seg in segments:
            picks[seg.segment_id] = pick_clips([r for r in rows if r["segment_id"] == seg.segment_id],
                                               seg.label, args.per_seg)

    out = cfg_dir / cfg.get("output_dir", "../runs") / "figures_masked"
    for sub in ("full", "face", "otsu"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    log = []
    for seg in segments:
        if seg.label not in ("pain", "calm") or not seg.video.exists():
            continue
        want = picks.get(seg.segment_id) or even_clips(seg.duration_s, clip_len, args.per_seg)
        print(f"[{seg.segment_id}] {seg.label}: clips {want}")
        for clip in iter_clips(seg, clip_len, samp.get("fps", 2.0), samp.get("max_side", 960)):
            if clip.index > max(want):
                break
            if clip.index not in want:
                continue
            mid = len(clip.frames) // 2
            frame = clip.frames[mid]                       # RGB
            H, W = frame.shape[:2]
            man = clip.segment.roi
            if man is None:
                continue
            man = tuple(int(round(v * clip.scale)) for v in man)
            box = expand_box(man, args.pad, W, H)
            face = crop(frame, box)
            if face is None:
                continue
            s = max(1.0, 384 / min(face.shape[:2]))
            face_up = cv2.resize(face, (round(face.shape[1] * s), round(face.shape[0] * s)),
                                 interpolation=cv2.INTER_CUBIC)
            kp, sc = pose.infer_rgb(face_up)
            name = f"{seg.segment_id}_t{clip.t_start + mid / samp.get('fps', 2.0):.0f}s"
            rec = {"file": name, "segment": seg.segment_id, "label": seg.label, "clip_idx": clip.index,
                   "eyes_found": eyes_ok(kp, sc, face_up.shape[1])}
            if not rec["eyes_found"]:
                print(f"   {name}: eyes not found reliably - skipped (nothing saved)")
                log.append(rec)
                continue
            face_bgr = cv2.cvtColor(face_up, cv2.COLOR_RGB2BGR)

            # face crop, eyes masked
            cv2.imwrite(str(out / "face" / f"{name}.png"), masked(face_bgr, kp, 0.55, 0.6))

            # Otsu regions + narrow bar
            res = assess_expression(face_bgr, kp, sc, conf_threshold=0.2)
            o = face_bgr.copy()
            for region, quad in (res.corners or {}).items():
                colour = (0, 220, 255) if region == "glabella" else (255, 220, 0)
                cv2.polylines(o, [np.round(np.asarray(quad)).astype(np.int32).reshape(-1, 1, 2)], True, colour, 2)
            o = masked(o, kp, 0.32, 0.45)
            cv2.imwrite(str(out / "otsu" / f"{name}.png"), o)
            rec["cry_score"] = "" if res.cry_score is None or math.isnan(res.cry_score) else round(float(res.cry_score), 3)
            rec["otsu_reason"] = res.reason

            # full frame: eyes mapped back from the crop, boxes
            kp_full = np.asarray(kp, float).copy()
            kp_full[:, 0] = kp_full[:, 0] / s + box[0]
            kp_full[:, 1] = kp_full[:, 1] / s + box[1]
            full = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            t = max(2, round(max(H, W) / 400))
            draw_box(full, man, (255, 255, 255), t)
            if casc is not None:
                try:
                    dets = casc._detect(frame, casc.session, casc.inp, casc.outs, conf_threshold=casc.det_conf)
                    if dets:
                        baby = tuple(int(v) for v in max(dets, key=lambda d: d["score"])["bbox"])
                        kpb, scb = casc._pose(frame, baby, casc.pose_model, casc.pose_cfg, casc.pose_tf)
                        draw_box(full, casc._crop(baby, W, H, kpb, scb, casc.pose_min_conf, 0.45), (0, 140, 255), t)
                    regs = casc.regions(clip)
                    if regs and regs[mid] is not None:
                        draw_box(full, regs[mid].base, (0, 200, 0), t)
                        rec["cascade"] = "face"
                    else:
                        rec["cascade"] = "not assessable"
                except Exception as e:  # boxes are optional, the masked crops are still written
                    print(f"   boxes failed: {e}")
            cv2.imwrite(str(out / "full" / f"{name}.png"), masked(full, kp_full, 0.55, 0.6))
            print(f"   {name}: saved")
            log.append(rec)

    fields = ["file", "segment", "label", "clip_idx", "eyes_found", "cascade", "cry_score", "otsu_reason"]
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(log)
    n = sum(1 for r in log if r["eyes_found"])
    print(f"\n{n} frames saved (x3 images), {len(log) - n} skipped. Folder: {out.resolve()}")
    print("Check every image: the bar must cover both eyes. Images stay local - do not upload them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

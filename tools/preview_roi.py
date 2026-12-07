#!/usr/bin/env python3
"""Check the face-ROI provider on a few frames of every segment.

Draws the face box (green = pose-based head box, orange = fallback /
other provider) on evenly spaced frames and writes them as JPEGs, plus a
summary (roi_preview.csv / roi_stats.json) that says how often a face
region was found. Look at the images yourself: they show patients.

    python tools/preview_roi.py configs/calibration.yaml
    python tools/preview_roi.py configs/calibration.yaml --frames 12 --pad 0.45
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.config import load_config  # noqa: E402
from bench.data import Clip, load_segments  # noqa: E402
from bench.roi import make_roi_provider  # noqa: E402


def read_frames(seg, n: int, max_side):
    cap = cv2.VideoCapture(str(seg.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {seg.video}")
    frames, times, scale = [], [], 1.0
    for i in range(n):
        t = seg.start_s + (i + 0.5) * seg.duration_s / n
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        if max_side and max(h, w) > max_side:
            scale = max_side / max(h, w)
            f = cv2.resize(f, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        times.append(t)
    cap.release()
    return frames, times, scale


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--frames", type=int, default=8, help="frames per segment")
    ap.add_argument("--pad", type=float, default=0.45, help="pad_ratio for the drawn face box")
    ap.add_argument("--split", default=None, help="calib | eval (default: all segments)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    video_root = cfg.get("video_root")
    segments = load_segments((cfg_dir / cfg["segments"]).resolve(), (cfg_dir / video_root) if video_root else None, args.split)
    roi_cfg = dict(cfg.get("roi", {}) or {"provider": "full"})
    kind = roi_cfg.pop("provider", "full")
    if "bundle_dir" in roi_cfg:
        roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
    roi = make_roi_provider(kind, **roi_cfg)
    max_side = (cfg.get("sampling", {}) or {}).get("max_side")

    out_dir = cfg_dir / cfg.get("output_dir", "runs") / f"roi_preview_{kind}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seg in segments:
        if not seg.video.exists():
            print(f"[{seg.segment_id}] MISSING video {seg.video.name} - skipped")
            continue
        frames, times, scale = read_frames(seg, args.frames, max_side)
        clip = Clip(seg, 0, seg.start_s, seg.end_s, frames, times, scale)
        t0 = time.perf_counter()
        regions = roi.regions(clip)
        dt = (time.perf_counter() - t0) / max(1, len(frames))
        found = 0
        for i, (frame, region, t) in enumerate(zip(frames, regions, times)):
            img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if region is not None:
                found += 1
                baby = getattr(region, "baby_bbox", None)
                if baby is not None:
                    x, y, w, h = baby
                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 160, 0), 2)
                box = region.box(args.pad)
                if box is not None:
                    x, y, w, h = box
                    pose_ok = getattr(region, "kp", None) is not None
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0) if pose_ok else (0, 140, 255), 3)
            else:
                cv2.putText(img, "NO INFANT / NO ROI", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(img, f"{seg.segment_id}  t={t:.1f}s", (20, img.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imwrite(str(out_dir / f"{seg.segment_id}_{i:02d}.jpg"), img)
        rows.append({"segment_id": seg.segment_id, "video": seg.video.name, "frames": len(frames),
                     "roi_found": found, "found_rate": round(found / max(1, len(frames)), 3),
                     "sec_per_frame_roi": round(dt, 3)})
        print(f"[{seg.segment_id}] face region on {found}/{len(frames)} frames, {dt:.2f} s/frame")

    with open(out_dir / "roi_preview.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["segment_id", "video", "frames", "roi_found", "found_rate", "sec_per_frame_roi"])
        w.writeheader()
        w.writerows(rows)
    if hasattr(roi, "stats"):
        (out_dir / "roi_stats.json").write_text(json.dumps(roi.stats, indent=2))
        print("ROI stats:", roi.stats)
    print(f"\nImages and summary: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

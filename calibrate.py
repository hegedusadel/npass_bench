#!/usr/bin/env python3
"""Run every configuration of a YAML experiment on the segment table.

Each video segment is read once; face regions are located once per frame;
then every configuration (method + parameters) scores the same clips.

    python calibrate.py configs/calibration.yaml
    python calibrate.py configs/calibration.yaml --limit-clips 3   # quick smoke test

Outputs (in <output_dir>/<timestamp>/): scores.csv (one row per clip and
config), summary.csv (one row per config), config.yaml (copy of the input).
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

import pandas as pd

from bench.analysis import summarize
from bench.config import expand_runs, load_config
from bench.data import iter_clips, load_segments
from bench.methods.base import create_method
from bench.roi import crop, make_roi_provider

FIELDS = [
    "config_id", "run_name", "method", "segment_id", "subject", "label", "split",
    "clip_idx", "t_start", "t_end", "n_frames", "n_roi", "p_pain", "p_na",
    "method_label", "time_roi_s", "time_method_s", "cached", "extra",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="experiment YAML")
    ap.add_argument("--split", default=None, help="override split (calib | eval)")
    ap.add_argument("--limit-clips", type=int, default=None, help="max clips per segment (smoke test)")
    ap.add_argument("--only", default=None, help="run only configs whose id contains this text")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    split = args.split or cfg.get("split", "calib")
    seg_csv = (cfg_dir / cfg["segments"]).resolve()
    video_root = cfg.get("video_root")
    segments = load_segments(seg_csv, (cfg_dir / video_root) if video_root else None, split=split)
    if not segments:
        print(f"No segments with split={split!r} in {seg_csv}")
        return 1

    runs = expand_runs(cfg)
    if args.only:
        runs = [r for r in runs if args.only in r.config_id]
    print(f"{len(segments)} segments, {len(runs)} configurations")

    # Load each method once; configs share it.
    methods, load_times = {}, {}
    for r in runs:
        if "exemplar_dir" in r.init:  # paths in the YAML are relative to the YAML file
            r.init["exemplar_dir"] = str((cfg_dir / r.init["exemplar_dir"]).resolve())
        key = (r.method, json.dumps(r.init, sort_keys=True))
        if key not in methods:
            t0 = time.perf_counter()
            methods[key] = create_method(r.method, **r.init)
            load_times[r.method] = time.perf_counter() - t0
            print(f"  loaded {r.method} in {load_times[r.method]:.1f} s")

    roi_cfg = dict(cfg.get("roi", {}) or {"provider": "full"})
    kind = roi_cfg.pop("provider", "full")
    if "bundle_dir" in roi_cfg:
        roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
    roi = make_roi_provider(kind, **roi_cfg)

    samp = cfg.get("sampling", {}) or {}
    out_dir = cfg_dir / cfg.get("output_dir", "runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_path"], out_dir / "config.yaml")

    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seg in segments:
            print(f"[{seg.segment_id}] {seg.label} {seg.start_s:.0f}-{seg.end_s:.0f}s  ({seg.video.name})")
            clips = iter_clips(seg, samp.get("clip_len_s", 4.0), samp.get("fps", 2.0), samp.get("max_side", 960))
            for clip in clips:
                if args.limit_clips is not None and clip.index >= args.limit_clips:
                    break
                t0 = time.perf_counter()
                regions = roi.regions(clip)
                t_roi = time.perf_counter() - t0
                for r in runs:
                    method = methods[(r.method, json.dumps(r.init, sort_keys=True))]
                    crops = []
                    for frame, region in zip(clip.frames, regions):
                        if region is None:
                            continue
                        c = crop(frame, region.box(r.pad_ratio))
                        if c is not None:
                            crops.append(c)
                    if hasattr(method, "current_clip"):
                        method.current_clip = clip  # lets few-shot methods exclude the clip's own infant
                    t1 = time.perf_counter()
                    res = method.score_clip(crops, r.params)
                    t_m = time.perf_counter() - t1
                    writer.writerow({
                        "config_id": r.config_id, "run_name": r.run_name, "method": r.method,
                        "segment_id": seg.segment_id, "subject": seg.subject, "label": seg.label,
                        "split": seg.split, "clip_idx": clip.index,
                        "t_start": round(clip.t_start, 2), "t_end": round(clip.t_end, 2),
                        "n_frames": len(clip.frames), "n_roi": len(crops),
                        "p_pain": res.p_pain, "p_na": res.p_na, "method_label": res.label,
                        "time_roi_s": round(t_roi, 4), "time_method_s": round(t_m, 4),
                        "cached": bool(res.extra.get("cached", False)),
                        "extra": json.dumps(res.extra, ensure_ascii=False),
                    })
                f.flush()

    scores = pd.read_csv(out_dir / "scores.csv")
    summary = summarize(scores)
    summary["model_load_s"] = summary["method"].map(load_times)
    summary.to_csv(out_dir / "summary.csv", index=False)
    if hasattr(roi, "stats"):
        (out_dir / "roi_stats.json").write_text(json.dumps(roi.stats, indent=2))
    cols = ["config_id", "clip_auc", "segment_auc", "separation", "otsu_balanced_acc", "fixed_false_alarm", "sec_per_frame_method"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(summary[[c for c in cols if c in summary]].head(15).to_string(index=False, float_format="%.3f"))
    print(f"\nResults: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

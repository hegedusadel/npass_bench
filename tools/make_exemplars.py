#!/usr/bin/env python3
"""Cut labelled face crops for few-shot prompting of the VLM.

For every pain / calm segment, a few evenly spaced frames are cropped with
the segment's face box and saved as
    exemplars/<subject>__<label>__<segment_id>_<i>.jpg
Look through them and DELETE the ones that are not typical (e.g. a 'pain'
crop where the face is relaxed, or an occluded face): the VLM learns from
exactly what stays in the folder. At scoring time examples are always taken
from other infants than the clip being scored.

    python tools/make_exemplars.py configs/vlm.yaml
    python tools/make_exemplars.py configs/vlm.yaml --per-segment 4 --pad 0.45
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.config import load_config  # noqa: E402
from bench.data import Clip, load_segments  # noqa: E402
from bench.roi import crop, make_roi_provider  # noqa: E402
from preview_roi import read_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--per-segment", type=int, default=3)
    ap.add_argument("--pad", type=float, default=0.45)
    ap.add_argument("--out", default=None, help="output folder (default: exemplar_dir of the config or ./exemplars)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg_dir = Path(cfg["_path"]).parent
    video_root = cfg.get("video_root")
    segments = [s for s in load_segments((cfg_dir / cfg["segments"]).resolve(),
                                         (cfg_dir / video_root) if video_root else None)
                if s.label in ("pain", "calm")]
    roi_cfg = dict(cfg.get("roi", {}) or {"provider": "manual"})
    kind = roi_cfg.pop("provider", "manual")
    if "bundle_dir" in roi_cfg:
        roi_cfg["bundle_dir"] = (cfg_dir / roi_cfg["bundle_dir"]).resolve()
    roi = make_roi_provider(kind, **roi_cfg)

    ex_dir = args.out
    if ex_dir is None:
        for run in cfg.get("runs", []):
            if run.get("exemplar_dir"):
                ex_dir = cfg_dir / run["exemplar_dir"]
                break
    out = Path(ex_dir or "exemplars")
    out.mkdir(parents=True, exist_ok=True)

    n = 0
    for seg in segments:
        if not seg.video.exists():
            print(f"[{seg.segment_id}] MISSING video - skipped")
            continue
        frames, times, scale = read_frames(seg, args.per_segment, None)
        regions = roi.regions(Clip(seg, 0, seg.start_s, seg.end_s, frames, times, scale))
        for i, (frame, region) in enumerate(zip(frames, regions)):
            c = crop(frame, region.box(args.pad)) if region is not None else None
            if c is None:
                continue
            name = f"{seg.subject}__{seg.label}__{seg.segment_id}_{i}.jpg"
            cv2.imwrite(str(out / name), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
            n += 1
    print(f"{n} crops written to {out.resolve()}  -> review them and delete atypical ones")
    return 0


if __name__ == "__main__":
    sys.exit(main())

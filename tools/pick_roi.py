#!/usr/bin/env python3
"""Draw the face box for each segment and save it into the segment table.

Shows the middle frame of every segment that has no ROI yet. Drag a box
around the face, then press ENTER/SPACE to accept, 'c' to skip the segment.
Needs the GUI build of OpenCV (opencv-python, not -headless).

    python tools/pick_roi.py segments.csv --video-root videos
    python tools/pick_roi.py segments.csv --video-root videos --all   # redo every segment
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.data import parse_time  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("segments")
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--all", action="store_true", help="also segments that already have a ROI")
    ap.add_argument("--max-side", type=int, default=1280, help="display size")
    args = ap.parse_args()

    path = Path(args.segments)
    root = Path(args.video_root) if args.video_root else path.parent
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    header = next(csv.reader([lines[0]]))
    out_lines = [lines[0]]
    for line in lines[1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            out_lines.append(line)
            continue
        row = dict(zip(header, next(csv.reader([line]))))
        if row.get("roi") and not args.all:
            out_lines.append(line)
            continue
        video = Path(row["video"]) if Path(row["video"]).is_absolute() else root / row["video"]
        t_mid = (parse_time(row["start"]) + parse_time(row["end"])) / 2
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, t_mid * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print(f"[{row['segment_id']}] cannot read {video} at {t_mid:.0f}s - skipped")
            out_lines.append(line)
            continue
        h, w = frame.shape[:2]
        s = min(1.0, args.max_side / max(h, w))
        shown = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame
        title = f"{row['segment_id']} @ {t_mid:.0f}s - box the face, ENTER=ok, c=skip"
        x, y, bw, bh = cv2.selectROI(title, shown, showCrosshair=True)
        cv2.destroyWindow(title)
        if bw > 0 and bh > 0:
            row["roi"] = f"{int(x / s)};{int(y / s)};{int(bw / s)};{int(bh / s)}"
            print(f"[{row['segment_id']}] roi = {row['roi']}")
        buf = []
        csv.writer(_Collect(buf)).writerow([row.get(k, "") for k in header])
        out_lines.append(buf[0].rstrip("\r\n"))
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"saved {path}")
    return 0


class _Collect:
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        self.buf.append(s)


if __name__ == "__main__":
    sys.exit(main())

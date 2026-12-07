"""Segment list loading and frame sampling.

A *segment* is a time window of a video with one weak label
(pain / calm / not_assessable), taken from the clinical video notes.
A *clip* is a short fixed-length piece of a segment; every method scores clips.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

VALID_LABELS = {"pain", "calm", "not_assessable"}
VALID_SPLITS = {"calib", "eval"}

Box = Tuple[int, int, int, int]  # x, y, w, h in original video pixels


def parse_time(value: str) -> float:
    """'75', '75.5', '1:15', '01:01:30' -> seconds."""
    value = str(value).strip()
    if not value:
        raise ValueError("empty time value")
    parts = value.split(":")
    if len(parts) > 3:
        raise ValueError(f"bad time value: {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def parse_box(value: str) -> Optional[Box]:
    value = (value or "").strip()
    if not value:
        return None
    nums = [int(round(float(v))) for v in value.replace(";", ",").split(",")]
    if len(nums) != 4 or nums[2] <= 0 or nums[3] <= 0:
        raise ValueError(f"ROI must be 'x,y,w,h' with positive size, got {value!r}")
    return tuple(nums)  # type: ignore[return-value]


@dataclass
class Segment:
    segment_id: str
    video: Path
    start_s: float
    end_s: float
    label: str
    split: str
    roi: Optional[Box] = None
    subject: str = ""
    note: str = ""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def load_segments(
    csv_path: str | Path,
    video_root: str | Path | None = None,
    split: Optional[str] = None,
) -> list[Segment]:
    """Read the segment table.

    Columns: segment_id, video, start, end, label, split, subject, roi, note
    (roi, subject and note may be empty). Video paths are resolved relative to
    ``video_root`` (or the CSV's folder).
    """
    csv_path = Path(csv_path)
    root = Path(video_root) if video_root else csv_path.parent
    segments: list[Segment] = []
    seen: set[str] = set()
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if not row.get("segment_id") or row["segment_id"].startswith("#"):
                continue
            seg_id = row["segment_id"]
            if seg_id in seen:
                raise ValueError(f"{csv_path}:{line_no}: duplicate segment_id {seg_id!r}")
            seen.add(seg_id)
            label = row.get("label", "").lower()
            if label not in VALID_LABELS:
                raise ValueError(f"{csv_path}:{line_no}: label must be one of {sorted(VALID_LABELS)}")
            seg_split = row.get("split", "calib").lower() or "calib"
            if seg_split not in VALID_SPLITS:
                raise ValueError(f"{csv_path}:{line_no}: split must be one of {sorted(VALID_SPLITS)}")
            start, end = parse_time(row["start"]), parse_time(row["end"])
            if end <= start:
                raise ValueError(f"{csv_path}:{line_no}: end must be after start")
            video = Path(row["video"])
            if not video.is_absolute():
                video = root / video
            segments.append(
                Segment(
                    segment_id=seg_id,
                    video=video,
                    start_s=start,
                    end_s=end,
                    label=label,
                    split=seg_split,
                    roi=parse_box(row.get("roi", "")),
                    subject=row.get("subject", "") or video.stem.split("_")[0],
                    note=row.get("note", ""),
                )
            )
    if split:
        segments = [s for s in segments if s.split == split]
    return segments


@dataclass
class Clip:
    segment: Segment
    index: int
    t_start: float
    t_end: float
    frames: list[np.ndarray] = field(repr=False)  # RGB, possibly downscaled
    times: list[float] = field(repr=False)
    scale: float = 1.0  # downscaled size / original size

    @property
    def clip_id(self) -> str:
        return f"{self.segment.segment_id}#{self.index:04d}"


def _downscale(frame_bgr: np.ndarray, max_side: Optional[int]) -> tuple[np.ndarray, float]:
    h, w = frame_bgr.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return frame_bgr, 1.0
    s = max_side / max(h, w)
    return cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def iter_clips(
    segment: Segment,
    clip_len_s: float = 4.0,
    fps: float = 2.0,
    max_side: Optional[int] = 960,
) -> Iterator[Clip]:
    """Yield consecutive, non-overlapping clips of a segment.

    The video is read sequentially from the segment start, keeping one frame
    every 1/fps seconds, so long segments never sit in memory at once.
    A trailing clip shorter than half of ``clip_len_s`` is dropped.
    """
    if not segment.video.exists():
        raise FileNotFoundError(f"video not found: {segment.video}")
    cap = cv2.VideoCapture(str(segment.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {segment.video}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, segment.start_s * 1000.0)
        n_clips = max(1, math.floor(segment.duration_s / clip_len_s + 0.5))
        step = 1.0 / fps
        next_t = segment.start_s
        clip_idx = 0
        frames: list[np.ndarray] = []
        times: list[float] = []
        scale = 1.0
        frames_read = 0
        first_t: Optional[float] = None
        while clip_idx < n_clips:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if first_t is None:
                first_t = pos_ms / 1000.0 if pos_ms > 0 else segment.start_s
            # Some containers report no timestamps; fall back to frame counting.
            t = pos_ms / 1000.0 if pos_ms > 0 else first_t + frames_read / native_fps
            frames_read += 1
            if t > segment.end_s:
                break
            if t + 1e-6 < next_t:
                continue
            next_t += step
            small, scale = _downscale(frame, max_side)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            times.append(t)
            clip_end = segment.start_s + (clip_idx + 1) * clip_len_s
            if t + step > clip_end - 1e-6:
                yield Clip(segment, clip_idx, clip_end - clip_len_s, clip_end, frames, times, scale)
                clip_idx += 1
                frames, times = [], []
        if frames and (times[-1] - times[0] + step) >= clip_len_s / 2:
            yield Clip(segment, clip_idx, times[0], times[-1] + step, frames, times, scale)
    finally:
        cap.release()

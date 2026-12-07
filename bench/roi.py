"""Face/head region providers.

A provider returns one *unpadded* box per frame (or None when no face region
is found). Padding is applied later per config, so the expensive detection
runs once per frame even when many configs are compared.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

from .data import Box, Clip


def expand_box(box: Box, pad_ratio: float, img_w: int, img_h: int, square: bool = True) -> Optional[Box]:
    """Grow a box by ``pad_ratio`` of its size on every side, clipped to the image."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    w2, h2 = w * (1 + 2 * pad_ratio), h * (1 + 2 * pad_ratio)
    if square:
        w2 = h2 = max(w2, h2)
    x1, y1 = max(0, round(cx - w2 / 2)), max(0, round(cy - h2 / 2))
    x2, y2 = min(img_w, round(cx + w2 / 2)), min(img_h, round(cy + h2 / 2))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def crop(frame: np.ndarray, box: Optional[Box]) -> Optional[np.ndarray]:
    if box is None:
        return None
    x, y, w, h = box
    out = frame[y : y + h, x : x + w]
    return out if out.size else None


class FaceRegion:
    """Face region of one frame; the final box depends on the config's pad_ratio."""

    def __init__(self, base: Box, img_w: int, img_h: int):
        self.base, self.img_w, self.img_h = base, img_w, img_h

    def box(self, pad_ratio: float) -> Optional[Box]:
        return expand_box(self.base, pad_ratio, self.img_w, self.img_h)


class RoiProvider:
    name = "base"

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        """One region per frame (None = no face found), in clip.frames coordinates."""
        raise NotImplementedError


class FullFrameRoi(RoiProvider):
    """Whole frame: baseline without localisation (padding has no effect)."""

    name = "full"

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        out = []
        for f in clip.frames:
            h, w = f.shape[:2]
            out.append(FaceRegion((0, 0, w, h), w, h))
        return out


class ManualRoi(RoiProvider):
    """Fixed box per segment from the ``roi`` column of the segment table.

    Separates classification errors from face-localisation errors.
    Segments without a box get None (not assessable).
    """

    name = "manual"

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        roi = clip.segment.roi
        if roi is None:
            return [None] * len(clip.frames)
        s = clip.scale
        box = tuple(int(round(v * s)) for v in roi)
        return [FaceRegion(box, f.shape[1], f.shape[0]) for f in clip.frames]  # type: ignore[arg-type]


class _BundleRegion(FaceRegion):
    """Calls the lab's own crop function, so padding works exactly as in the Önlab pipeline."""

    def __init__(self, crop_fn, baby_bbox, kp, kp_scores, img_w, img_h, pose_min_conf):
        self.crop_fn, self.baby_bbox, self.kp, self.kp_scores = crop_fn, baby_bbox, kp, kp_scores
        self.img_w, self.img_h, self.pose_min_conf = img_w, img_h, pose_min_conf

    def box(self, pad_ratio: float) -> Optional[Box]:
        return self.crop_fn(self.baby_bbox, self.img_w, self.img_h, self.kp, self.kp_scores,
                            pose_min_conf=self.pose_min_conf, pad_ratio=pad_ratio)


class BundleHeadRoi(RoiProvider):
    """The SZTAKI face-ROI pipeline used in the Önlab prototype, unchanged.

    YOLOX infant detector (yolox_infant_detector_1001.onnx) -> DarkPose HRNet-W32
    keypoints on the infant box -> ``npass_face_clip.head_bbox_from_pose``
    (nose/eyes/ears + padding) intersected with the infant box, otherwise the
    upper 42 % of the infant box (``face_crop_bbox_from_baby_and_pose``).
    """

    name = "bundle"

    def __init__(self, bundle_dir: str | Path, det_conf: float = 0.4, pose_min_conf: float = 0.2):
        bundle_dir = Path(bundle_dir).resolve()
        if not (bundle_dir / "npass_face_clip.py").exists():
            raise FileNotFoundError(f"NPASS_pipeline_bundle not found: {bundle_dir}")
        if str(bundle_dir) not in sys.path:
            sys.path.insert(0, str(bundle_dir))
        # Imported lazily: these pull in onnxruntime and the DarkPose library.
        import npass_face_clip as nfc  # noqa: E402
        from pose_estimation import load_pose_model  # noqa: E402
        from yolox_track_pose_of_video_log import detect_baby_yolox, init_yolox, run_pose_on_bbox  # noqa: E402

        self._nfc = nfc
        self._detect, self._pose = detect_baby_yolox, run_pose_on_bbox
        self.session, self.inp, self.outs = init_yolox(str(bundle_dir / "yolox_infant_detector_1001.onnx"))
        cfg_path = bundle_dir / "DarkPose/experiments/coco/hrnet/w32_384x288_adam_lr1e-3.yaml"
        ckpt = bundle_dir / "DarkPose/models/DarkPose32.pth"
        self.pose_model, self.pose_cfg, self.pose_tf = load_pose_model(str(cfg_path), str(ckpt))
        self.det_conf, self.pose_min_conf = det_conf, pose_min_conf
        self.stats = {"frames": 0, "no_infant": 0, "pose_head": 0, "fallback_upper42": 0}

    def _crop(self, baby_bbox, img_w, img_h, kp, kp_scores, pose_min_conf=0.2, pad_ratio=0.45):
        nfc = self._nfc
        bx, by, bw, bh = baby_bbox
        bx, by = max(0, bx), max(0, by)
        bw, bh = max(1, min(bw, img_w - bx)), max(1, min(bh, img_h - by))
        if kp is not None and kp_scores is not None:
            hb = nfc.head_bbox_from_pose(kp, kp_scores, img_w, img_h, min_conf=pose_min_conf, pad_ratio=pad_ratio)
            if hb is not None:
                inter = nfc._intersect_xywh(hb, (bx, by, bw, bh))
                if inter is not None and inter[2] >= 16 and inter[3] >= 16:
                    return inter
        # Same fallback as face_crop_bbox_from_baby_and_pose: upper ~42 % of the infant box.
        return (bx, by, bw, max(24, int(bh * 0.42)))

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        out: list[Optional[FaceRegion]] = []
        for frame in clip.frames:
            self.stats["frames"] += 1
            h, w = frame.shape[:2]
            dets = self._detect(frame, self.session, self.inp, self.outs, conf_threshold=self.det_conf)
            if not dets:
                self.stats["no_infant"] += 1
                out.append(None)
                continue
            baby = tuple(int(v) for v in max(dets, key=lambda d: d["score"])["bbox"])
            kp, sc = self._pose(frame, baby, self.pose_model, self.pose_cfg, self.pose_tf)
            region = _BundleRegion(self._crop, baby, kp, sc, w, h, self.pose_min_conf)
            # Statistic at the Önlab padding (0.45): did the pose-based head box work?
            if kp is not None and self._nfc.head_bbox_from_pose(kp, sc, w, h, min_conf=self.pose_min_conf) is not None:
                self.stats["pose_head"] += 1
            else:
                self.stats["fallback_upper42"] += 1
            out.append(region)
        return out


# COCO keypoint indices used for the face box
_NOSE, _LEYE, _REYE, _LEAR, _REAR = 0, 1, 2, 3, 4


def face_box_from_keypoints(kp, kp_scores, min_conf: float = 0.2) -> Optional[tuple[float, float, float]]:
    """Face centre and side length from the visible face keypoints (nose, eyes, ears).

    Unlike the lab's head box (centred on the eyes/ears, which often cut off the mouth when the
    infant is seen from above), the centre is moved from the eyes past the nose, in the direction
    in which the face points, so that the mouth is inside the box whatever the head rotation.
    Returns (cx, cy, side) or None when fewer than two face keypoints are visible.
    """
    if kp is None or kp_scores is None:
        return None
    pts = {i: np.asarray(kp[i][:2], dtype=float) for i in range(5) if float(kp_scores[i]) >= min_conf}
    if len(pts) < 2 or not ({_NOSE, _LEYE, _REYE} & pts.keys()):
        return None
    P = np.stack(list(pts.values()))
    span = max(float(np.linalg.norm(a - b)) for a in P for b in P)
    eyes = [pts[i] for i in (_LEYE, _REYE) if i in pts]
    widths = [span]
    if len(eyes) == 2:
        widths.append(2.2 * float(np.linalg.norm(eyes[0] - eyes[1])))
    if _NOSE in pts and eyes:
        eye_mid = np.mean(eyes, axis=0)
        down = pts[_NOSE] - eye_mid                       # eyes -> nose: towards the mouth
        widths.append(3.0 * float(np.linalg.norm(down)))
        centre = pts[_NOSE] + 0.35 * down                 # between nose and mouth
    else:
        centre = P.mean(axis=0)
    side = 1.25 * max(widths)
    if side < 16:
        return None
    return float(centre[0]), float(centre[1]), side


class BundleFaceRoi(BundleHeadRoi):
    """SZTAKI detector + keypoints, with a face box that keeps the mouth and is stable in time.

    Changes relative to ``BundleHeadRoi`` (the Önlab crop):
      * the box is built by ``face_box_from_keypoints`` (centre shifted towards the mouth);
      * no "upper 42 %" fallback: a frame without face keypoints gets no box of its own;
      * temporal stabilisation within the 4-s clip: the median centre and size over the frames with
        keypoints is used for every frame (an infant's head moves little in 4 s), so frames where the
        keypoints were missed still get a box. A clip with fewer than ``min_valid`` frames with
        keypoints is reported as not assessable (no boxes).
    """

    name = "bundle_face"

    def __init__(self, bundle_dir, det_conf: float = 0.4, pose_min_conf: float = 0.2, min_valid: int = 2,
                 stabilise: bool = True):
        super().__init__(bundle_dir, det_conf=det_conf, pose_min_conf=pose_min_conf)
        self.min_valid, self.stabilise = min_valid, stabilise
        self.stats = {"frames": 0, "no_infant": 0, "face_keypoints": 0, "clips": 0, "clips_not_assessable": 0}

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        self.stats["clips"] += 1
        boxes: list[Optional[tuple[float, float, float]]] = []
        for frame in clip.frames:
            self.stats["frames"] += 1
            dets = self._detect(frame, self.session, self.inp, self.outs, conf_threshold=self.det_conf)
            if not dets:
                self.stats["no_infant"] += 1
                boxes.append(None)
                continue
            baby = tuple(int(v) for v in max(dets, key=lambda d: d["score"])["bbox"])
            kp, sc = self._pose(frame, baby, self.pose_model, self.pose_cfg, self.pose_tf)
            fb = face_box_from_keypoints(kp, sc, self.pose_min_conf)
            if fb is not None:
                self.stats["face_keypoints"] += 1
            boxes.append(fb)
        valid = [b for b in boxes if b is not None]
        if len(valid) < self.min_valid:
            self.stats["clips_not_assessable"] += 1
            return [None] * len(clip.frames)
        if self.stabilise:
            cx, cy, side = (float(np.median([b[k] for b in valid])) for k in range(3))
            boxes = [(cx, cy, side)] * len(clip.frames)
        out: list[Optional[FaceRegion]] = []
        for frame, b in zip(clip.frames, boxes):
            if b is None:
                out.append(None)
                continue
            h, w = frame.shape[:2]
            cx, cy, side = b
            base = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side)), int(round(side)))
            out.append(FaceRegion(base, w, h))
        return out


class CascadeFaceRoi(BundleHeadRoi):
    """Cascade face localisation: infant detector -> face detector -> keypoints -> stabilisation.

    1. YOLOX infant box (SZTAKI), as in the Önlab pipeline.
    2. Inside the infant box (enlarged by 10 %), general face detectors (MediaPipe BlazeFace,
       OpenCV YuNet) are tried in the configured order, each at 0/90/180/270 degrees, because the
       head of an infant seen from above can point in any direction. A detection is accepted if
       its size is plausible relative to the infant box.
    3. The DarkPose head keypoints check the detections (a detection far from the keypoint face is
       rejected, e.g. a \"face\" found on a foot) and give the box when no detection agrees.
    4. Stabilisation within the 4-s clip: median centre and size of the detector boxes if at least
       ``min_valid`` frames have one, otherwise of all boxes; fewer than ``min_valid`` boxes in
       total -> the clip is not assessable.
    """

    name = "cascade"

    def __init__(self, bundle_dir, det_conf: float = 0.4, pose_min_conf: float = 0.2,
                 detectors=("mediapipe", "yunet"), face_min_score: float = 0.4, search_scale: int = 320,
                 min_valid: int = 2, use_keypoints: bool = True, solo_min_score: float = 0.7):
        super().__init__(bundle_dir, det_conf=det_conf, pose_min_conf=pose_min_conf)
        self.solo_min_score = solo_min_score
        from .face_detect import DETECTORS

        self.detectors = [DETECTORS[d](min_score=face_min_score) for d in detectors]
        self.search_scale, self.min_valid, self.use_keypoints = search_scale, min_valid, use_keypoints
        self.stats = {"frames": 0, "no_infant": 0, "keypoints": 0, "no_face": 0, "clips": 0,
                      "clips_not_assessable": 0, **{f"det_{d.name}": 0 for d in self.detectors}}

    def _candidates(self, frame: np.ndarray, baby) -> list[tuple[float, float, float, float, str]]:
        """Plausible face detections inside the infant box: (cx, cy, side, score, detector)."""
        from .face_detect import detect_all_rotations

        H, W = frame.shape[:2]
        bx, by, bw, bh = baby
        m = 0.1 * max(bw, bh)
        x1, y1 = int(max(0, bx - m)), int(max(0, by - m))
        x2, y2 = int(min(W, bx + bw + m)), int(min(H, by + bh + m))
        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            return []
        s = max(1.0, self.search_scale / max(1, min(region.shape[:2])))
        img = cv2_resize(region, s)
        big = max(bw, bh)
        out = []
        for det in self.detectors:
            for x, y, w, h, score in detect_all_rotations(det, img):
                x, y, w, h = x / s, y / s, w / s, h / s
                side = max(w, h)
                if 0.08 * big <= side <= 0.9 * big:          # plausible size for a face in this infant box
                    out.append((x1 + x + w / 2, y1 + y + h / 2, side, score, det.name))
        return out

    def _face_in_infant(self, frame: np.ndarray, baby) -> tuple[Optional[tuple[float, float, float]], str]:
        """Face box (cx, cy, side) and its source.

        The head keypoints, when found, act as a sanity check: a detection is accepted only if its
        centre lies within one face size of the keypoint face box, which rejects faces "found" on a
        foot, a hand or a blanket fold. Among the consistent detections the highest score wins. If the
        keypoints exist but no detection agrees with them, the keypoint box is used. Without keypoints,
        a detection is accepted only with a high score (``solo_min_score``).
        """
        cands = self._candidates(frame, baby)
        kb = None
        if self.use_keypoints:
            kp, sc = self._pose(frame, baby, self.pose_model, self.pose_cfg, self.pose_tf)
            kb = face_box_from_keypoints(kp, sc, self.pose_min_conf)
        if kb is not None:
            ok = [c for c in cands if np.hypot(c[0] - kb[0], c[1] - kb[1]) <= max(kb[2], c[2])]
            if ok:
                best = max(ok, key=lambda c: c[3])
                return (best[0], best[1], best[2]), best[4]
            return kb, "keypoints"
        solo = [c for c in cands if c[3] >= self.solo_min_score]
        if solo:
            best = max(solo, key=lambda c: c[3])
            return (best[0], best[1], best[2]), best[4]
        return None, "none"

    def regions(self, clip: Clip) -> list[Optional[FaceRegion]]:
        self.stats["clips"] += 1
        det_boxes, kp_boxes = [], []
        for frame in clip.frames:
            self.stats["frames"] += 1
            dets = self._detect(frame, self.session, self.inp, self.outs, conf_threshold=self.det_conf)
            if not dets:
                self.stats["no_infant"] += 1
                continue
            baby = tuple(int(v) for v in max(dets, key=lambda d: d["score"])["bbox"])
            fb, src = self._face_in_infant(frame, baby)
            if fb is None:
                self.stats["no_face"] += 1
            elif src == "keypoints":
                self.stats["keypoints"] += 1
                kp_boxes.append(fb)
            else:
                self.stats[f"det_{src}"] += 1
                det_boxes.append(fb)
        use = det_boxes if len(det_boxes) >= self.min_valid else det_boxes + kp_boxes
        if len(use) < self.min_valid:
            self.stats["clips_not_assessable"] += 1
            return [None] * len(clip.frames)
        cx, cy, side = (float(np.median([b[k] for b in use])) for k in range(3))
        out: list[Optional[FaceRegion]] = []
        for frame in clip.frames:
            h, w = frame.shape[:2]
            base = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side)), int(round(side)))
            out.append(FaceRegion(base, w, h))
        return out


def cv2_resize(img: np.ndarray, s: float) -> np.ndarray:
    import cv2

    if s <= 1.0:
        return img
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_LINEAR)


def make_roi_provider(kind: str, **kwargs) -> RoiProvider:
    kind = kind.lower()
    if kind == "full":
        return FullFrameRoi()
    if kind == "manual":
        return ManualRoi()
    if kind == "bundle":
        kwargs.pop("min_valid", None); kwargs.pop("stabilise", None)
        return BundleHeadRoi(**kwargs)
    if kind == "bundle_face":
        return BundleFaceRoi(**kwargs)
    if kind == "cascade":
        return CascadeFaceRoi(**kwargs)
    raise ValueError(f"unknown roi provider {kind!r} (full | manual | bundle | bundle_face | cascade)")

"""Framework tests on a synthetic video (no model weights needed).

The synthetic 'infant' is a coloured square: bluish while calm, reddish
while in 'pain'. A mock method scores redness, so the expected metrics are
known exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import calibrate  # noqa: E402
from bench.config import expand_runs  # noqa: E402
from bench.data import iter_clips, load_segments, parse_time  # noqa: E402
from bench.methods.base import ClipScore, Method, aggregate, register  # noqa: E402
from bench.metrics import binary_report, otsu_threshold, roc_auc  # noqa: E402
from bench.roi import expand_box  # noqa: E402

FPS, W, H = 30, 640, 360
FACE = (250, 120, 120, 120)  # x, y, w, h


@register("mock_red")
class MockRed(Method):
    name = "mock_red"

    def __init__(self, device="cpu", gain=1.0):
        self.gain = gain

    def score_clip(self, crops, params):
        if not crops:
            return ClipScore(float("nan"))
        vals = [float(c[..., 0].mean() / (c[..., 0].mean() + c[..., 2].mean() + 1e-6)) for c in crops]
        p = aggregate(vals, params.get("aggregation", "mean"))
        return ClipScore(p, label="pain" if p > params.get("thr", 0.5) else "calm")


def make_video(path: Path, seconds: int = 40, pain_from: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened()
    x, y, w, h = FACE
    for i in range(seconds * FPS):
        frame = np.full((H, W, 3), 90, np.uint8)
        pain = i >= pain_from * FPS
        bgr = (60, 80, 200) if pain else (200, 120, 90)
        frame[y : y + h, x : x + w] = bgr
        frame = np.clip(frame + rng.normal(0, 8, frame.shape), 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    (d / "videos").mkdir()
    make_video(d / "videos" / "SYN1_teszt.mp4", seed=1)
    make_video(d / "videos" / "SYN2_teszt.mp4", seed=2)
    roi = ";".join(map(str, FACE))
    (d / "segments.csv").write_text(
        "segment_id,video,start,end,label,split,subject,roi,note\n"
        "# comment, with commas, ignored\n"
        f"S1_calm,SYN1_teszt.mp4,0:01,0:19,calm,calib,SYN1,{roi},\n"
        f"S1_pain,SYN1_teszt.mp4,0:21,0:39,pain,calib,SYN1,{roi},\n"
        f"S2_calm,SYN2_teszt.mp4,0:00,0:18,calm,calib,SYN2,{roi},\n"
        f"S2_pain,SYN2_teszt.mp4,0:22,0:38,pain,calib,SYN2,{roi},\n"
        f"S2_noroi,SYN2_teszt.mp4,0:22,0:30,pain,eval,SYN2,,no roi -> not scored\n",
        encoding="utf-8",
    )
    (d / "exp.yaml").write_text(
        "segments: segments.csv\nvideo_root: videos\nsplit: calib\noutput_dir: runs\n"
        "sampling: {clip_len_s: 4, fps: 2, max_side: 320}\n"
        "roi: {provider: manual}\n"
        "runs:\n"
        "  - name: red\n    method: mock_red\n    params: {thr: 0.5}\n"
        "    grid: {pad_ratio: [0.0, 0.5], aggregation: [mean, max]}\n",
        encoding="utf-8",
    )
    return d


def test_parse_time():
    assert parse_time("75") == 75
    assert parse_time("1:15") == 75
    assert parse_time("01:01:30") == 3690
    assert parse_time("2:31.5") == 151.5


def test_otsu_separates_two_modes():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.2, 0.03, 500), rng.normal(0.8, 0.03, 300)])
    t = otsu_threshold(x)
    assert 0.35 < t < 0.65


def test_auc_matches_bruteforce():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60).astype(bool)
    s = np.round(rng.random(60) + y * 0.3, 1)  # rounding creates ties
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert roc_auc(y, s) == pytest.approx(brute)
    assert np.isnan(roc_auc([True, True], [0.1, 0.2]))


def test_binary_report():
    r = binary_report([1, 1, 0, 0], [1, 0, 0, 1])
    assert (r["tp"], r["fn"], r["tn"], r["fp"]) == (1, 1, 1, 1)
    assert r["balanced_acc"] == pytest.approx(0.5)


def test_expand_box_clips_to_image():
    assert expand_box((0, 0, 10, 10), 0.5, 100, 100) == (0, 0, 15, 15)
    assert expand_box((40, 40, 20, 10), 0.0, 100, 100) == (40, 35, 20, 20)  # squared


def test_segments_and_clips(workdir):
    segs = load_segments(workdir / "segments.csv", workdir / "videos")
    assert [s.segment_id for s in segs][:2] == ["S1_calm", "S1_pain"]
    assert segs[0].roi == FACE and segs[-1].roi is None
    clips = list(iter_clips(segs[0], clip_len_s=4, fps=2, max_side=320))
    # 18 s -> 4 full clips + a 2 s tail (kept: >= half a clip)
    assert len(clips) == 5
    assert all(len(c.frames) == 8 for c in clips[:4])
    assert clips[0].frames[0].shape[1] == 320 and clips[0].scale == pytest.approx(0.5)
    t = clips[0].times
    assert t[0] == pytest.approx(1.0, abs=0.05) and np.diff(t) == pytest.approx(0.5, abs=0.05)
    assert all(segs[0].start_s - 0.05 <= tt <= segs[0].end_s for c in clips for tt in c.times)


def test_grid_expansion(workdir):
    from bench.config import load_config

    runs = expand_runs(load_config(workdir / "exp.yaml"))
    assert len(runs) == 4
    assert {r.pad_ratio for r in runs} == {0.0, 0.5}
    assert all("pad_ratio" not in r.params for r in runs)


def test_end_to_end(workdir):
    assert calibrate.main([str(workdir / "exp.yaml")]) == 0
    run_dir = sorted((workdir / "runs").iterdir())[-1]
    scores = pd.read_csv(run_dir / "scores.csv")
    summary = pd.read_csv(run_dir / "summary.csv")
    assert set(scores["segment_id"]) == {"S1_calm", "S1_pain", "S2_calm", "S2_pain"}  # eval split excluded
    assert len(summary) == 4
    assert (summary["clip_auc"] == 1.0).all()
    assert (summary["segment_auc"] == 1.0).all()
    assert (summary["otsu_balanced_acc"] == 1.0).all()
    assert (summary["own_balanced_acc"] == 1.0).all()
    assert (summary["coverage"] == 1.0).all()
    # A larger box takes in background, which dilutes the signal: padding matters.
    sep = summary.set_index("config_id")["separation"]
    assert sep["red|pad_ratio=0.0|aggregation=mean"] > sep["red|pad_ratio=0.5|aggregation=mean"] > 0.1


def test_eval_split_without_roi_is_not_scored(workdir):
    assert calibrate.main([str(workdir / "exp.yaml"), "--split", "eval"]) == 0
    run_dir = sorted((workdir / "runs").iterdir())[-1]
    scores = pd.read_csv(run_dir / "scores.csv")
    assert (scores["n_roi"] == 0).all() and scores["p_pain"].isna().all()


def test_face_box_from_keypoints_follows_face_direction():
    import numpy as np
    from bench.roi import face_box_from_keypoints
    kp = np.array([[100, 130], [85, 100], [115, 100], [65, 105], [135, 105]] + [[0, 0]] * 12, float)
    sc = np.array([0.9] * 5 + [0.0] * 12)
    cx, cy, side = face_box_from_keypoints(kp, sc)
    assert cx == 100 and cy > 130 and side > 70          # moved from the eyes past the nose
    cx2, cy2, _ = face_box_from_keypoints(kp[:, ::-1].copy(), sc)
    assert cy2 == 100 and cx2 > 130                      # rotated head: shift follows the face
    sc_nose = sc.copy(); sc_nose[1:5] = 0
    assert face_box_from_keypoints(kp, sc_nose) is None  # one point is not enough


def test_cascade_rejects_detection_far_from_keypoints():
    import numpy as np
    from bench.roi import CascadeFaceRoi

    r = CascadeFaceRoi.__new__(CascadeFaceRoi)
    r.use_keypoints, r.pose_min_conf, r.solo_min_score = True, 0.2, 0.7
    r.pose_model = r.pose_cfg = r.pose_tf = None
    kp = np.array([[100, 130], [85, 100], [115, 100], [65, 105], [135, 105]] + [[0, 0]] * 12, float)
    sc = np.array([0.9] * 5 + [0.0] * 12)
    r._pose = lambda *a: (kp, sc)
    foot = (400.0, 400.0, 80.0, 0.95, "mediapipe")
    face = (102.0, 140.0, 85.0, 0.60, "yunet")
    r._candidates = lambda f, b: [foot, face]
    box, src = r._face_in_infant(None, (0, 0, 500, 500))
    assert src == "yunet" and box[0] == 102.0             # the high-scoring "foot" is rejected
    r._candidates = lambda f, b: [foot]
    box, src = r._face_in_infant(None, (0, 0, 500, 500))
    assert src == "keypoints"                             # no agreeing detection -> keypoint box
    r._pose = lambda *a: (None, None)
    box, src = r._face_in_infant(None, (0, 0, 500, 500))
    assert src == "mediapipe"                             # no keypoints: confident detection accepted
    r._candidates = lambda f, b: [face]
    assert r._face_in_infant(None, (0, 0, 500, 500)) == (None, "none")  # weak detection alone rejected

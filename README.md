# npass_bench — zero-shot neonatal facial pain assessment benchmark

Code for the BSc thesis *Artificial Intelligence-Based Non-Invasive Facial Pain Assessment in Neonatal Care Using
Facial Landmarks, Convolutional Neural Networks, and Vision-Language Models* (Adél Hegedűs, Pázmány Péter Catholic
University, Faculty of Information Technology and Bionics, 2026).

The benchmark feeds the same annotated video segments to every method in the same way:

**segment list → 4-s clips (2 fps) → face region (ROI) → method → pain score per clip → metrics**

> **No patient data is included.** Videos, the real segment list, face crops, example images and per-clip results
> stay on the recording site's machines. `.gitignore` excludes them; `segments_example.csv` shows the format with
> fictitious values.

## Methods (`bench/methods/`)

| name | description |
|---|---|
| `clip_legacy` | the earlier prototype logic, unchanged (sleep gate, then pain prompt with a 0.40 threshold) — baseline |
| `clip` | CLIP / SigLIP / SigLIP 2 zero-shot with interchangeable prompt sets (pain / calm / not_assessable), prompt ensembling, mean or top-25 % aggregation over a clip. Set `model_id` to a SigLIP checkpoint to use SigLIP. |
| `xclip` | X-CLIP video zero-shot: the 8 frames of a clip are encoded together |
| `vlm` | Qwen3-VL (2B / 4B) yes/no question; pain score = P(Yes) / (P(Yes) + P(No)) from the next-token logits; zero-shot or few-shot with example crops of *other* infants |
| `landmark` | MediaPipe Face Landmarker: rule-based heuristic score and NFCS-related blendshape scores |
| `otsu_crease` | skin creases under the eyes and at the glabella measured with Otsu's method; wraps the laboratory module `OTSU_alap` (developed by the thesis supervisor, not included) unchanged |
| `clip_legacy_ablation` | the prototype with its sleep gate switched on or off (ablation) |

## Face localisation (`roi.provider`)

- `manual` — one hand-drawn face box per segment (`tools/pick_roi.py`); used for calibration.
- `bundle` — laboratory pipeline: YOLOX infant detector + DarkPose head keypoints (needs `NPASS_pipeline_bundle`,
  not included).
- `cascade` — this work: YOLOX infant box → MediaPipe BlazeFace / OpenCV YuNet face detection at 0/90/180/270°
  inside it → head keypoints as a consistency check and fallback → median box over each 4-s clip; clips with fewer
  than two faces are reported as not assessable.
- `full` — the whole frame.

`pad_ratio` enlarges the box on every side and is one of the calibrated parameters.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # CPU-only torch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests         # framework tests, no model downloads (~40 s)
```

Model weights are downloaded automatically from Hugging Face / Google / OpenCV Zoo on first use.

## Usage

1. Copy `segments_example.csv` to `segments.csv` and list your segments (videos go into `videos/`).
2. Draw face boxes (manual ROI): `python tools/pick_roi.py segments.csv --video-root videos`
3. Quick check: `python calibrate.py configs/calibration.yaml --limit-clips 2`
4. Full run: `python calibrate.py configs/calibration.yaml`  (one configuration only: `--only "clip|prompts=simple"`)

Each run writes `runs/<timestamp>/` with `config.yaml`, `scores.csv` (one row per clip and configuration),
`summary.csv` (one row per configuration, best first) and, for automatic ROIs, `roi_stats.json`.

| config | what it runs |
|---|---|
| `calibration.yaml` | CLIP (4 prompt sets × 3 paddings × 2 aggregations), X-CLIP, prototype baseline |
| `siglip.yaml` | SigLIP and SigLIP 2 with the same grid |
| `vlm.yaml`, `vlm_fewshot.yaml`, `vlm_4b.yaml` | Qwen3-VL-2B zero-/few-shot, Qwen3-VL-4B zero-shot |
| `landmark.yaml`, `landmark_v2.yaml` | landmark scores; v2 adds contrast enhancement |
| `robustness_sztaki.yaml`, `robustness_cascade.yaml` | best configurations with the laboratory and the cascade face localisation |

Supervised CNN and external data (`tools/`):

| script | what it does |
|---|---|
| `cnn_loso.py` | ResNet-18 (ImageNet) linear probe and `layer4` fine-tuning, leave-one-subject-out; `--learning-curve` trains on 1…4 infants |
| `pseudo_label.py` | CLIP + SigLIP 2 label windows of whole recordings; ResNet-18 trained on these pseudo-labels, tested on the hand-labelled clips; `--extra-videos-dir` adds training-only videos |
| `icope_eval.py` | external validation on iCOPEvid (dataset not included, license from its authors required): frozen zero-shot models, and a ResNet-18 trained on iCOPEvid and tested on the own clips |
| `figure_frames.py` | example frames with the eye region masked, for figures — output contains faces, keep it local |

| config | what it runs |
|---|---|
| `otsu.yaml`, `otsu_cascade.yaml` | Otsu skin-crease score with manual and cascade face localisation |
| `legacy_ablation.yaml` | prototype with and without its sleep gate |

Analysis tools: `tools/norm_eval.py` (leave-one-subject-out thresholds), `tools/guard_eval.py` (single-state videos),
`tools/preview_roi.py` (draws ROI boxes for visual checking — the output contains faces, keep it local),
`tools/make_exemplars.py` (few-shot example crops — local only).

## Metrics (`summary.csv`)

| column | meaning |
|---|---|
| `clip_auc` | ranking of painful vs calm clips (0.5 = chance, 1 = perfect) |
| `segment_auc` | the same on segment-mean scores (matches the segment-level labels) |
| `otsu_*` | decision with a label-free Otsu threshold |
| `fixed_*` | decision with a fixed 0.5 threshold (the model's own answer for `vlm`) |
| `*_false_alarm` | share of calm clips labelled painful |
| `coverage` | share of clips with an assessable face region |
| `sec_per_frame_*` | run time per frame (method / ROI) |

## Acknowledgements

Infant detector and pose model: HUN-REN SZTAKI non-contact neonatal monitoring project. Recordings: Neonatal
Intensive Care Unit, Department of Obstetrics and Gynaecology, Semmelweis University.

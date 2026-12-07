"""Generative vision-language model (Qwen3-VL) as a pain scorer.

The model is not asked to write free text. It gets the face crops of a clip
and a yes/no question, and we read the probability it assigns to "Yes" vs
"No" as the next token. This gives a continuous pain score (like CLIP) from a
single forward pass, with no answer parsing and no sampling randomness.

Few-shot mode prepends labelled example crops as earlier conversation turns.
Examples always come from *other* infants than the clip being scored, so the
model never sees the test infant among its examples.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np

from .base import ClipScore, Method, register

_BACKBONES: dict = {}

DEFAULT_QUESTION = (
    "These are {n} frames from a short video of a newborn infant's face in a neonatal "
    "intensive care unit. Is the infant showing a facial expression of pain? "
    "Answer with only Yes or No."
)


def pick_frames(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    if len(frames) <= n:
        return list(frames)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


def load_exemplars(folder: str | Path) -> list[dict]:
    """Files named <subject>__<label>__<anything>.jpg (label: pain | calm)."""
    out = []
    for p in sorted(Path(folder).glob("*.jpg")):
        parts = p.stem.split("__")
        if len(parts) >= 2 and parts[1] in ("pain", "calm"):
            out.append({"subject": parts[0], "label": parts[1], "path": p})
    return out


def choose_exemplars(exemplars: list[dict], exclude_subject: str, k_per_class: int, seed: int = 0) -> list[dict]:
    """k pain + k calm examples from infants other than ``exclude_subject``, interleaved."""
    rng = random.Random(f"{seed}-{exclude_subject}")
    pools = {lab: [e for e in exemplars if e["label"] == lab and e["subject"] != exclude_subject] for lab in ("pain", "calm")}
    picked = {lab: rng.sample(pool, min(k_per_class, len(pool))) for lab, pool in pools.items()}
    out = []
    for i in range(k_per_class):
        for lab in ("pain", "calm") if i % 2 == 0 else ("calm", "pain"):
            if i < len(picked[lab]):
                out.append(picked[lab][i])
    return out


@register("vlm")
class QwenVLMethod(Method):
    name = "vlm"
    frame_based = False

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", device: str = "cpu", dtype: str = "float32",
                 exemplar_dir: Optional[str] = None):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # older/newer naming
            from transformers import AutoModelForMultimodalLM as AutoVLM

        self.torch = torch
        self.device = torch.device(device)
        key = (model_id, device, dtype)
        if key not in _BACKBONES:  # zero-shot and few-shot runs share one copy of the weights
            proc = AutoProcessor.from_pretrained(model_id)
            model = AutoVLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(self.device).eval()
            _BACKBONES[key] = (proc, model)
        self.processor, self.model = _BACKBONES[key]
        tok = self.processor.tokenizer
        self.yes_ids = self._first_ids(tok, ["Yes", "yes", " Yes", " yes", "YES"])
        self.no_ids = self._first_ids(tok, ["No", "no", " No", " no", "NO"])
        if set(self.yes_ids) & set(self.no_ids):
            raise RuntimeError("tokenizer maps Yes and No to a shared first token")
        self.exemplars = load_exemplars(exemplar_dir) if exemplar_dir else []
        self._ex_cache: dict[Path, object] = {}
        self.current_clip = None  # set by the runner before each score_clip call

    @staticmethod
    def _first_ids(tok, words) -> list[int]:
        ids = set()
        for w in words:
            enc = tok.encode(w, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
        return sorted(ids)

    def _pil(self, arr, side: int):
        from PIL import Image

        im = Image.fromarray(arr) if not hasattr(arr, "convert") else arr
        im = im.convert("RGB")
        im.thumbnail((side, side))
        return im

    def _ex_image(self, path: Path, side: int):
        key = (path, side)
        if key not in self._ex_cache:
            from PIL import Image

            self._ex_cache[key] = self._pil(Image.open(path), side)
        return self._ex_cache[key]

    def build_messages(self, crops: list[np.ndarray], params: dict) -> list[dict]:
        n = int(params.get("n_frames", 4))
        side = int(params.get("image_side", 224))
        question = params.get("question", DEFAULT_QUESTION)
        frames = [self._pil(c, side) for c in pick_frames(crops, n)]
        messages = []
        system = params.get("system")
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        k = int(params.get("k_shot", 0))
        if k:
            if not self.exemplars:
                raise RuntimeError("k_shot > 0 but no exemplars loaded (set exemplar_dir)")
            subject = getattr(getattr(self.current_clip, "segment", None), "subject", "")
            for ex in choose_exemplars(self.exemplars, subject, k, int(params.get("seed", 0))):
                q = params.get("example_question", "This is a newborn infant's face. Is the infant showing a facial expression of pain? Answer with only Yes or No.")
                messages.append({"role": "user", "content": [{"type": "image", "image": self._ex_image(ex["path"], side)},
                                                             {"type": "text", "text": q}]})
                messages.append({"role": "assistant", "content": [{"type": "text", "text": "Yes" if ex["label"] == "pain" else "No"}]})
        content = [{"type": "image", "image": f} for f in frames]
        content.append({"type": "text", "text": question.format(n=len(frames))})
        messages.append({"role": "user", "content": content})
        return messages

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0})
        messages = self.build_messages(crops, params)
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        logp = self.torch.log_softmax(logits, dim=-1)
        ly = self.torch.logsumexp(logp[self.yes_ids], 0)
        ln = self.torch.logsumexp(logp[self.no_ids], 0)
        p_yes_no = float(self.torch.exp(ly) + self.torch.exp(ln))  # mass on a valid answer
        p_pain = float(self.torch.sigmoid(ly - ln))
        return ClipScore(
            p_pain=p_pain,
            extra={"n_frames": len(crops), "answer_mass": round(p_yes_no, 4),
                   "n_tokens": int(inputs["input_ids"].shape[1])},
        )

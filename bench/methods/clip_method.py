"""CLIP (and SigLIP) zero-shot methods. Set ``model_id`` to a SigLIP checkpoint to use SigLIP.

* ``clip``        – configurable prompt sets per class (pain / calm / not_assessable),
                    frame scores aggregated over the clip.
* ``clip_legacy`` – the exact decision logic of the Önálló labor prototype
                    (npass_face_clip.van_fajdalom): sleep gate, then pain prompt with a
                    0.40 threshold. Kept as the baseline the new configs are compared to.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from .base import ClipScore, Method, aggregate, register

CLASSES = ("pain", "calm", "not_assessable")


def _features(out):
    """Projected embeddings from get_*_features across transformers versions."""
    import torch

    if torch.is_tensor(out):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, key, None)
        if val is not None:
            return val
    return out[0]


class _ClipBackbone:
    _cache: dict[tuple[str, str], "_ClipBackbone"] = {}

    def __init__(self, model_id: str, device: str):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        # SigLIP / SigLIP 2 share the dual-encoder interface (get_image_features / get_text_features)
        # but were trained with a sigmoid loss, fixed-length (64-token) text padding and their own
        # processors, so they are loaded through the Auto classes.
        self.is_siglip = "siglip" in model_id.lower()
        if self.is_siglip:
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        else:
            from transformers import CLIPModel, CLIPProcessor

            self.processor = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        # For SigLIP the learned bias is the same for every prompt, so it cancels in the softmax
        # over prompts used below; only the scale matters.
        self.logit_scale = float(self.model.logit_scale.exp().item())
        self._text_cache: dict[tuple[str, ...], np.ndarray] = {}
        self._img_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.last_hit = False  # True when the last image_emb came from the cache (timing!)

    @classmethod
    def get(cls, model_id: str, device: str) -> "_ClipBackbone":
        key = (model_id, device)
        if key not in cls._cache:
            cls._cache[key] = cls(model_id, device)
        return cls._cache[key]

    def text_emb(self, prompts: tuple[str, ...]) -> np.ndarray:
        if prompts not in self._text_cache:
            with self.torch.no_grad():
                if self.is_siglip:
                    inp = self.processor(text=[t.lower() for t in prompts], return_tensors="pt",
                                         padding="max_length", max_length=64, truncation=True).to(self.device)
                else:
                    inp = self.processor(text=list(prompts), return_tensors="pt", padding=True).to(self.device)
                emb = _features(self.model.get_text_features(**inp))
                emb = emb / emb.norm(dim=-1, keepdim=True)
            self._text_cache[prompts] = emb.cpu().numpy()
        return self._text_cache[prompts]

    def image_emb(self, images: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """Embeddings of the crops; identical crops (other prompt configs) hit a small cache."""
        h = hashlib.blake2b(digest_size=16)
        for im in images:
            h.update(str(im.shape).encode())
            h.update(np.ascontiguousarray(im).data)
        key = h.hexdigest()
        self.last_hit = key in self._img_cache
        if self.last_hit:
            self._img_cache.move_to_end(key)
            return self._img_cache[key]
        emb = self._embed_images(images, batch)
        self._img_cache[key] = emb
        if len(self._img_cache) > 32:
            self._img_cache.popitem(last=False)
        return emb

    def _embed_images(self, images: list[np.ndarray], batch: int) -> np.ndarray:
        outs = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch):
                inp = self.processor(images=images[i : i + batch], return_tensors="pt").to(self.device)
                emb = _features(self.model.get_image_features(**inp))
                outs.append((emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def probs(self, img_emb: np.ndarray, prompts: tuple[str, ...]) -> np.ndarray:
        """Softmax over prompts, shape (n_images, n_prompts)."""
        logits = self.logit_scale * img_emb @ self.text_emb(prompts).T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


def class_probs(probs: np.ndarray, owners: list[str]) -> dict[str, np.ndarray]:
    """Sum prompt probabilities per class (prompt ensembling)."""
    return {c: probs[:, [i for i, o in enumerate(owners) if o == c]].sum(axis=1) for c in set(owners)}


def flatten_prompts(prompts: dict) -> tuple[tuple[str, ...], list[str]]:
    texts, owners = [], []
    for cls in CLASSES:
        for t in prompts.get(cls, []) or []:
            texts.append(t)
            owners.append(cls)
    if "pain" not in owners or "calm" not in owners:
        raise ValueError("prompt set needs at least one 'pain' and one 'calm' prompt")
    unknown = set(prompts) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown prompt classes: {sorted(unknown)}")
    return tuple(texts), owners


@register("clip")
class ClipMethod(Method):
    name = "clip"

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.bb = _ClipBackbone.get(model_id, device)

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0})
        texts, owners = flatten_prompts(params["prompts"])
        cp = class_probs(self.bb.probs(self.bb.image_emb(crops), texts), owners)
        p_pain_frames = cp["pain"] / (cp["pain"] + cp["calm"])  # pain vs calm, given assessable
        how = params.get("aggregation", "mean")
        p_na = aggregate(cp["not_assessable"].tolist(), "mean") if "not_assessable" in cp else None
        return ClipScore(
            p_pain=aggregate(p_pain_frames.tolist(), how),
            p_na=p_na,
            extra={"n_frames": len(crops), "cached": self.bb.last_hit,
                   "frame_p_pain": [round(float(v), 4) for v in p_pain_frames]},
        )


@register("clip_legacy")
class ClipLegacyMethod(Method):
    """Önlab prototype logic, unchanged prompts and threshold."""

    name = "clip_legacy"
    SLEEP = ("Sleeping baby", "Awake baby", "the eyes are not visible")
    PAIN = (
        "a baby's face showing intense pain or distress",
        "a baby's face showing a neutral expression",
        "a baby's face showing happiness or a smile",
    )

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.bb = _ClipBackbone.get(model_id, device)

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0})
        thr = float(params.get("pain_prob_threshold", 0.40))
        emb = self.bb.image_emb(crops)
        ps, pp = self.bb.probs(emb, self.SLEEP), self.bb.probs(emb, self.PAIN)
        asleep = ps[:, 0] > ps[:, 1]
        is_pain = (~asleep) & (pp[:, 0] > pp[:, 1]) & (pp[:, 0] > pp[:, 2]) & (pp[:, 0] > thr)
        # Continuous score for ranking metrics: pain prompt probability, 0 when asleep.
        score = np.where(asleep, 0.0, pp[:, 0])
        frac_pain = float(is_pain.mean())
        return ClipScore(
            p_pain=aggregate(score.tolist(), params.get("aggregation", "mean")),
            label="pain" if frac_pain >= 0.5 else "calm",
            extra={"n_frames": len(crops), "cached": self.bb.last_hit,
                   "frac_asleep": float(asleep.mean()), "frac_pain": frac_pain},
        )

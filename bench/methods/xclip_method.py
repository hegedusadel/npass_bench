"""X-CLIP zero-shot video method (video counterpart of CLIP).

X-CLIP encodes a fixed number of frames together (8 for xclip-base-patch32),
so it scores the whole clip at once instead of frame by frame.
"""

from __future__ import annotations

import numpy as np

from .base import ClipScore, Method, register
from .clip_method import class_probs, flatten_prompts


def pick_frames(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    """Evenly spaced n frames; repeats frames when the clip is shorter."""
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


@register("xclip")
class XClipMethod(Method):
    name = "xclip"
    frame_based = False

    def __init__(self, model_id: str = "microsoft/xclip-base-patch32", device: str = "cpu"):
        import torch
        from transformers import XCLIPModel, XCLIPProcessor

        self.torch = torch
        self.device = torch.device(device)
        self.processor = XCLIPProcessor.from_pretrained(model_id)
        self.model = XCLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.num_frames = int(self.model.config.vision_config.num_frames)

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0})
        texts, owners = flatten_prompts(params["prompts"])
        video = pick_frames(crops, self.num_frames)
        with self.torch.no_grad():
            inp = self.processor(text=list(texts), videos=video, return_tensors="pt", padding=True).to(self.device)
            probs = self.model(**inp).logits_per_video.softmax(dim=1).cpu().numpy()
        cp = class_probs(probs, owners)
        p_pain = float(cp["pain"][0] / (cp["pain"][0] + cp["calm"][0]))
        p_na = float(cp["not_assessable"][0]) if "not_assessable" in cp else None
        return ClipScore(p_pain=p_pain, p_na=p_na, extra={"n_frames": len(crops), "n_model_frames": self.num_frames})

"""Ablation of the Önlab CLIP prototype: is its sleep gate the reason for the low score?

``clip_legacy_ablation`` is the unchanged prototype (``clip_legacy``) with one switch:
  sleep_gate: true   exactly the prototype (frames judged "asleep" get score 0)
  sleep_gate: false  the same pain prompts and score, without the sleep gate
Everything else (prompts, model, crops) is identical, so the difference isolates the gate.
"""

from __future__ import annotations

import numpy as np

from .base import ClipScore, aggregate, register
from .clip_method import ClipLegacyMethod


@register("clip_legacy_ablation")
class ClipLegacyAblation(ClipLegacyMethod):
    name = "clip_legacy_ablation"

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        if not crops:
            return ClipScore(float("nan"), extra={"n_frames": 0})
        gate = str(params.get("sleep_gate", True)).lower() in ("true", "1", "yes")
        emb = self.bb.image_emb(crops)
        ps, pp = self.bb.probs(emb, self.SLEEP), self.bb.probs(emb, self.PAIN)
        asleep = ps[:, 0] > ps[:, 1]
        score = np.where(asleep, 0.0, pp[:, 0]) if gate else pp[:, 0]
        return ClipScore(
            p_pain=aggregate(score.tolist(), params.get("aggregation", "mean")),
            extra={"n_frames": len(crops), "sleep_gate": gate, "frac_asleep": float(asleep.mean())},
        )

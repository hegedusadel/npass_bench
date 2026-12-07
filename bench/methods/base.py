"""Common interface for every pain-assessment method."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class ClipScore:
    """Result of one method on one clip.

    p_pain: continuous pain score in [0, 1] (higher = more pain); NaN if the
        method could not score the clip (e.g. no face region in any frame).
    p_na: optional probability that the clip is not assessable.
    label: optional hard decision made by the method itself (legacy rules);
        otherwise thresholds are applied later, in the analysis step.
    """

    p_pain: float
    p_na: Optional[float] = None
    label: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


class Method:
    """A method scores a list of RGB face crops (one clip) with given params.

    Heavy resources (model weights) are loaded once in ``__init__``; ``params``
    holds everything that the calibration grid varies (prompts, aggregation …).
    """

    name = "base"
    frame_based = True  # False: the method needs the whole clip at once (video models)

    def score_clip(self, crops: list[np.ndarray], params: dict) -> ClipScore:
        raise NotImplementedError


def aggregate(values: list[float], how: str = "mean") -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    if how == "mean":
        return float(arr.mean())
    if how == "max":
        return float(arr.max())
    if how == "median":
        return float(np.median(arr))
    if how.startswith("top"):  # e.g. "top25": mean of the highest 25 %
        q = float(how[3:]) / 100.0
        k = max(1, int(round(len(arr) * q)))
        return float(np.sort(arr)[-k:].mean())
    raise ValueError(f"unknown aggregation {how!r}")


_REGISTRY: dict[str, Callable[..., Method]] = {}


def register(name: str):
    def deco(factory):
        _REGISTRY[name] = factory
        return factory

    return deco


def create_method(name: str, **init_kwargs) -> Method:
    if name not in _REGISTRY:
        # Import lazily so torch/transformers are only needed by the methods in use.
        from . import clip_method, landmark_method, vlm_method, xclip_method  # noqa: F401
    if name not in _REGISTRY:
        raise ValueError(f"unknown method {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**init_kwargs)

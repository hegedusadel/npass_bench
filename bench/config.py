"""Experiment config: expands parameter grids into concrete configurations."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RUNNER_PARAMS = {"pad_ratio"}  # handled by the runner (cropping), not by the method


@dataclass
class RunConfig:
    config_id: str
    run_name: str
    method: str
    init: dict  # model_id, device … (shared resources)
    params: dict  # per-config parameters passed to Method.score_clip
    pad_ratio: float = 0.45
    labels: dict = field(default_factory=dict)  # short human-readable grid values


def _short(v) -> str:
    return v if isinstance(v, str) else repr(v)


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(Path(path).resolve())
    return cfg


def expand_runs(cfg: dict) -> list[RunConfig]:
    prompt_sets = cfg.get("prompt_sets", {}) or {}
    device = cfg.get("device", "cpu")
    out: list[RunConfig] = []
    for run in cfg["runs"]:
        name = run.get("name", run["method"])
        base_params = dict(run.get("params", {}) or {})
        grid = dict(run.get("grid", {}) or {})
        keys = list(grid)
        combos = itertools.product(*[grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]) if keys else [()]
        init = {"device": device}
        if run.get("model_id"):
            init["model_id"] = run["model_id"]
        init.update(run.get("init", {}) or {})  # extra constructor arguments (dtype, exemplar_dir …)
        for combo in combos:
            values = dict(zip(keys, combo))
            params = {**base_params, **values}
            pad = float(params.pop("pad_ratio", run.get("pad_ratio", 0.45)))
            labels = {k: _short(v) for k, v in values.items()}
            if isinstance(params.get("prompts"), str):
                set_name = params["prompts"]
                if set_name not in prompt_sets:
                    raise ValueError(f"run {name!r}: unknown prompt set {set_name!r}")
                params["prompts"] = prompt_sets[set_name]
            if isinstance(params.get("question"), str) and params["question"] in (cfg.get("questions") or {}):
                params["question"] = cfg["questions"][params["question"]]
            cid = name + "".join(f"|{k}={v}" for k, v in labels.items())
            out.append(RunConfig(cid, name, run["method"], init, params, pad, labels))
    ids = [r.config_id for r in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate config ids: give the runs distinct names")
    return out

"""Summaries of a scores.csv: one row per configuration."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .metrics import binary_report, otsu_threshold, roc_auc


def summarize(scores: pd.DataFrame, fixed_threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    for cid, df in scores.groupby("config_id", sort=False):
        lab = df[df["label"].isin(["pain", "calm"])]
        valid = lab[np.isfinite(lab["p_pain"])]
        y = (valid["label"] == "pain").to_numpy()
        s = valid["p_pain"].to_numpy(dtype=float)

        seg = valid.groupby("segment_id").agg(label=("label", "first"), p=("p_pain", "mean"))
        row = {
            "config_id": cid,
            "run_name": df["run_name"].iloc[0],
            "method": df["method"].iloc[0],
            "n_clips": len(lab),
            "coverage": len(valid) / len(lab) if len(lab) else np.nan,
            "clip_auc": roc_auc(y, s),
            "segment_auc": roc_auc((seg["label"] == "pain").to_numpy(), seg["p"].to_numpy()),
            "mean_p_pain_pain": float(s[y].mean()) if y.any() else np.nan,
            "mean_p_pain_calm": float(s[~y].mean()) if (~y).any() else np.nan,
        }
        row["separation"] = row["mean_p_pain_pain"] - row["mean_p_pain_calm"]

        thr_otsu = otsu_threshold(s)
        for tag, pred in (
            ("fixed", s >= fixed_threshold),
            ("otsu", s >= thr_otsu),
        ):
            rep = binary_report(y, pred)
            row[f"{tag}_balanced_acc"] = rep["balanced_acc"]
            row[f"{tag}_f1"] = rep["f1"]
            row[f"{tag}_false_alarm"] = 1 - rep["specificity"] if np.isfinite(rep["specificity"]) else np.nan
        row["otsu_threshold"] = thr_otsu
        if valid["method_label"].notna().any():
            rep = binary_report(y, (valid["method_label"] == "pain").to_numpy())
            row["own_balanced_acc"] = rep["balanced_acc"]
            row["own_f1"] = rep["f1"]
            row["own_false_alarm"] = 1 - rep["specificity"] if np.isfinite(rep["specificity"]) else np.nan

        na = df[df["label"] == "not_assessable"]
        if len(na) and df["p_na"].notna().any():
            row["mean_p_na_on_na"] = float(na["p_na"].mean())
            row["mean_p_na_on_assessable"] = float(lab["p_na"].mean())

        if "extra" in df and df["extra"].astype(str).str.contains("n_detected").any():
            ex = df["extra"].map(lambda e: json.loads(e) if isinstance(e, str) and e.startswith("{") else {})
            nd = ex.map(lambda e: e.get("n_detected", 0)).sum()
            nf = ex.map(lambda e: e.get("n_frames", 0)).sum()
            row["landmark_detect_rate"] = nd / nf if nf else np.nan
        frames = df["n_frames"].replace(0, np.nan)
        # Timing only from clips whose image embeddings were really computed (not cache hits).
        timed = df[~df["cached"].astype(bool)] if "cached" in df else df
        if timed.empty:  # every clip shared embeddings with another config
            row["sec_per_clip_method"] = row["sec_per_frame_method"] = np.nan
        else:
            row["sec_per_clip_method"] = float(timed["time_method_s"].mean())
            row["sec_per_frame_method"] = float((timed["time_method_s"] / timed["n_frames"].replace(0, np.nan)).mean())
        row["sec_per_frame_roi"] = float((df["time_roi_s"] / frames).mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    # Configs that only reused cached embeddings get the timing of their method.
    if "cached" in scores:
        fresh = scores[~scores["cached"].astype(bool)]
        per_method = (fresh["time_method_s"] / fresh["n_frames"].replace(0, np.nan)).groupby(fresh["method"]).mean()
        out["sec_per_frame_method"] = out["sec_per_frame_method"].fillna(out["method"].map(per_method))
    return out.sort_values(["clip_auc", "segment_auc"], ascending=False, na_position="last").reset_index(drop=True)

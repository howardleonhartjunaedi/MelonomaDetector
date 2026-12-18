"""Paired, lesion-grouped bootstrap comparison of two models' validation scores (aggregate output only).

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\compare_models.py
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import PRIVATE, REPORTS, average_precision_score, manifest, roc_auc_score  # noqa: E402

A, B = ("resnet18_baseline", "baseline_val_scores.csv"), ("yolo26n_cls", "yolo_val_scores.csv")


def load(f):
    return {r["image_id"]: float(r["score"]) for r in csv.DictReader(open(PRIVATE / f))}


def main():
    man = manifest()
    sa, sb = load(A[1]), load(B[1])
    ids = sorted(sa)
    assert set(ids) == set(sb), "models scored different images"
    y = np.array([man[i]["label"] == "mel" for i in ids], dtype=int)
    a = np.array([sa[i] for i in ids]); b = np.array([sb[i] for i in ids])
    g = np.array([man[i]["group"] for i in ids])
    uniq = np.unique(g); idx = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(42)
    d_auc, d_ap = [], []
    for _ in range(2000):
        ix = np.concatenate([idx[k] for k in rng.choice(uniq, len(uniq), replace=True)])
        if y[ix].min() == y[ix].max():
            continue
        d_auc.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
        d_ap.append(average_precision_score(y[ix], a[ix]) - average_precision_score(y[ix], b[ix]))
    d_auc, d_ap = np.array(d_auc), np.array(d_ap)
    out = {
        "comparison": f"{A[0]} minus {B[0]}, validation split, paired lesion-grouped bootstrap (2000)",
        "auroc_difference": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
        "auroc_difference_ci95": [round(float(np.percentile(d_auc, q)), 4) for q in (2.5, 97.5)],
        "auroc_share_of_resamples_favouring_A": round(float((d_auc > 0).mean()), 4),
        "pr_auc_difference": round(float(average_precision_score(y, a) - average_precision_score(y, b)), 4),
        "pr_auc_difference_ci95": [round(float(np.percentile(d_ap, q)), 4) for q in (2.5, 97.5)],
        "caveat": "both models selected on val; confirm on the locked test split before claiming superiority",
    }
    (REPORTS / "compare_resnet18_vs_yolo26n_val.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

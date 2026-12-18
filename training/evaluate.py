"""Evaluate melanoma scores on a split, with lesion-grouped bootstrap CIs.

Two modes:
  score : run a YOLO classification checkpoint over a split and write per-image scores (private dir)
  report: compute metrics from a scores CSV (image_id, score) - same code for every model

The threshold is chosen on VALIDATION only (target sensitivity, default 0.90) and saved; test evaluation
requires --unlock-test and reuses the saved validation threshold.

Raw scores are scores, not probabilities: calibration has not been evaluated.

Usage:
  py = "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe"
  & $py -I training\\evaluate.py score  --weights <best.pt> --split val --out yolo_val_scores.csv
  & $py -I training\\evaluate.py report --scores yolo_val_scores.csv --split val --name yolo26n_cls
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


# NumPy implementations (scikit-learn's compiled DLLs are blocked by Windows Smart App Control here).
def roc_auc_score(y, s):
    """AUROC via the Mann-Whitney U statistic with average ranks for ties."""
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision_score(y, s):
    """Average precision (step-wise PR-AUC, same definition as scikit-learn)."""
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort"); y, s = y[order], s[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(y) - 1]
    tps = np.cumsum(y)[idx]; fps = (idx + 1) - tps
    precision = tps / (tps + fps); recall = tps / y.sum()
    recall_prev = np.r_[0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
PRIVATE = WORK / "private"
ROOTS = {"train": WORK / "data" / "ham_cls", "val": WORK / "data" / "ham_cls",
         "test": WORK / "data" / "ham_cls_test_LOCKED"}
REPORTS = Path(__file__).resolve().parent / "reports"
N_BOOT = 2000
SEED = 42


def manifest():
    return {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split_manifest.csv", encoding="utf-8"))}


# ------------------------------------------------------------------ scoring
def score(weights: str, split: str, out: str) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    model = YOLO(weights)
    mel_idx = [k for k, v in model.names.items() if v == "mel"]
    assert len(mel_idx) == 1, model.names
    files = sorted((ROOTS[split] / split).rglob("*.jpg"))
    rows = []
    # a list source is processed as ONE batch by Ultralytics, so feed fixed-size chunks (4 GB VRAM)
    for i in range(0, len(files), 32):
        chunk = [str(f) for f in files[i:i + 32]]
        for r in model.predict(source=chunk, imgsz=224, device=0, verbose=False):
            rows.append((Path(r.path).stem, float(r.probs.data[mel_idx[0]])))
    assert len(rows) == len(files), (len(rows), len(files))
    with open(PRIVATE / out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "score"])
        w.writerows(rows)
    print(f"scored {len(rows)} images -> {PRIVATE / out}")


# ------------------------------------------------------------------ metrics
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def confusion(y, s, thr):
    pred = s >= thr
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return tp, fn, tn, fp


def rates(tp, fn, tn, fp):
    def frac(k, n):
        return {"value": round(k / n, 4) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}
    return {"sensitivity": frac(tp, tp + fn), "specificity": frac(tn, tn + fp),
            "precision": frac(tp, tp + fp), "false_negative_rate": frac(fn, tp + fn),
            "false_positive_rate": frac(fp, tn + fp), "missed_melanomas": fn}


def boot_ci(y, s, groups, fn, n=N_BOOT):
    """Lesion-grouped bootstrap: resample whole groups."""
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by[g] for g in pick])
        if y[ix].min() == y[ix].max():
            continue
        vals.append(fn(y[ix], s[ix]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def threshold_for_sensitivity(y, s, target):
    """Highest threshold whose sensitivity >= target (fewest false positives at that sensitivity)."""
    pos = np.sort(s[y == 1])[::-1]
    k = math.ceil(target * len(pos))
    return float(pos[k - 1])


def report(scores_csv: str, split: str, name: str, target_sens: float, unlock: bool) -> None:
    if split == "test" and not unlock:
        sys.exit("test split is locked: pass --unlock-test only after the evaluation plan is fixed")
    man = manifest()
    rows = list(csv.DictReader(open(PRIVATE / scores_csv)))
    ids = [r["image_id"] for r in rows]
    assert all(man[i]["split"] == split for i in ids), "scores contain images from another split"
    expected = sum(1 for m in man.values() if m["split"] == split)
    assert len(ids) == expected == len(set(ids)), (len(ids), expected)

    y = np.array([man[i]["label"] == "mel" for i in ids], dtype=int)
    s = np.array([float(r["score"]) for r in rows])
    g = np.array([man[i]["group"] for i in ids])

    thr_file = REPORTS / f"threshold_{name}.json"
    if split == "val":
        thr = threshold_for_sensitivity(y, s, target_sens)
        thr_file.write_text(json.dumps({"model": name, "threshold": thr, "chosen_on": "val",
                                        "rule": f"highest threshold with val sensitivity >= {target_sens}"}, indent=2))
    else:
        thr = json.loads(thr_file.read_text())["threshold"]

    tp, fn, tn, fp = confusion(y, s, thr)
    # lesion level: a lesion is flagged if any of its images is flagged (max score)
    les_score, les_y = defaultdict(float), {}
    for i, sc in zip(ids, s):
        lid = man[i]["lesion_id"]
        les_score[lid] = max(les_score[lid], sc)
        les_y[lid] = int(man[i]["label"] == "mel")
    ly = np.array([les_y[k] for k in les_score]); ls = np.array(list(les_score.values()))

    # false positives / negatives by diagnosis (benign mimics + other malignancies)
    pred = s >= thr
    fp_by_dx = Counter(man[i]["diagnosis"] for i, p, t in zip(ids, pred, y) if p and not t)
    n_by_dx = Counter(man[i]["diagnosis"] for i in ids)
    hand = [k for k, i in enumerate(ids) if man[i]["localization"] == "hand"]

    out = {
        "model": name, "split": split,
        "endpoint": "mel vs other, dermoscopy, mixed body sites (HAM10000); not hand/nail/phone/tone",
        "caveats": ["no patient-level separation (synthetic patient IDs in source)",
                    "checkpoint and threshold both selected on val, so val metrics are optimistic",
                    "scores are uncalibrated; not probabilities",
                    "no image-quality gate yet: abstentions = 0 by construction"],
        "images": int(len(y)), "melanoma_images": int(y.sum()),
        "lesions": int(len(ly)), "melanoma_lesions": int(ly.sum()),
        "threshold": round(thr, 6), "threshold_rule": f"val sensitivity >= {target_sens}",
        "auroc": {"value": round(float(roc_auc_score(y, s)), 4), "ci95_lesion_bootstrap": boot_ci(y, s, g, roc_auc_score)},
        "pr_auc": {"value": round(float(average_precision_score(y, s)), 4), "prevalence": round(float(y.mean()), 4),
                   "ci95_lesion_bootstrap": boot_ci(y, s, g, average_precision_score)},
        "image_level": rates(tp, fn, tn, fp),
        "lesion_level": rates(*confusion(ly, ls, thr)),
        "abstentions": {"k": 0, "n": int(len(y)), "note": "no quality gate implemented"},
        "false_positive_images_by_diagnosis": {dx: {"fp": fp_by_dx.get(dx, 0), "n": n_by_dx[dx]}
                                               for dx in sorted(n_by_dx) if dx != "mel"},
        "hand_site": {"images": len(hand), "melanoma_images": int(y[hand].sum()) if hand else 0,
                      "note": "insufficient evidence - no metric reported"},
        "skin_tone": "not reported: source tone labels are image-derived estimates, not documented",
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"eval_{name}_{split}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score"); a.add_argument("--weights", required=True)
    a.add_argument("--split", default="val", choices=["val", "test"]); a.add_argument("--out", required=True)
    a.add_argument("--unlock-test", action="store_true")
    b = sub.add_parser("report"); b.add_argument("--scores", required=True)
    b.add_argument("--split", default="val", choices=["val", "test"]); b.add_argument("--name", required=True)
    b.add_argument("--target-sensitivity", type=float, default=0.90); b.add_argument("--unlock-test", action="store_true")
    args = ap.parse_args()
    if args.cmd == "score":
        if args.split == "test" and not args.unlock_test:
            sys.exit("test split is locked: pass --unlock-test only after the evaluation plan is fixed")
        score(args.weights, args.split, args.out)
    else:
        report(args.scores, args.split, args.name, args.target_sensitivity, args.unlock_test)


if __name__ == "__main__":
    main()

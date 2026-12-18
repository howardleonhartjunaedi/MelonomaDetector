"""Evaluate the 3-class model (mel / other / normal) on validation.

Reported separately, so nothing is inflated by the easy normal-skin images:
 1. Melanoma vs other LESIONS (HAM10000 lesion images only) using the mel score -> directly comparable to
    the 2-class runs (same images, same threshold rule, same metric code).
 2. Normal skin (ISIC/MSKCC): share recognised as normal, share whose mel score crosses the threshold,
    broken down by DOCUMENTED Fitzpatrick type, with Wilson CIs and patient counts.
 3. Lesions called "normal" (a lesion the model would wave through as plain skin), by diagnosis.

Usage:
  py = "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe"
  & $py -I training\\evaluate3.py score --weights <best.pt>
  & $py -I training\\evaluate3.py report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (REPORTS, WORK, average_precision_score, boot_ci, confusion,  # noqa: E402
                      rates, roc_auc_score, threshold_for_sensitivity, wilson)

PRIVATE = WORK / "private"
ROOT = WORK / "data" / "skin3_cls"
NAME = "yolo26n_cls_3class"
SCORES = "yolo3_val_scores.csv"


def tta_views(im):
    """Test-time augmentation: original, horizontal flip, vertical flip, 90° rotation (dermoscopy has no 'up')."""
    from PIL import Image
    return [im, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            im.transpose(Image.Transpose.ROTATE_90)]


def predict_probs(model, files, imgsz=224, tta=False):
    """Class probabilities per file (averaged over TTA views if tta). Chunked: Ultralytics runs a list as one batch."""
    from PIL import Image
    out = []
    for i in range(0, len(files), 8 if tta else 32):
        chunk = files[i:i + (8 if tta else 32)]
        if tta:
            views = [v for f in chunk for v in tta_views(Image.open(f).convert("RGB"))]
            res = model.predict(source=views, imgsz=imgsz, device=0, verbose=False)
            for j in range(len(chunk)):
                out.append(np.mean([r.probs.data.cpu().numpy() for r in res[4 * j:4 * j + 4]], axis=0))
        else:
            for r in model.predict(source=[str(f) for f in chunk], imgsz=imgsz, device=0, verbose=False):
                out.append(r.probs.data.cpu().numpy())
    return out


def score(weights: str, imgsz: int = 224, tta: bool = False) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    model = YOLO(weights)
    names = model.names
    files = sorted((ROOT / "val").rglob("*.jpg"))
    rows = [{"image_id": f.stem, **{f"p_{names[k]}": round(float(v), 6) for k, v in enumerate(p)}}
            for f, p in zip(files, predict_probs(model, files, imgsz, tta))]
    assert len(rows) == len(files)
    with open(PRIVATE / SCORES, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"scored {len(rows)} validation images -> {PRIVATE / SCORES}")


def frac(k, n):
    return {"value": round(k / n, 4) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}


def report(target_sens: float) -> None:
    man = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split3_manifest.csv", encoding="utf-8"))}
    rows = list(csv.DictReader(open(PRIVATE / SCORES)))
    assert all(man[r["image_id"]]["split"] == "val" for r in rows)
    assert len(rows) == sum(1 for m in man.values() if m["split"] == "val")
    classes = [k[2:] for k in rows[0] if k.startswith("p_")]

    def pred(r):
        return max(classes, key=lambda c: float(r["p_" + c]))

    # ---- 1. melanoma vs other lesions (HAM lesion images only) ----
    les = [r for r in rows if man[r["image_id"]]["label"] in ("mel", "other")]
    y = np.array([man[r["image_id"]]["label"] == "mel" for r in les], dtype=int)
    s = np.array([float(r["p_mel"]) for r in les])
    g = np.array([man[r["image_id"]]["group"] for r in les])
    thr = threshold_for_sensitivity(y, s, target_sens)
    (REPORTS / f"threshold_{NAME}.json").write_text(json.dumps(
        {"model": NAME, "threshold": thr, "chosen_on": "val (HAM lesion images only)",
         "rule": f"highest threshold with val sensitivity >= {target_sens}"}, indent=2))
    tp, fn, tn, fp = confusion(y, s, thr)
    fp_dx = Counter(man[r["image_id"]]["diagnosis"] for r, sc, t in zip(les, s, y) if sc >= thr and not t)
    n_dx = Counter(man[r["image_id"]]["diagnosis"] for r in les)

    # ---- 2. normal skin by documented Fitzpatrick ----
    nor = [r for r in rows if man[r["image_id"]]["label"] == "normal"]
    by_fitz = defaultdict(list)
    for r in nor:
        by_fitz[man[r["image_id"]]["fitzpatrick"]].append(r)

    def normal_block(rs):
        pats = {man[r["image_id"]]["patient_id"] for r in rs}
        return {"images": len(rs), "patients": len(pats),
                "recognised_as_normal": frac(sum(pred(r) == "normal" for r in rs), len(rs)),
                "mel_score_above_threshold": frac(sum(float(r["p_mel"]) >= thr for r in rs), len(rs))}

    # ---- 3. lesions predicted as normal skin ----
    les_as_normal = Counter(man[r["image_id"]]["diagnosis"] for r in les if pred(r) == "normal")

    out = {
        "model": NAME, "split": "val",
        "endpoint": "3-class (mel / other lesion / normal skin), dermoscopy; not hand/nail/phone performance",
        "caveats": ["no patient-level separation for HAM10000 (synthetic patient IDs)",
                    "checkpoint and threshold selected on val -> optimistic",
                    "normal skin comes from a different institution and camera setup (6000x4000 vs 600x450): "
                    "'normal' may be partly recognised by source rather than by the absence of a lesion",
                    "only 2 patients per Fitzpatrick type in val: tone results are insufficient evidence for claims",
                    "scores uncalibrated; no quality gate (abstentions = 0)"],
        "melanoma_vs_other_lesions": {
            "images": int(len(y)), "melanoma_images": int(y.sum()), "threshold": round(thr, 6),
            "auroc": {"value": round(float(roc_auc_score(y, s)), 4), "ci95_lesion_bootstrap": boot_ci(y, s, g, roc_auc_score)},
            "pr_auc": {"value": round(float(average_precision_score(y, s)), 4), "prevalence": round(float(y.mean()), 4),
                       "ci95_lesion_bootstrap": boot_ci(y, s, g, average_precision_score)},
            "image_level": rates(tp, fn, tn, fp),
            "false_positive_images_by_diagnosis": {k: {"fp": fp_dx.get(k, 0), "n": n_dx[k]} for k in sorted(n_dx) if k != "mel"},
        },
        "normal_skin_overall": normal_block(nor),
        "normal_skin_by_fitzpatrick": {k: normal_block(v) for k, v in sorted(by_fitz.items())},
        "lesion_images_predicted_normal": {"total": sum(les_as_normal.values()), "of": len(les),
                                           "by_diagnosis": dict(sorted(les_as_normal.items()))},
        "confusion_matrix_argmax": {t: dict(Counter(pred(r) for r in rows if man[r["image_id"]]["label"] == t))
                                    for t in ("mel", "other", "normal")},
    }
    # same shape keys the dashboard/website already read
    out["auroc"] = out["melanoma_vs_other_lesions"]["auroc"]
    out["pr_auc"] = out["melanoma_vs_other_lesions"]["pr_auc"]
    out["image_level"] = out["melanoma_vs_other_lesions"]["image_level"]
    (REPORTS / f"eval_{NAME}_val.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main():
    global NAME, SCORES
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score"); a.add_argument("--weights", required=True)
    a.add_argument("--imgsz", type=int, default=224); a.add_argument("--tta", action="store_true")
    b = sub.add_parser("report"); b.add_argument("--target-sensitivity", type=float, default=0.90)
    for p in (a, b):
        p.add_argument("--name", default=NAME, help="model name used in report/threshold/score file names")
    args = ap.parse_args()
    if args.name != NAME:
        NAME, SCORES = args.name, f"{args.name}_val_scores.csv"
    score(args.weights, args.imgsz, args.tta) if args.cmd == "score" else report(args.target_sensitivity)


if __name__ == "__main__":
    main()

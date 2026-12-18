"""Evaluate a 3-class checkpoint on the combined VALIDATION split, reported SEPARATELY per modality:
  - dermoscopy lesions (HAM10000): melanoma vs other lesions   (comparable with runs 1-4)
  - clinical photos (ISIC close-ups incl. PAD-UFES-20 smartphone): melanoma vs other lesions
  - normal skin (dermoscopy): recognised as normal / flagged
One threshold is used for deployment: the LOWER of the two per-modality thresholds that each reach >= 90%
validation sensitivity, so neither modality falls below 90% sensitivity on validation.

Usage:
  & $py -I training\\evaluate4.py --weights <pt> --name <eval name> [--imgsz 224] [--tta]
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (REPORTS, WORK, average_precision_score, boot_ci, confusion, rates,  # noqa: E402
                      roc_auc_score, threshold_for_sensitivity, wilson)
from evaluate3 import predict_probs  # noqa: E402

PRIVATE = WORK / "private"
VAL = WORK / "data" / "skin4_cls" / "val"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=224); ap.add_argument("--tta", action="store_true")
    ap.add_argument("--target-sensitivity", type=float, default=0.90)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--unlock-test", action="store_true", help="required for the one-time final test")
    a = ap.parse_args()
    if a.split == "test":
        if not a.unlock_test:
            sys.exit("test split is locked: pass --unlock-test only for the single final evaluation")
        if (REPORTS / f"eval_{a.name}_test.json").exists():
            sys.exit(f"final test for {a.name} was already run; it is run once only (see eval_{a.name}_test.json)")
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    model = YOLO(a.weights); idx = {v: k for k, v in model.names.items()}
    man = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split4_manifest.csv", encoding="utf-8"))}
    root = WORK / "data" / "skin4_cls_test_LOCKED" / "test" if a.split == "test" else VAL
    files = sorted(root.rglob("*.jpg"))
    assert files and all(man[f.stem]["split"] == a.split for f in files)
    P = np.array(predict_probs(model, files, a.imgsz, a.tta))
    with open(PRIVATE / f"{a.name}_{a.split}4_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id"] + [f"p_{model.names[k]}" for k in range(P.shape[1])])
        for f, p in zip(files, P):
            w.writerow([f.stem] + [round(float(v), 6) for v in p])

    def subset(mod):
        ix = [i for i, f in enumerate(files) if man[f.stem]["modality"] == mod and man[f.stem]["label"] in ("mel", "other")]
        y = np.array([man[files[i].stem]["label"] == "mel" for i in ix], dtype=int)
        s = P[ix, idx["mel"]]
        g = np.array([man[files[i].stem]["group"] for i in ix])
        dx = [man[files[i].stem]["diagnosis"] for i in ix]
        return y, s, g, dx

    per = {m: subset(m) for m in ("dermoscopy", "clinical")}
    if a.split == "test":  # FROZEN threshold from validation; never re-tuned on test
        thr = json.loads((REPORTS / f"threshold_{a.name}.json").read_text())["threshold"]
    else:
        thr_each = {m: threshold_for_sensitivity(y, s, a.target_sensitivity) for m, (y, s, g, dx) in per.items()}
        thr = min(thr_each.values())
        (REPORTS / f"threshold_{a.name}.json").write_text(json.dumps({
            "model": a.name, "threshold": thr, "chosen_on": "val",
            "rule": f"min over modalities of the highest threshold with val sensitivity >= {a.target_sensitivity}",
            "per_modality": thr_each}, indent=2))

    out = {"model": a.name, "split": a.split, "weights": a.weights, "imgsz": a.imgsz, "tta": a.tta, "threshold": thr,
           "caveats": (["FINAL TEST: run once; model and threshold were fixed on validation beforehand"] if a.split == "test"
                       else ["checkpoint and threshold chosen on val -> optimistic"]) + [
                       "HAM10000 has no real patient IDs; clinical photos grouped by patient where recorded, else lesion",
                       "clinical melanoma skin types: mostly unrecorded, none V-VI -> no skin-tone claim",
                       "scores uncalibrated; no quality gate (abstentions = 0)"]}
    for m, (y, s, g, dx) in per.items():
        tp, fn, tn, fp = confusion(y, s, thr)
        out[m] = {"images": int(len(y)), "melanoma_images": int(y.sum()),
                  "auroc": {"value": round(float(roc_auc_score(y, s)), 4), "ci95_group_bootstrap": boot_ci(y, s, g, roc_auc_score)},
                  "pr_auc": {"value": round(float(average_precision_score(y, s)), 4), "prevalence": round(float(y.mean()), 4)},
                  "at_threshold": rates(tp, fn, tn, fp)}
    nor = [i for i, f in enumerate(files) if man[f.stem]["label"] == "normal"]
    k_norm = int((P[nor].argmax(1) == idx["normal"]).sum()); k_flag = int((P[nor, idx["mel"]] >= thr).sum())
    out["normal_skin"] = {"images": len(nor), "recognised": [k_norm, len(nor)], "recognised_ci95": wilson(k_norm, len(nor)),
                          "flagged_as_melanoma": [k_flag, len(nor)]}
    fz = {}
    for i in nor:
        t = man[files[i].stem].get("fitzpatrick") or "not recorded"
        d = fz.setdefault(t, {"images": 0, "patients": set(), "recognised": 0, "flagged": 0})
        d["images"] += 1; d["patients"].add(man[files[i].stem]["patient_id"])
        d["recognised"] += int(P[i].argmax() == idx["normal"]); d["flagged"] += int(P[i, idx["mel"]] >= thr)
    out["normal_skin_by_fitzpatrick"] = {k: {"images": v["images"], "patients": len(v["patients"]),
                                             "recognised": [v["recognised"], v["images"]], "recognised_ci95": wilson(v["recognised"], v["images"]),
                                             "flagged_as_melanoma": [v["flagged"], v["images"]]} for k, v in sorted(fz.items())}
    # keys the admin page reads (dermoscopy, comparable with earlier runs)
    out["auroc"] = {"value": out["dermoscopy"]["auroc"]["value"], "ci95_lesion_bootstrap": out["dermoscopy"]["auroc"]["ci95_group_bootstrap"]}
    out["image_level"] = out["dermoscopy"]["at_threshold"]
    (REPORTS / f"eval_{a.name}_{a.split}.json").write_text(json.dumps(out, indent=2))
    for m in ("dermoscopy", "clinical"):
        d = out[m]; t = d["at_threshold"]
        print(f"{m:<10} AUROC {d['auroc']['value']:.3f} {d['auroc']['ci95_group_bootstrap']} | melanoma caught "
              f"{t['sensitivity']['k']}/{t['sensitivity']['n']} {t['sensitivity']['ci95']} | other cleared "
              f"{t['specificity']['k']}/{t['specificity']['n']} {t['specificity']['ci95']} | missed {t['missed_melanomas']}")
    print(f"normal skin recognised {k_norm}/{len(nor)}, flagged {k_flag}/{len(nor)} | threshold {thr:.4f} ({a.split})")
    for k, v in out["normal_skin_by_fitzpatrick"].items():
        print(f"  Fitzpatrick {k:<12} {v['patients']} patients | recognised {v['recognised'][0]}/{v['recognised'][1]} | flagged {v['flagged_as_melanoma'][0]}")


if __name__ == "__main__":
    main()

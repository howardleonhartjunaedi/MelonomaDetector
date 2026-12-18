"""Pick the epoch checkpoint with the best melanoma-vs-other-lesion AUROC on VALIDATION.

Ultralytics keeps the checkpoint with the best top-1 accuracy, which is a poor criterion when most validation
images are "other lesion". This scores every saved epoch (weights/epoch*.pt and last.pt) on the validation lesion
images and copies the best one to weights/selected.pt.

--split3 (default): dermoscopy only (skin3_cls val).
--split4          : combined val; the score is the MEAN of dermoscopy AUROC and clinical-photo AUROC, so the
                    chosen epoch must be good on both modalities.

Usage:
  & $py -I training\\select_checkpoint.py --run <run name> [--split4] [--imgsz 224]
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REPORTS, WORK, roc_auc_score  # noqa: E402

PRIVATE = WORK / "private"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    ap.add_argument("--imgsz", type=int, default=224); ap.add_argument("--split4", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    wdir = WORK / "runs" / a.run / "weights"
    if a.split4:
        man = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split4_manifest.csv", encoding="utf-8"))}
        val = WORK / "data" / "skin4_cls" / "val"
    else:
        man = {r["image_id"]: {**r, "modality": "dermoscopy"} for r in csv.DictReader(open(PRIVATE / "split3_manifest.csv", encoding="utf-8"))}
        val = WORK / "data" / "skin3_cls" / "val"
    files = [f for f in sorted(val.rglob("*.jpg")) if man[f.stem]["label"] in ("mel", "other")]
    y = np.array([man[f.stem]["label"] == "mel" for f in files], dtype=int)
    mod = np.array([man[f.stem]["modality"] for f in files])
    mods = sorted(set(mod))
    cks = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])) + [wdir / "last.pt"]
    results = []
    for ck in cks:
        model = YOLO(str(ck)); mel = [k for k, v in model.names.items() if v == "mel"][0]
        s = []
        for i in range(0, len(files), 32):
            for r in model.predict(source=[str(f) for f in files[i:i + 32]], imgsz=a.imgsz, device=0, verbose=False):
                s.append(float(r.probs.data[mel]))
        s = np.array(s)
        per = {m: round(float(roc_auc_score(y[mod == m], s[mod == m])), 4) for m in mods}
        score = round(float(np.mean(list(per.values()))), 4)
        results.append({"checkpoint": ck.name, "val_auroc_by_modality": per, "selection_score": score})
        print(f"{ck.name:<12} " + " | ".join(f"{m} AUROC {v:.4f}" for m, v in per.items()) + f" | score {score:.4f}", flush=True)
        del model
    best = max(results, key=lambda r: r["selection_score"])
    shutil.copy2(wdir / best["checkpoint"], wdir / "selected.pt")
    (REPORTS / f"selection_{a.run}.json").write_text(json.dumps({
        "rule": "max mean val melanoma-vs-other AUROC over modalities" if a.split4 else "max val melanoma-vs-other AUROC (dermoscopy)",
        "selected": best, "all": results}, indent=2))
    print("selected:", best)


if __name__ == "__main__":
    main()

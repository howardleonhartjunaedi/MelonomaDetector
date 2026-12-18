"""Stress-test a checkpoint directly (no website needed) on the VALIDATION split under camera-like conditions.

Reports, per condition, with counts (no estimates):
  - melanoma vs other lesions: AUROC, melanomas caught at the model's threshold, other lesions cleared
  - normal skin: share recognised as "normal skin" (top class) and share wrongly flagged as melanoma
    -> how safe a live "my own healthy skin" demo is under that condition

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\robustness_offline.py ^
      --weights <pt> --name <eval name> [--imgsz 224] [--tta]
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REPORTS, WORK, average_precision_score, roc_auc_score, wilson  # noqa: E402
from evaluate3 import tta_views  # noqa: E402
from robustness_check import CONDITIONS  # noqa: E402  (same distortions as the live check)

PRIVATE = WORK / "private"
VAL = WORK / "data" / "skin3_cls" / "val"


def probs(model, ims, imgsz, tta):
    out = []
    step = 8 if tta else 32
    for i in range(0, len(ims), step):
        chunk = ims[i:i + step]
        views = [v for im in chunk for v in (tta_views(im) if tta else [im])]
        res = model.predict(source=views, imgsz=imgsz, device=0, verbose=False)
        k = 4 if tta else 1
        for j in range(len(chunk)):
            out.append(np.mean([r.probs.data.cpu().numpy() for r in res[k * j:k * j + k]], axis=0))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=224); ap.add_argument("--tta", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated condition names to run (default: all)")
    ap.add_argument("--photos", action="store_true", help="also report clinical camera photos (skin4 val)")
    a = ap.parse_args()
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    model = YOLO(a.weights)
    idx = {v: k for k, v in model.names.items()}
    thr = json.loads((REPORTS / f"threshold_{a.name}.json").read_text())["threshold"]
    man = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split3_manifest.csv", encoding="utf-8"))}
    files = sorted(VAL.rglob("*.jpg"))
    rng = random.Random(0)
    mel = [f for f in files if man[f.stem]["label"] == "mel"]
    oth = rng.sample([f for f in files if man[f.stem]["label"] == "other"], 400)
    nor = [f for f in files if man[f.stem]["label"] == "normal"]
    res = {"model": a.name, "weights": a.weights, "threshold": thr, "tta": a.tta, "imgsz": a.imgsz,
           "n": {"melanoma": len(mel), "other": len(oth), "normal": len(nor)}, "conditions": {}}
    print(f"threshold {thr:.4f} | {len(mel)} melanoma, {len(oth)} other, {len(nor)} normal-skin val images")
    if a.photos:
        man4 = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split4_manifest.csv", encoding="utf-8"))}
        v4 = sorted((WORK / "data" / "skin4_cls" / "val").rglob("*.jpg"))
        pm4 = [f for f in v4 if man4[f.stem]["modality"] == "clinical" and man4[f.stem]["label"] == "mel"]
        po4 = rng.sample([f for f in v4 if man4[f.stem]["modality"] == "clinical" and man4[f.stem]["label"] == "other"], 400)
        res["n"]["photo_melanoma"], res["n"]["photo_other"] = len(pm4), len(po4)
    wanted = [c.strip() for c in a.only.split(",") if c.strip()]
    for name, fn in CONDITIONS.items():
        if wanted and name not in wanted:
            continue
        if a.photos:
            Q = probs(model, [fn(Image.open(f).convert("RGB")) for f in pm4 + po4], a.imgsz, a.tta)
            qm, qo = Q[:len(pm4), idx["mel"]], Q[len(pm4):, idx["mel"]]
            yq = np.r_[np.ones(len(pm4)), np.zeros(len(po4))]
            res.setdefault("photos", {})[name] = {"auroc": round(float(roc_auc_score(yq, np.r_[qm, qo])), 4),
                                                  "melanoma_caught": [int((qm >= thr).sum()), len(pm4)],
                                                  "other_cleared": [int((qo < thr).sum()), len(po4)]}
            p = res["photos"][name]
            print(f"  [camera photos] {name:<30} AUROC {p['auroc']:.3f} | melanoma caught {p['melanoma_caught'][0]}/{p['melanoma_caught'][1]} | other cleared {p['other_cleared'][0]}/{p['other_cleared'][1]}", flush=True)
        P = probs(model, [fn(Image.open(f).convert("RGB")) for f in mel + oth + nor], a.imgsz, a.tta)
        pm, po, pn = P[:len(mel)], P[len(mel):len(mel) + len(oth)], P[len(mel) + len(oth):]
        y = np.r_[np.ones(len(mel)), np.zeros(len(oth))]
        s = np.r_[pm[:, idx["mel"]], po[:, idx["mel"]]]
        caught = int((pm[:, idx["mel"]] >= thr).sum()); cleared = int((po[:, idx["mel"]] < thr).sum())
        n_norm = int((pn.argmax(1) == idx["normal"]).sum()); n_flag = int((pn[:, idx["mel"]] >= thr).sum())
        res["conditions"][name] = {
            "auroc": round(float(roc_auc_score(y, s)), 4), "pr_auc": round(float(average_precision_score(y, s)), 4),
            "melanoma_caught": [caught, len(mel)], "melanoma_caught_ci95": wilson(caught, len(mel)),
            "other_cleared": [cleared, len(oth)],
            "normal_recognised": [n_norm, len(nor)], "normal_recognised_ci95": wilson(n_norm, len(nor)),
            "normal_flagged_as_melanoma": [n_flag, len(nor)]}
        print(f"{name:<26} AUROC {res['conditions'][name]['auroc']:.3f} | melanoma caught {caught}/{len(mel)} | "
              f"other cleared {cleared}/{len(oth)} | normal skin recognised {n_norm}/{len(nor)} | normal flagged {n_flag}/{len(nor)}", flush=True)
    suffix = "_" + "_".join(w.split(" ")[0] for w in wanted) if wanted else ""
    (REPORTS / f"robustness_{a.name}_val{suffix}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

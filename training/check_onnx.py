"""Check the in-browser ONNX model against the deployed PyTorch model on ALL validation images (split4 val).

Browser-equivalent preprocessing (what website/edge/app.js does): pad to square (val images are already padded
320-px squares), resize to 224 x 224 bilinear, RGB, scale to 0-1, NCHW. Output = class probabilities.
Compared with the server scores written by evaluate4.py (<WORK>/private/skin4_robust_val4_scores.csv).
Aggregate output only.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REPORTS, WORK, roc_auc_score  # noqa: E402

ONNX = WORK / "runs" / "skin4_robust_yolo26n_cls_s42_e30" / "weights" / "selected.onnx"
THR = json.loads((REPORTS / "threshold_skin4_robust.json").read_text())["threshold"]


def prep(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = max(im.size)
        if im.width != im.height:  # same pad-to-square as the website
            c = Image.new("RGB", (side, side)); c.paste(im, ((side - im.width) // 2, (side - im.height) // 2)); im = c
        a = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def main():
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print("ONNX input", inp.name, inp.shape, "| outputs", [(o.name, o.shape) for o in sess.get_outputs()])
    man = {r["image_id"]: r for r in csv.DictReader(open(WORK / "private" / "split4_manifest.csv", encoding="utf-8"))}
    ref = {r["image_id"]: r for r in csv.DictReader(open(WORK / "private" / "skin4_robust_val4_scores.csv"))}
    files = sorted((WORK / "data" / "skin4_cls" / "val").rglob("*.jpg"))
    diffs, agree, rows = [], 0, []
    for f in files:
        p = sess.run(None, {inp.name: prep(f)})[0][0]  # [mel, normal, other]
        r = ref[f.stem]
        d = abs(float(p[0]) - float(r["p_mel"]))
        diffs.append(d)
        agree += int((p[0] >= THR) == (float(r["p_mel"]) >= THR))
        rows.append((man[f.stem]["modality"], man[f.stem]["label"], float(p[0])))
    diffs = np.array(diffs)
    out = {"images": len(files), "threshold": THR,
           "mel_score_abs_diff": {"max": round(float(diffs.max()), 4), "mean": round(float(diffs.mean()), 5),
                                  "p99": round(float(np.percentile(diffs, 99)), 4)},
           "same_flag_decision": [agree, len(files)]}
    for mod in ("dermoscopy", "clinical"):
        y = np.array([lab == "mel" for m, lab, s in rows if m == mod and lab in ("mel", "other")], int)
        s = np.array([s for m, lab, s in rows if m == mod and lab in ("mel", "other")])
        out[f"onnx_auroc_{mod}"] = round(float(roc_auc_score(y, s)), 4)
        out[f"onnx_mel_caught_{mod}"] = [int((s[y == 1] >= THR).sum()), int(y.sum())]
    nor = [s for m, lab, s in rows if lab == "normal"]
    out["onnx_normal_flagged"] = [int(sum(x >= THR for x in nor)), len(nor)]
    (REPORTS / "onnx_parity_skin4_robust_val.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

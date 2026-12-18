"""Double-check the deployed model through the LIVE website endpoint.

1. Consistency: score every validation image via POST /api/research/score and compare with the offline
   scores from evaluate3.py (catches preprocessing / colour / crop bugs in the website path).
2. Robustness: re-score the validation LESION images after camera-like distortions and report AUROC and
   sensitivity/specificity at the deployed threshold for each condition.

Aggregate output only. Usage (server must be running on 127.0.0.1:8790):
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\robustness_check.py
"""
from __future__ import annotations

import csv
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REPORTS, WORK, average_precision_score, roc_auc_score, wilson  # noqa: E402

URL = "http://127.0.0.1:8790/api/research/score"
PRIVATE = WORK / "private"
VAL = WORK / "data" / "skin3_cls" / "val"


def post(img_bytes: bytes) -> dict:
    req = urllib.request.Request(URL, data=img_bytes, method="POST", headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def jpeg(im: Image.Image, q: int = 92) -> bytes:
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); return b.getvalue()


# camera-like distortions (each applied to the 320-px validation image)
def low_res(im):      return im.resize((80, 80), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
def blur(im):         return im.filter(ImageFilter.GaussianBlur(3))
def heavy_jpeg(im):   return Image.open(io.BytesIO(jpeg(im, 15)))
def warm_light(im):
    r, g, b = im.convert("RGB").split()
    return Image.merge("RGB", (r.point(lambda v: min(255, int(v * 1.15))), g, b.point(lambda v: int(v * 0.8))))
def dark(im):         return ImageEnhance.Brightness(im).enhance(0.55)
def zoom_out(im):     # lesion small in frame, surrounded by plain skin-coloured border (like a phone photo)
    c = Image.new("RGB", (im.width * 3, im.height * 3), tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0)))
    c.paste(im, (im.width, im.height)); return c
def zoom_in(im):      # tight crop: borders/vignette gone
    w = im.width; return im.crop((w // 4, w // 4, 3 * w // 4, 3 * w // 4))

def screen(im):       # simulated phone photo of a screen; seeded per image so every model sees the same version
    import random as _r
    from screen_sim import screen_photo
    return screen_photo(im, _r.Random(int(np.asarray(im.resize((16, 16))).sum())))

CONDITIONS = {"original": lambda im: im, "low resolution": low_res, "blur": blur, "heavy JPEG": heavy_jpeg,
              "warm light": warm_light, "dark": dark, "zoomed out (small spot)": zoom_out, "zoomed in (tight crop)": zoom_in,
              "photo of a screen (simulated)": screen}


def metrics(y, s, thr):
    y, s = np.array(y), np.array(s)
    tp = int(((s >= thr) & (y == 1)).sum()); fn = int(((s < thr) & (y == 1)).sum())
    tn = int(((s < thr) & (y == 0)).sum()); fp = int(((s >= thr) & (y == 0)).sum())
    return {"auroc": round(float(roc_auc_score(y, s)), 4), "pr_auc": round(float(average_precision_score(y, s)), 4),
            "sensitivity": f"{tp}/{tp + fn}", "sens": round(tp / (tp + fn), 4), "sens_ci": wilson(tp, tp + fn),
            "specificity": f"{tn}/{tn + fp}", "spec": round(tn / (tn + fp), 4)}


def main():
    man = {r["image_id"]: r for r in csv.DictReader(open(PRIVATE / "split3_manifest.csv", encoding="utf-8"))}
    offline = {r["image_id"]: float(r["p_mel"]) for r in csv.DictReader(open(PRIVATE / "yolo3_val_scores.csv"))}
    files = sorted(VAL.rglob("*.jpg"))
    # 1. consistency on ALL validation images
    t0 = time.time(); live, thr = {}, None
    for f in files:
        out = post(f.read_bytes())
        live[f.stem] = out["scores"]["mel"]; thr = out["model"]["threshold"]
    diffs = np.array([abs(live[k] - offline[k]) for k in live])
    per_img_ms = 1000 * (time.time() - t0) / len(files)
    print(f"[1] live endpoint vs offline evaluation on {len(files)} val images: max |diff| {diffs.max():.4f}, "
          f"mean {diffs.mean():.5f}  ({per_img_ms:.0f} ms/image end-to-end)")

    # 2. robustness on lesion images: all melanomas + 400 random other lesions
    les = [f for f in files if man[f.stem]["label"] in ("mel", "other")]
    mel = [f for f in les if man[f.stem]["label"] == "mel"]
    oth = random.Random(0).sample([f for f in les if man[f.stem]["label"] == "other"], 400)
    subset = mel + oth
    y = [1] * len(mel) + [0] * len(oth)
    res = {"threshold": thr, "n_melanoma": len(mel), "n_other": len(oth), "conditions": {}}
    for name, fn in CONDITIONS.items():
        s = [post(jpeg(fn(Image.open(f).convert("RGB"))))["scores"]["mel"] for f in subset]
        res["conditions"][name] = m = metrics(y, s, thr)
        print(f"[2] {name:<26} AUROC {m['auroc']:.3f}  caught {m['sensitivity']:>7} ({100*m['sens']:.0f}%)  "
              f"cleared {m['specificity']:>7} ({100*m['spec']:.0f}%)")
    res["consistency"] = {"images": len(files), "max_abs_diff": round(float(diffs.max()), 5), "ms_per_image": round(per_img_ms)}
    (REPORTS / "robustness_yolo26n_cls_3class_val.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

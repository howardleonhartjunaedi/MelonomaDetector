"""Balanced + camera-robust TRAIN set (val unchanged; test untouched/locked).

Per class (from skin3_cls/train):
  mel    : 2 plain copies + 2 distorted copies   (~4x)
  normal : 1 plain + 1 distorted                 (~2x)
  other  : 1 copy, distorted with probability 0.5
Every class is ~50% distorted, so "distorted" cannot become a shortcut for any class.

Distortions mimic phone/camera capture: zoom-out (spot small in frame), tight crop, blur, low resolution,
JPEG compression, warm/cool light, brightness. They are training-time augmentation only: no evaluation image
is ever distorted here, and they are NOT used to stand in for skin tones (AGENTS.md).

Output: <WORK>/data/skin3rob_cls/{train,val}/{mel,other,normal}
"""
import io
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
SRC, DST = WORK / "data" / "skin3_cls", WORK / "data" / "skin3rob_cls"
REPORTS = Path(__file__).resolve().parent / "reports"
SEED = 42


def zoom_out(im, rng):
    f = rng.uniform(1.5, 3.0)
    side = int(im.width * f)
    border = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
    c = Image.new("RGB", (side, side), border)
    c.paste(im, (rng.randint(0, side - im.width), rng.randint(0, side - im.height)))
    return c.resize(im.size, Image.Resampling.BILINEAR)


def tight_crop(im, rng):
    f = rng.uniform(0.55, 0.85); w = im.width; s = int(w * f)
    x, y = rng.randint(0, w - s), rng.randint(0, w - s)
    return im.crop((x, y, x + s, y + s)).resize(im.size, Image.Resampling.BILINEAR)


def blur(im, rng):      return im.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 3.0)))
def low_res(im, rng):
    s = rng.randint(64, 128); return im.resize((s, s), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
def jpeg(im, rng):
    b = io.BytesIO(); im.save(b, "JPEG", quality=rng.randint(15, 50)); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
def light(im, rng):
    r, g, b = im.split(); k = rng.uniform(-0.2, 0.2)
    im = Image.merge("RGB", (r.point(lambda v: max(0, min(255, int(v * (1 + k))))), g, b.point(lambda v: max(0, min(255, int(v * (1 - k)))))))
    return ImageEnhance.Brightness(im).enhance(rng.uniform(0.6, 1.3))

OPS = [zoom_out, zoom_out, tight_crop, blur, low_res, jpeg, light]  # zoom-out weighted: worst failure mode
SCREEN = False  # set by --screen: ~40% of distorted copies become simulated phone photos of a screen


def distort(im, rng):
    if SCREEN and rng.random() < 0.4:
        from screen_sim import screen_photo
        if rng.random() < 0.5:                 # sometimes the screen shows a zoomed-out / cropped image
            im = rng.choice([zoom_out, tight_crop])(im, rng)
        return screen_photo(im, rng)
    for op in rng.sample(OPS, rng.choice([1, 2])):
        im = op(im, rng)
    return im


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    global SRC, DST
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="skin3_cls"); ap.add_argument("--dst", default="skin3rob_cls")
    ap.add_argument("--screen", action="store_true", help="include simulated phone-photos-of-a-screen")
    a = ap.parse_args()
    global SCREEN
    SCREEN = a.screen
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    SRC, DST = WORK / "data" / a.src, WORK / "data" / a.dst
    rng = random.Random(SEED)
    if DST.exists():
        shutil.rmtree(DST)
    plan = {"mel": (2, 2, 0.0), "normal": (1, 1, 0.0), "other": (0, 0, 0.5)}  # plain, distorted, p(distort single copy)
    counts = {}
    for cls_dir in sorted((SRC / "train").iterdir()):
        out = DST / "train" / cls_dir.name; out.mkdir(parents=True)
        plain, dist, p = plan[cls_dir.name]
        n_plain = n_dist = 0
        for f in sorted(cls_dir.glob("*.jpg")):
            if p:  # single copy, distorted with probability p
                if rng.random() < p:
                    distort(Image.open(f).convert("RGB"), rng).save(out / f"{f.stem}__aug0.jpg", quality=92); n_dist += 1
                else:
                    link(f, out / f.name); n_plain += 1
                continue
            for k in range(plain):
                link(f, out / (f.name if k == 0 else f"{f.stem}__rep{k}.jpg")); n_plain += 1
            for k in range(dist):
                distort(Image.open(f).convert("RGB"), rng).save(out / f"{f.stem}__aug{k}.jpg", quality=92); n_dist += 1
        counts[cls_dir.name] = {"plain": n_plain, "distorted": n_dist, "share_distorted": round(n_dist / (n_plain + n_dist), 3)}
    for cls_dir in sorted((SRC / "val").iterdir()):
        out = DST / "val" / cls_dir.name; out.mkdir(parents=True)
        for f in cls_dir.glob("*.jpg"):
            link(f, out / f.name)
    assert not (DST / "test").exists()
    (REPORTS / f"robust_train_counts_{DST.name}.json").write_text(json.dumps({"seed": SEED, "src": SRC.name, "train": counts}, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    sys.exit(main())

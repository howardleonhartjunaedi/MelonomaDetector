"""Verify dHash collisions between normal-skin and HAM10000 images at pixel level (aggregate output only).

For each colliding pair: resize both to 64x64 RGB and compute mean absolute pixel difference (0-255).
True duplicates (same photo, resized/re-encoded) score low (< ~8); unrelated images score high.
A control set of random unrelated pairs is printed for calibration.
"""
import csv
import io
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits_3class import NORMAL, PRIVATE, dhash  # noqa: E402

SHARDS = [Path(__file__).resolve().parent.parent / "NUS Project" / f"train-0000{i}-of-00006.parquet" for i in range(6)]


def small(im):
    return np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32)


def main():
    ham = {r["image_id"]: r["dhash"] for r in csv.DictReader(open(PRIVATE / "image_manifest.csv", encoding="utf-8"))
           if r["source"] == "hf_shards"}
    by_hash = defaultdict(list)
    for iid, h in ham.items():
        by_hash[h].append(iid)
    meta = list(csv.DictReader(open(NORMAL / "selected_1000.csv", encoding="utf-8-sig")))
    normal = {}
    for m in meta:
        with Image.open(NORMAL / "images" / f"{m['isic_id']}.jpg") as im:
            normal[m["isic_id"]] = (dhash(im), small(im))
    pairs = [(n, h) for n, (dh, _) in normal.items() for h in by_hash.get(dh, [])]
    need = {h for _, h in pairs}
    rng = random.Random(0)
    controls_ham = rng.sample(sorted(ham), 12)
    need |= set(controls_ham)
    ham_px = {}
    for f in SHARDS:
        pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=4 * 1024 * 1024)
        for b in pf.iter_batches(batch_size=16, columns=["image", "image_id"]):
            d = b.to_pydict()
            for img, iid in zip(d["image"], d["image_id"]):
                if iid in need:
                    ham_px[iid] = small(Image.open(io.BytesIO(img["bytes"])))
    diffs = [float(np.abs(normal[n][1] - ham_px[h]).mean()) for n, h in pairs]
    ctrl_n = rng.sample(sorted(normal), 12)
    ctrl = [float(np.abs(normal[n][1] - ham_px[h]).mean()) for n, h in zip(ctrl_n, controls_ham)]
    print(f"colliding pairs: {len(pairs)}")
    print("mean abs pixel diff (colliding):", sorted(round(d, 1) for d in diffs))
    print("mean abs pixel diff (random unrelated controls):", sorted(round(d, 1) for d in ctrl))
    print("pairs below 8 (likely true duplicates):", sum(d < 8 for d in diffs))


if __name__ == "__main__":
    main()

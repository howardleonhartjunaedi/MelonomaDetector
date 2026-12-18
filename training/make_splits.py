"""Build deterministic, lesion-grouped train/val/test splits from HAM10000 (HAM-HF shards).

- Unit of grouping: lesion_id, merged with exact-dHash (0-bit) duplicate groups across lesions.
  Patient IDs are synthetic in this source, so patient separation is NOT guaranteed.
- Label: mel vs other (6 other HAM diagnoses kept for error analysis in the manifest).
- Stratified at group level, 70/15/15, fixed seed.
- Images are padded to a square (no lesion cropped) and resized to 320 px, written OUTSIDE OneDrive
  in Ultralytics classification layout: <WORK>/data/ham_cls/{train,val,test}/{mel,other}/
- Row-level manifest -> <WORK>/private/split_manifest.csv (not in Git).
- Aggregate summary + manifest SHA-256 -> training/reports/split_summary.json.

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\make_splits.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
EXPORT_SIZE = 320

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "NUS Project"
SHARDS = [DATA / f"train-0000{i}-of-00006.parquet" for i in range(6)]
WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
PRIVATE = WORK / "private"
OUT = WORK / "data" / "ham_cls"              # train + val only (what Ultralytics sees)
LOCKED = WORK / "data" / "ham_cls_test_LOCKED"  # test only; open after the evaluation plan is fixed
REPORTS = HERE / "reports"


def load_meta() -> list[dict]:
    """Labels + dHash from the audit manifest (hf_shards rows only)."""
    path = PRIVATE / "image_manifest.csv"
    if not path.exists():
        sys.exit(f"missing {path}; run audit/profile_sources.py first")
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["source"] == "hf_shards"]
    assert len(rows) == 10015, len(rows)
    return rows


def group_ids(rows: list[dict]) -> dict[str, str]:
    """image_id -> group key. Union lesion_id with exact-dHash matches."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_hash = defaultdict(list)
    for r in rows:
        union("L:" + r["lesion_id"], "I:" + r["image_id"])
        by_hash[r["dhash"]].append(r["lesion_id"])
    for lesions in by_hash.values():
        for other in lesions[1:]:
            union("L:" + lesions[0], "L:" + other)
    return {r["image_id"]: find("I:" + r["image_id"]) for r in rows}


def assign(rows, groups) -> dict[str, str]:
    g_label = defaultdict(lambda: "other")
    for r in rows:
        if r["diagnosis"] == "mel":
            g_label[groups[r["image_id"]]] = "mel"
    rng = random.Random(SEED)
    split_of = {}
    for label in ("mel", "other"):
        gs = sorted({g for g in set(groups.values()) if g_label[g] == label})
        rng.shuffle(gs)
        n = len(gs)
        n_tr, n_va = round(n * FRACTIONS["train"]), round(n * FRACTIONS["val"])
        for i, g in enumerate(gs):
            split_of[g] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return split_of


def pad_resize(raw: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    side = max(im.size)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return canvas.resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.LANCZOS)


def main() -> int:
    rows = load_meta()
    groups = group_ids(rows)
    split_of = assign(rows, groups)
    meta = {r["image_id"]: r for r in rows}

    manifest = []
    for r in rows:
        label = "mel" if r["diagnosis"] == "mel" else "other"
        manifest.append({"image_id": r["image_id"], "lesion_id": r["lesion_id"],
                         "group": groups[r["image_id"]], "split": split_of[groups[r["image_id"]]],
                         "label": label, "diagnosis": r["diagnosis"],
                         "diagnosis_type": r["diagnosis_type"], "localization": r["localization"]})
    by_img = {m["image_id"]: m for m in manifest}

    # ---- invariants (fail loudly) ----
    for key in ("lesion_id", "group"):
        seen = defaultdict(set)
        for m in manifest:
            seen[m[key]].add(m["split"])
        crossing = sum(len(v) > 1 for v in seen.values())
        assert crossing == 0, f"{crossing} {key}s cross splits"
    hash_split = defaultdict(set)
    for r in rows:
        hash_split[r["dhash"]].add(by_img[r["image_id"]]["split"])
    assert all(len(v) == 1 for v in hash_split.values()), "exact-dHash duplicate crosses splits"
    sha_split = defaultdict(set)
    for r in rows:
        sha_split[r["sha256"]].add(by_img[r["image_id"]]["split"])
    assert all(len(v) == 1 for v in sha_split.values()), "byte-identical image crosses splits"
    print("invariants OK: no lesion, duplicate group, dHash or SHA-256 crosses splits")

    # ---- export images ----
    # test goes to a separate LOCKED root so training/validation tools can never read it
    def root(split):
        return LOCKED if split == "test" else OUT

    for s in FRACTIONS:
        for c in ("mel", "other"):
            (root(s) / s / c).mkdir(parents=True, exist_ok=True)
    written = 0
    for f in SHARDS:
        pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=4 * 1024 * 1024)
        for batch in pf.iter_batches(batch_size=16, columns=["image", "image_id"]):
            d = batch.to_pydict()
            for img, iid in zip(d["image"], d["image_id"]):
                m = by_img[iid]
                dst = root(m["split"]) / m["split"] / m["label"] / f"{iid}.jpg"
                if not dst.exists():
                    pad_resize(img["bytes"]).save(dst, quality=95)
                written += 1
    assert written == 10015, written
    on_disk = sum(1 for _ in OUT.rglob("*.jpg")) + sum(1 for _ in LOCKED.rglob("*.jpg"))
    assert on_disk == 10015, f"{on_disk} files on disk (stale files from an earlier run?)"
    assert not (OUT / "test").exists(), "test split must not sit inside the training dataset root"

    # ---- manifest (private) + summary (aggregate) ----
    PRIVATE.mkdir(parents=True, exist_ok=True)
    mpath = PRIVATE / "split_manifest.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda m: m["image_id"]))
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()

    def counts(key_fn):
        c = Counter(key_fn(m) for m in manifest)
        return {"|".join(k) if isinstance(k, tuple) else k: v for k, v in sorted(c.items())}

    summary = {
        "source": "HAM10000 via HAM-HF shards (train-0000[0-5]-of-00006.parquet)",
        "seed": SEED, "fractions": FRACTIONS, "export": f"pad-to-square, {EXPORT_SIZE}px JPEG q95",
        "grouping": "lesion_id + exact-dHash duplicates (patient separation NOT guaranteed: no real patient IDs)",
        "manifest_sha256": msha,
        "images_by_split_label": counts(lambda m: (m["split"], m["label"])),
        "lesions_by_split_label": {
            f"{s}|{l}": len({m["lesion_id"] for m in manifest if m["split"] == s and m["label"] == l})
            for s in FRACTIONS for l in ("mel", "other")},
        "groups_by_split": {s: len({m["group"] for m in manifest if m["split"] == s}) for s in FRACTIONS},
        "groups_merging_multiple_lesions": sum(
            1 for g in set(groups.values())
            if len({m["lesion_id"] for m in manifest if m["group"] == g}) > 1),
        "images_by_split_diagnosis": counts(lambda m: (m["split"], m["diagnosis"])),
        "hand_images_by_split_label": counts(lambda m: (m["split"], m["label"]) if m["localization"] == "hand" else ("not-hand",)),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

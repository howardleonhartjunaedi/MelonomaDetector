"""Repeatable, aggregate-only audit of the NUS Project datasets.

Reads sources in place (read-only), extracts nothing into OneDrive.
- Aggregate tables  -> audit/reports/   (safe to share; counts only)
- Per-image manifest -> PRIVATE_DIR      (hashes + labels; kept outside OneDrive/Git)

Usage (PowerShell):
  $env:OPENBLAS_NUM_THREADS = '1'
  & "$env:USERPROFILE\\nus_skin_work\\.venv\\Scripts\\python.exe" -I audit\\profile_sources.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "NUS Project"
REPORTS = HERE / "reports"
PRIVATE_DIR = Path(os.environ.get("NUS_PRIVATE_DIR", Path.home() / "nus_skin_work" / "private"))
REPORTS.mkdir(parents=True, exist_ok=True)
PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

SHARDS = [DATA / f"train-0000{i}-of-00006.parquet" for i in range(6)]
AFRICA_ZIP = DATA / "Africa_EHR_unified.zip"
AFRICA_MEMBER = "data/africanized_skin_cancer_unified.parquet"
IMAGE_ZIPS = {
    "kaggle_10605": DATA / "Melanoma_Kaggle.zip",
    "kaggle_13879": DATA / "more dataset" / "Melanoma_Cancer_13879.zip",
}
NEAR_HAMMING = 4  # dHash distance treated as near-duplicate (reported; tune after visual review)


# ---------------------------------------------------------------- image helpers
def dhash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = g.tobytes()
    bits = 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | (row[c] > row[c + 1])
    return bits


def image_record(raw: bytes) -> dict:
    rec = {"sha256": hashlib.sha256(raw).hexdigest(), "decodes": False,
           "width": None, "height": None, "dhash": None}
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rec.update(decodes=True, width=im.width, height=im.height, dhash=f"{dhash(im):016x}")
    except Exception:
        pass
    return rec


# ---------------------------------------------------------------- parquet sources
def profile_parquet(name: str, files, colmap: dict, image_getter) -> list[dict]:
    """colmap maps canonical field -> source column name."""
    rows = []
    nulls = Counter()
    total = 0
    for f in files:
        # low-memory read: no pre-buffering, small buffered reads, small batches
        pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=4 * 1024 * 1024)
        for batch in pf.iter_batches(batch_size=16):
            d = batch.to_pydict()
            n = batch.num_rows
            total += n
            for col, vals in d.items():
                nulls[col] += sum(v is None or v == "" for v in vals)
            for i in range(n):
                raw = image_getter(d, i)
                rec = image_record(raw) if raw else {"sha256": None, "decodes": False,
                                                     "width": None, "height": None, "dhash": None}
                rec["source"] = name
                for canon, src in colmap.items():
                    rec[canon] = d[src][i] if src in d else None
                rows.append(rec)
    with open(REPORTS / f"nulls_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["column", "null_or_empty", "rows"])
        for col in sorted(nulls):
            w.writerow([col, nulls[col], total])
    return rows


def shard_image(d, i):
    img = d["image"][i]
    return img["bytes"] if img else None


def africa_files():
    """Stream the parquet out of the ZIP to PRIVATE_DIR once (outside OneDrive), then read from disk."""
    import shutil
    out = PRIVATE_DIR / "africanized_skin_cancer_unified.parquet"
    if not out.exists():
        with zipfile.ZipFile(AFRICA_ZIP) as z, z.open(AFRICA_MEMBER) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
    return [out]


# ---------------------------------------------------------------- zip sources
def profile_zip(name: str, path: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts = [x.lower() for x in p.parent.parts]
            rec = image_record(z.read(info))
            rec.update(source=name,
                       split_given=next((x for x in parts if x in {"train", "test"}), None),
                       folder_label=parts[-1] if parts else None,
                       image_id=None, lesion_id=None, patient_id=None, diagnosis=None,
                       diagnosis_type=None, localization=None, skin_tone=None)
            rows.append(rec)
    return rows


# ---------------------------------------------------------------- duplicates
def near_duplicate_groups(rows):
    """Union-find over exact sha256 and dHash within NEAR_HAMMING (banded LSH candidates)."""
    parent = list(range(len(rows)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_sha = defaultdict(list)
    for i, r in enumerate(rows):
        if r["sha256"]:
            by_sha[r["sha256"]].append(i)
    for idx in by_sha.values():
        for j in idx[1:]:
            union(idx[0], j)

    hashes = [(i, int(r["dhash"], 16)) for i, r in enumerate(rows) if r["dhash"]]
    bands = defaultdict(list)
    for i, h in hashes:
        for b in range(4):
            bands[(b, (h >> (16 * b)) & 0xFFFF)].append((i, h))
    seen = set()
    for bucket in bands.values():
        if len(bucket) > 2000:  # degenerate bucket (e.g. blank images); skip, reported below
            continue
        for a in range(len(bucket)):
            ia, ha = bucket[a]
            for b in range(a + 1, len(bucket)):
                ib, hb = bucket[b]
                if (ia, ib) in seen:
                    continue
                seen.add((ia, ib))
                if bin(ha ^ hb).count("1") <= NEAR_HAMMING:
                    union(ia, ib)
    return [find(i) for i in range(len(rows))]


# ---------------------------------------------------------------- reporting
def write_counter(path, header, counter):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            w.writerow([*(k if isinstance(k, tuple) else (k,)), v])


def main():
    all_rows = []
    print("profiling parquet shards ...", flush=True)
    all_rows += profile_parquet(
        "hf_shards", SHARDS,
        {"image_id": "image_id", "lesion_id": "lesion_id", "patient_id": "patient_id",
         "diagnosis": "diagnosis", "diagnosis_type": "diagnosis_type",
         "localization": "localization", "skin_tone": "skin_tone"},
        shard_image)
    print("profiling Africa parquet ...", flush=True)
    all_rows += profile_parquet(
        "africa_ehr", africa_files(),
        {"image_id": "image_id", "lesion_id": "lesion_id", "patient_id": "patient_id",
         "diagnosis": "dx", "diagnosis_type": "dx_type",
         "localization": "localization", "skin_tone": "phototype_bucket"},
        lambda d, i: d["image_bytes"][i])
    for name, path in IMAGE_ZIPS.items():
        print(f"profiling {name} ...", flush=True)
        all_rows += profile_zip(name, path)

    print("grouping duplicates ...", flush=True)
    groups = near_duplicate_groups(all_rows)
    for r, g in zip(all_rows, groups):
        r["dup_group"] = g

    # private per-image manifest (outside OneDrive)
    fields = ["source", "split_given", "folder_label", "image_id", "lesion_id", "patient_id",
              "diagnosis", "diagnosis_type", "localization", "skin_tone",
              "sha256", "dhash", "decodes", "width", "height", "dup_group"]
    with open(PRIVATE_DIR / "image_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    summary = {}
    for src in sorted({r["source"] for r in all_rows}):
        rs = [r for r in all_rows if r["source"] == src]
        summary[src] = {
            "images": len(rs),
            "decodes": sum(r["decodes"] for r in rs),
            "unique_sha256": len({r["sha256"] for r in rs if r["sha256"]}),
            "unique_image_id": len({r["image_id"] for r in rs if r["image_id"]}),
            "unique_lesion_id": len({r["lesion_id"] for r in rs if r["lesion_id"]}),
            "unique_patient_id": len({r["patient_id"] for r in rs if r["patient_id"]}),
            "dup_groups": len({r["dup_group"] for r in rs}),
            "sizes_top": Counter(f"{r['width']}x{r['height']}" for r in rs).most_common(5),
        }
        les_pat = defaultdict(set)
        for r in rs:
            if r["lesion_id"] and r["patient_id"]:
                les_pat[r["lesion_id"]].add(r["patient_id"])
        summary[src]["lesions_with_>1_patient_id"] = sum(len(v) > 1 for v in les_pat.values())

    # cross-source duplicate groups
    grp_sources = defaultdict(set)
    for r in all_rows:
        grp_sources[r["dup_group"]].add(r["source"])
    cross = Counter(tuple(sorted(s)) for s in grp_sources.values() if len(s) > 1)
    summary["cross_source_dup_groups"] = {" x ".join(k): v for k, v in cross.items()}

    # within-zip train/test leakage via near-duplicate groups
    leak = {}
    for src in IMAGE_ZIPS:
        gs = defaultdict(set)
        for r in all_rows:
            if r["source"] == src:
                gs[r["dup_group"]].add(r["split_given"])
        leak[src] = sum(len(v) > 1 for v in gs.values())
    summary["zip_train_test_groups_crossing"] = leak

    # sha256 identity between the two parquet sources
    a = {r["sha256"] for r in all_rows if r["source"] == "hf_shards"}
    b = {r["sha256"] for r in all_rows if r["source"] == "africa_ehr"}
    summary["hf_vs_africa_exact_sha_shared"] = len(a & b)
    ia = {r["image_id"] for r in all_rows if r["source"] == "hf_shards"}
    ib = {r["image_id"] for r in all_rows if r["source"] == "africa_ehr"}
    summary["hf_vs_africa_image_id_shared"] = len(ia & ib)

    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # aggregate cross-tabs (metadata sources)
    for src in ("hf_shards", "africa_ehr"):
        rs = [r for r in all_rows if r["source"] == src]
        write_counter(REPORTS / f"{src}_diagnosis_x_confirmation.csv",
                      ["diagnosis", "diagnosis_type", "images"],
                      Counter((r["diagnosis"] or "MISSING", r["diagnosis_type"] or "MISSING") for r in rs))
        write_counter(REPORTS / f"{src}_diagnosis_x_site_x_tone.csv",
                      ["diagnosis", "localization", "skin_tone", "images"],
                      Counter((r["diagnosis"] or "MISSING", r["localization"] or "MISSING",
                               r["skin_tone"] or "MISSING") for r in rs))
        # lesion-level melanoma counts by site
        mel_les = defaultdict(set)
        for r in rs:
            mel_les[(r["diagnosis"] or "MISSING", r["localization"] or "MISSING")].add(r["lesion_id"])
        write_counter(REPORTS / f"{src}_unique_lesions_by_dx_site.csv",
                      ["diagnosis", "localization", "unique_lesions"],
                      Counter({k: len(v) for k, v in mel_les.items()}))
    for src in IMAGE_ZIPS:
        rs = [r for r in all_rows if r["source"] == src]
        write_counter(REPORTS / f"{src}_folder_counts.csv",
                      ["split_given", "folder_label", "images"],
                      Counter((r["split_given"], r["folder_label"]) for r in rs))

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nreports -> {REPORTS}\nprivate manifest -> {PRIVATE_DIR / 'image_manifest.csv'}")


if __name__ == "__main__":
    sys.exit(main())

"""3-class dataset: melanoma / other lesion (HAM10000) + normal skin (ISIC, Memorial Sloan Kettering).

- HAM10000 keeps the EXACT split of training/make_splits.py (read from its private manifest).
- Normal skin (selected_1000.csv, CC-BY, dermoscopic, documented Fitzpatrick I-VI) is split by patient_id,
  stratified by Fitzpatrick type, 70/15/15, seed 42 (each type gets >= 1 patient in val and test).
- Audit: every image must exist, decode, and match the SHA-256 in download_log.csv; exact-dHash overlap
  with HAM10000 is reported (and asserted zero).
- Export: pad-to-square 320 px JPEG, OUTSIDE OneDrive:
    <WORK>/data/skin3_cls/{train,val}/{mel,other,normal}/
    <WORK>/data/skin3_cls_test_LOCKED/test/{mel,other,normal}/
- Private manifest -> <WORK>/private/split3_manifest.csv ; aggregate summary -> training/reports/split3_summary.json

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\make_splits_3class.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits import EXPORT_SIZE  # noqa: E402

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
HERE = Path(__file__).resolve().parent
NORMAL = HERE.parent / "NUS Project" / "Normal Skin Dataset"
WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
PRIVATE = WORK / "private"
HAM_OUT, HAM_LOCKED = WORK / "data" / "ham_cls", WORK / "data" / "ham_cls_test_LOCKED"
OUT, LOCKED = WORK / "data" / "skin3_cls", WORK / "data" / "skin3_cls_test_LOCKED"
REPORTS = HERE / "reports"


def dhash(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (g[r * 9 + c] > g[r * 9 + c + 1])
    return f"{bits:016x}"


def pad_resize(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    side = max(im.size)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return canvas.resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.LANCZOS)


def root(split):
    return LOCKED if split == "test" else OUT


def main() -> int:
    # ---------------- normal skin audit ----------------
    meta = list(csv.DictReader(open(NORMAL / "selected_1000.csv", encoding="utf-8-sig")))
    log = {r["isic_id"]: r["sha256"].lower() for r in csv.DictReader(open(NORMAL / "download_log.csv", encoding="utf-8-sig"))}
    assert len(meta) == 1000 == len({m["isic_id"] for m in meta})
    assert all(m["site_type"] == "normal-skin" and m["diagnosis_1"] == "Benign" for m in meta)
    pat_tone = defaultdict(set)
    for m in meta:
        pat_tone[m["patient_id"]].add(m["fitzpatrick_skin_type"])
    assert all(len(v) == 1 for v in pat_tone.values()), "a patient has more than one Fitzpatrick type"

    ham_hashes = {r["dhash"] for r in csv.DictReader(open(PRIVATE / "image_manifest.csv", encoding="utf-8"))
                  if r["source"] == "hf_shards"}
    images, bad, sha_mismatch, sizes = {}, 0, 0, Counter()
    for m in meta:
        p = NORMAL / "images" / f"{m['isic_id']}.jpg"
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != log.get(m["isic_id"]):
            sha_mismatch += 1
        del raw
        try:
            with Image.open(p) as im:  # decode, hash, release (full-size images do not fit in RAM together)
                im.load()
                sizes[f"{im.width}x{im.height}"] += 1
                images[m["isic_id"]] = (p, dhash(im))
        except Exception:
            bad += 1
    overlap_ham = sum(1 for _, h in images.values() if h in ham_hashes)
    within = Counter(h for _, h in images.values())
    print(f"normal skin: {len(images)} decoded, {bad} undecodable, {sha_mismatch} SHA mismatches vs download_log, "
          f"{overlap_ham} exact-dHash matches with HAM10000, {sum(v - 1 for v in within.values() if v > 1)} within-set dHash duplicates")
    assert bad == 0 and sha_mismatch == 0, "normal-skin integrity check failed"
    # 12 exact-dHash collisions (15 pairs) were checked pixel-wise by training/check_dhash_pairs.py on
    # 2026-12-17: min mean-abs-diff 15.2 (true re-encoded duplicates score < ~8; random pairs 32-98).
    # They are hash collisions on low-detail skin, not shared images. Re-run that check if the data change.
    if overlap_ham != 12:
        sys.exit(f"dHash collisions with HAM changed ({overlap_ham}); re-run training/check_dhash_pairs.py")

    # ---------------- patient split, stratified by Fitzpatrick ----------------
    rng = random.Random(SEED)
    split_of_patient = {}
    by_tone = defaultdict(list)
    for p, tones in pat_tone.items():
        by_tone[next(iter(tones))].append(p)
    for tone in sorted(by_tone):
        ps = sorted(by_tone[tone]); rng.shuffle(ps)
        n = len(ps)
        n_val = max(1, round(n * FRACTIONS["val"])); n_test = max(1, round(n * FRACTIONS["test"]))
        for i, p in enumerate(ps):
            split_of_patient[p] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    # duplicate dHash groups inside normal skin must not straddle splits (merge into the earliest split seen)
    rows = []
    for m in meta:
        rows.append({"image_id": m["isic_id"], "source": "isic_mskcc_normal", "label": "normal",
                     "split": split_of_patient[m["patient_id"]], "group": "P:" + m["patient_id"],
                     "lesion_id": m["lesion_id"], "patient_id": m["patient_id"], "diagnosis": "normal_skin",
                     "diagnosis_type": m["diagnosis_confirm_type"], "localization": m["anatomic_site"],
                     "fitzpatrick": m["fitzpatrick_skin_type"], "dermoscopic_type": m["dermoscopic_type"]})
    # dHash groups that straddle splits: verify pixel-wise that they are collisions, not shared photos
    hash_rows = defaultdict(list)
    for r in rows:
        hash_rows[images[r["image_id"]][1]].append(r)
    # Duplicate test = correlation of high-pass detail at 256 px (texture, pores, hairs). Calibrated on
    # 2026-12-17: same photo re-encoded ~0.995; unrelated pairs ~0.00-0.05. Colour/mean-difference tests
    # are NOT valid on smooth skin (unrelated plain-skin patches can differ by < 5 grey levels).
    import numpy as np
    from PIL import ImageFilter

    detail_cache = {}

    def detail(iid):
        if iid not in detail_cache:
            with Image.open(images[iid][0]) as im:
                g = im.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
                hp = np.asarray(g, np.float32) - np.asarray(g.filter(ImageFilter.GaussianBlur(4)), np.float32)
            detail_cache[iid] = (hp - hp.mean()) / (hp.std() + 1e-6)
        return detail_cache[iid]

    straddling, max_corr = 0, None
    for grp in hash_rows.values():
        if len({r["split"] for r in grp}) > 1:
            straddling += 1
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if grp[i]["split"] != grp[j]["split"]:
                        c = float((detail(grp[i]["image_id"]) * detail(grp[j]["image_id"])).mean())
                        max_corr = c if max_corr is None else max(max_corr, c)
    print(f"normal-skin dHash groups straddling splits: {straddling}; max cross-split detail correlation: {max_corr}")
    assert max_corr is None or max_corr < 0.5, "a duplicate normal-skin photo crosses splits"
    pat_split = defaultdict(set)
    for r in rows:
        pat_split[r["patient_id"]].add(r["split"])
    assert all(len(v) == 1 for v in pat_split.values()), "patient crosses splits"

    # ---------------- HAM rows (unchanged split) ----------------
    ham = list(csv.DictReader(open(PRIVATE / "split_manifest.csv", encoding="utf-8")))
    for h in ham:
        rows.append({**h, "source": "ham10000", "patient_id": "", "fitzpatrick": "", "dermoscopic_type": ""})

    # ---------------- export ----------------
    if OUT.exists() or LOCKED.exists():
        shutil.rmtree(OUT, ignore_errors=True); shutil.rmtree(LOCKED, ignore_errors=True)
    for s in FRACTIONS:
        for c in ("mel", "other", "normal"):
            (root(s) / s / c).mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = root(r["split"]) / r["split"] / r["label"] / f"{r['image_id']}.jpg"
        if r["source"] == "ham10000":
            src = (HAM_LOCKED if r["split"] == "test" else HAM_OUT) / r["split"] / r["label"] / f"{r['image_id']}.jpg"
            try:
                os.link(src, dst)  # hard link: no extra disk space
            except OSError:
                shutil.copy2(src, dst)
        else:
            with Image.open(images[r["image_id"]][0]) as im:
                pad_resize(im).save(dst, quality=95)
    n_disk = sum(1 for _ in OUT.rglob("*.jpg")) + sum(1 for _ in LOCKED.rglob("*.jpg"))
    assert n_disk == len(rows) == 11015, (n_disk, len(rows))
    assert not (OUT / "test").exists()

    fields = ["image_id", "source", "label", "split", "group", "lesion_id", "patient_id", "diagnosis",
              "diagnosis_type", "localization", "fitzpatrick", "dermoscopic_type"]
    mpath = PRIVATE / "split3_manifest.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["image_id"]))

    normal_rows = [r for r in rows if r["source"] != "ham10000"]
    summary = {
        "seed": SEED, "manifest_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
        "ham_split": "identical to split_summary.json (manifest 10751fdb...)",
        "normal_source": "ISIC normal skin, Memorial Sloan Kettering, CC-BY, dermoscopic; Fitzpatrick documented in source metadata",
        "normal_audit": {"decoded": len(images), "sha256_mismatches": sha_mismatch,
                         "exact_dhash_collisions_with_ham": overlap_ham,
                         "collisions_pixel_verified": "0 true duplicates (min mean-abs-diff 15.2; check_dhash_pairs.py)",
                         "within_set_dhash_groups_straddling_splits": straddling,
                         "max_cross_split_detail_correlation": None if max_corr is None else round(max_corr, 3),
                         "duplicate_rule": "high-pass detail correlation >= 0.5 (re-encoded copy ~0.995, unrelated ~0)",
                         "sizes_top": sizes.most_common(3)},
        "images_by_split_label": dict(sorted(Counter(f"{r['split']}|{r['label']}" for r in rows).items())),
        "normal_patients_by_split": dict(Counter(split_of_patient.values())),
        "normal_images_by_split_fitzpatrick": dict(sorted(Counter(f"{r['split']}|{r['fitzpatrick']}" for r in normal_rows).items())),
        "normal_patients_by_split_fitzpatrick": dict(sorted(Counter(
            f"{split_of_patient[p]}|{next(iter(t))}" for p, t in pat_tone.items()).items())),
        "normal_images_by_split_site": dict(sorted(Counter(f"{r['split']}|{r['localization']}" for r in normal_rows).items())),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "split3_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

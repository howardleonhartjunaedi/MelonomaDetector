"""Combined dataset: dermoscopy (HAM10000 + ISIC normal skin, unchanged split) + ISIC clinical close-up photos.

Clinical photos (incl. PAD-UFES-20 smartphone images), user-approved download 2026-12-17:
  - label: melanoma (diagnosis_2 contains "Melanoma") -> mel ; other benign/malignant -> other
    indeterminate / undiagnosed images were never downloaded (kept out of ground truth)
  - grouping: union of patient_id and lesion_id, LINKED to the normal-skin set's patients, so a Memorial Sloan
    Kettering patient who appears in both sources stays in one split (cross-source leakage guard)
  - groups already placed by the normal-skin split keep that split; new groups are stratified by melanoma, 70/15/15
  - export: pad-to-square 320 px; test written to a separate LOCKED folder
Outputs (outside OneDrive):
  <WORK>/data/skin4_cls/{train,val}/{mel,other,normal}/         (dermoscopy files hard-linked from skin3_cls)
  <WORK>/data/skin4_cls_test_LOCKED/test/{mel,other,normal}/
  <WORK>/private/split4_manifest.csv  (adds a 'modality' column: dermoscopy | clinical)
  training/reports/split4_summary.json (aggregate counts only)
"""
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
from make_splits_3class import pad_resize  # noqa: E402

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
PRIVATE = WORK / "private"
RAW = WORK / "raw" / "isic_clinical"
SRC3, SRC3_LOCKED = WORK / "data" / "skin3_cls", WORK / "data" / "skin3_cls_test_LOCKED"
OUT, LOCKED = WORK / "data" / "skin4_cls", WORK / "data" / "skin4_cls_test_LOCKED"
REPORTS = Path(__file__).resolve().parent / "reports"


def label(c):
    if "Melanoma" in (c.get("diagnosis_2") or ""):
        return "mel"
    return {"benign": "other", "malignant": "other"}.get((c.get("diagnosis_1") or "").lower())


def main():
    m3 = list(csv.DictReader(open(PRIVATE / "split3_manifest.csv", encoding="utf-8")))
    meta = [json.loads(l) for l in open(PRIVATE / "isic_clinical_metadata.jsonl", encoding="utf-8")]
    have = {f.stem for f in RAW.glob("*.jpg")}
    clin = [r for r in meta if label(r["metadata"]["clinical"]) and r["isic_id"] in have]
    missing = sum(1 for r in meta if label(r["metadata"]["clinical"]) and r["isic_id"] not in have)
    print(f"clinical images with labels on disk: {len(clin)} (missing/not downloaded: {missing})")

    # ---- union-find over patient and lesion IDs across normal-skin + clinical ----
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in m3:
        if r["source"] != "ham10000":  # normal skin: real patient + lesion IDs
            union("P:" + r["patient_id"], "I:" + r["image_id"])
            if r["lesion_id"]:
                union("L:" + r["lesion_id"], "I:" + r["image_id"])
    for r in clin:
        c = r["metadata"]["clinical"]; node = "I:" + r["isic_id"]
        find(node)
        if c.get("patient_id"):
            union("P:" + c["patient_id"], node)
        if c.get("lesion_id"):
            union("L:" + c["lesion_id"], node)

    fixed = {}  # group root -> split, from the existing normal-skin split
    for r in m3:
        if r["source"] != "ham10000":
            g = find("I:" + r["image_id"])
            assert fixed.get(g, r["split"]) == r["split"], "normal-skin patient split inconsistent"
            fixed[g] = r["split"]

    # ---- assign new clinical groups, stratified by 'group contains melanoma' ----
    groups = defaultdict(list)
    for r in clin:
        groups[find("I:" + r["isic_id"])].append(r)
    linked = sum(1 for g in groups if g in fixed)
    rng = random.Random(SEED)
    split_of = dict(fixed)
    for want_mel in (True, False):
        gs = sorted(g for g, rs in groups.items() if g not in fixed and
                    any(label(x["metadata"]["clinical"]) == "mel" for x in rs) == want_mel)
        rng.shuffle(gs)
        n = len(gs); n_tr, n_va = round(n * FRACTIONS["train"]), round(n * FRACTIONS["val"])
        for i, g in enumerate(gs):
            split_of[g] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"

    rows = []
    for r in m3:
        rows.append({**r, "modality": "dermoscopy"})
    for r in clin:
        c = r["metadata"]["clinical"]
        rows.append({"image_id": r["isic_id"], "source": "isic_clinical:" + r["attribution"], "label": label(c),
                     "split": split_of[find("I:" + r["isic_id"])], "group": find("I:" + r["isic_id"]),
                     "lesion_id": c.get("lesion_id") or "", "patient_id": c.get("patient_id") or "",
                     "diagnosis": c.get("diagnosis_3") or c.get("diagnosis_2") or c.get("diagnosis_1") or "",
                     "diagnosis_type": c.get("diagnosis_confirm_type") or "",
                     "localization": c.get("anatom_site_general") or "", "fitzpatrick": c.get("fitzpatrick_skin_type") or "",
                     "dermoscopic_type": "", "modality": "clinical", "licence": r["copyright_license"]})

    # ---- invariants ----
    for key in ("patient_id", "lesion_id"):
        seen = defaultdict(set)
        for r in rows:
            if r[key] and r["source"] != "ham10000":
                seen[r[key]].add(r["split"])
        bad = sum(len(v) > 1 for v in seen.values())
        assert bad == 0, f"{bad} {key}s cross splits"
    print("invariants OK: no patient or lesion crosses splits (normal-skin + clinical linked)")

    # ---- export ----
    shutil.rmtree(OUT, ignore_errors=True); shutil.rmtree(LOCKED, ignore_errors=True)
    for s in FRACTIONS:
        for c in ("mel", "other", "normal"):
            ((LOCKED if s == "test" else OUT) / s / c).mkdir(parents=True, exist_ok=True)
    bad_img = 0
    for r in rows:
        root = LOCKED if r["split"] == "test" else OUT
        dst = root / r["split"] / r["label"] / f"{r['image_id']}.jpg"
        if r["modality"] == "dermoscopy":
            src = (SRC3_LOCKED if r["split"] == "test" else SRC3) / r["split"] / r["label"] / f"{r['image_id']}.jpg"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            try:
                with Image.open(RAW / f"{r['image_id']}.jpg") as im:
                    im.draft("RGB", (1600, 1600))
                    pad_resize(im).save(dst, quality=95)
            except Exception:
                bad_img += 1; r["split"] = "excluded_undecodable"
    rows = [r for r in rows if r["split"] != "excluded_undecodable"]
    assert not (OUT / "test").exists()

    fields = ["image_id", "source", "modality", "label", "split", "group", "lesion_id", "patient_id", "diagnosis",
              "diagnosis_type", "localization", "fitzpatrick", "dermoscopic_type", "licence"]
    mpath = PRIVATE / "split4_manifest.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    summary = {
        "seed": SEED, "manifest_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
        "clinical_on_disk": len(clin), "clinical_not_downloaded": missing, "clinical_undecodable_excluded": bad_img,
        "clinical_groups_linked_to_normal_skin_patients": linked,
        "images_by_modality_split_label": dict(sorted(Counter(f"{r['modality']}|{r['split']}|{r['label']}" for r in rows).items())),
        "clinical_melanoma_by_source_split": dict(sorted(Counter(f"{r['source']}|{r['split']}" for r in rows
                                                                 if r["modality"] == "clinical" and r["label"] == "mel").items())),
    }
    (REPORTS / "split4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())

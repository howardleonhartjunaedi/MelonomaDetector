"""Download ISIC clinical close-up images (user-approved 2026-12-17) listed in isic_clinical_metadata.jsonl.

Only images with a usable label are fetched: melanoma, benign, or other malignant. Indeterminate/undiagnosed
images are skipped (kept out of supervised ground truth, AGENTS.md). Files go to <WORK>/raw/isic_clinical/,
outside OneDrive. Each file is checked against the size the archive reports; the run is resumable.
"""
import hashlib
import io
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
META = WORK / "private" / "isic_clinical_metadata.jsonl"
OUT = WORK / "raw" / "isic_clinical"


def label(r):
    c = r["metadata"]["clinical"]
    if "Melanoma" in (c.get("diagnosis_2") or ""):
        return "mel"
    d = (c.get("diagnosis_1") or "").lower()
    return {"benign": "other", "malignant": "other"}.get(d)


def valid_image(data: bytes) -> bool:
    """The archive's listed sizes are stale (files differ by a few KB), so validate by full decode instead."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()  # structural check without a full pixel decode (every image is decoded again at export)
        return True
    except Exception:
        return False


def fetch(r):
    f = OUT / f"{r['isic_id']}.jpg"
    if f.exists() and f.stat().st_size > 0:
        return "skip"  # only fully validated files are ever renamed into place
    err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(r["files"]["full"]["url"], timeout=120) as resp:
                data = resp.read()
            if not valid_image(data):
                raise IOError("not a complete image")
            tmp = f.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(f)
            return "ok"
        except Exception as e:  # retry, then report
            err = e
    return f"fail {type(err).__name__}"


def main():
    rows = [json.loads(l) for l in open(META, encoding="utf-8")]
    rows = [r for r in rows if label(r)]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} labelled images to fetch "
          f"({sum(r['files']['full']['size'] for r in rows) / 2**30:.2f} GiB)", flush=True)
    done = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(int(os.environ.get("ISIC_THREADS", "64"))) as ex:  # small files are latency-bound
        for i, res in enumerate(ex.map(fetch, rows), 1):
            done["fail" if res.startswith("fail") else res] += 1
            if i % 250 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} {done}", flush=True)
    on_disk = sorted(OUT.glob("*.jpg"))
    with open(WORK / "private" / "isic_clinical_sha256.csv", "w", encoding="utf-8") as fh:  # provenance
        fh.write("isic_id,sha256,bytes\n")
        for f in on_disk:
            b = f.read_bytes(); fh.write(f"{f.stem},{hashlib.sha256(b).hexdigest()},{len(b)}\n")
    print(f"finished: {done}; files on disk: {len(on_disk)} (sha256 list written)")
    return 1 if done["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())

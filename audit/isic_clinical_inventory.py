"""Inventory of ISIC 'clinical: close-up' images via the public ISIC API (metadata only, no images).

Writes the full metadata list to <WORK>/private/isic_clinical_metadata.jsonl (outside OneDrive/Git) and prints
aggregate counts + exact download sizes (full images and 256-px thumbnails) so the download can be approved.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
OUT = WORK / "private" / "isic_clinical_metadata.jsonl"
URL = "https://api.isic-archive.com/api/v2/images/search/?" + urllib.parse.urlencode(
    {"query": 'image_type:"clinical: close-up"', "limit": 100})


def main():
    rows, url = [], URL
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            page = json.loads(r.read())
        rows += page["results"]
        url = page.get("next")
        print(f"\rfetched {len(rows)}/{page['count']}", end="", flush=True)
    print()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    def dx(r):
        c = r["metadata"]["clinical"]
        if "Melanoma" in (c.get("diagnosis_2") or ""):
            return "melanoma"
        return (c.get("diagnosis_1") or "missing").lower()

    full = sum(r["files"]["full"]["size"] for r in rows)
    thumb = sum(r["files"]["thumbnail_256"]["size"] for r in rows)
    print(f"images: {len(rows)} | full-size total {full / 2**30:.2f} GiB | thumbnails total {thumb / 2**20:.0f} MiB")
    print("by diagnosis:", dict(Counter(dx(r) for r in rows)))
    print("by licence:", dict(Counter(r["copyright_license"] for r in rows)))
    print("top contributors:", Counter(r["attribution"] for r in rows).most_common(6))
    c = [r["metadata"]["clinical"] for r in rows]
    print("with patient_id:", sum(1 for x in c if x.get("patient_id")), "| with lesion_id:", sum(1 for x in c if x.get("lesion_id")),
          "| with Fitzpatrick:", sum(1 for x in c if x.get("fitzpatrick_skin_type")))
    mel = [x for r, x in zip(rows, c) if dx(r) == "melanoma"]
    print("melanoma by confirmation:", dict(Counter(x.get("diagnosis_confirm_type") for x in mel)))
    print("melanoma by Fitzpatrick:", dict(Counter(x.get("fitzpatrick_skin_type") or "not recorded" for x in mel)))
    print(f"metadata saved -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())

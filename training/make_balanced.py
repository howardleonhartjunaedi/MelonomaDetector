"""Class-balanced copy of the 3-class TRAIN split (val unchanged, test untouched/locked).

Melanoma training images are repeated (hard links, no extra disk) so the model sees roughly 1 melanoma per
2 other lesions instead of 1 per 8. Same images, same split manifest: only the sampling frequency changes.

Output: <WORK>/data/skin3bal_cls/{train,val}/{mel,other,normal}
"""
import json
import os
import shutil
import sys
from pathlib import Path

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
SRC, DST = WORK / "data" / "skin3_cls", WORK / "data" / "skin3bal_cls"
REPEAT = {"mel": 4, "other": 1, "normal": 2}
REPORTS = Path(__file__).resolve().parent / "reports"


def link(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    if DST.exists():
        shutil.rmtree(DST)
    counts = {}
    for split in ("train", "val"):
        for cls_dir in sorted((SRC / split).iterdir()):
            out = DST / split / cls_dir.name
            out.mkdir(parents=True)
            reps = REPEAT[cls_dir.name] if split == "train" else 1
            n = 0
            for f in sorted(cls_dir.glob("*.jpg")):
                for k in range(reps):
                    link(f, out / (f.name if k == 0 else f"{f.stem}__rep{k}.jpg"))
                    n += 1
            counts[f"{split}|{cls_dir.name}"] = n
    assert not (DST / "test").exists()
    (REPORTS / "balanced_split_counts.json").write_text(json.dumps({"repeat": REPEAT, "images": counts}, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    sys.exit(main())

"""Train YOLO26n-cls: melanoma vs other pigmented lesions, HAM10000 dermoscopy, lesion-grouped split.

Endpoint label for every result from this run:
  "mel vs other, dermoscopy, mixed body sites (HAM10000) - NOT hand, nail, phone or skin-tone performance"

Checkpoint selection uses the validation split only. The test split lives in a separate locked folder
and is never passed to this script.

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\train_yolo_cls.py [--epochs 30] [--batch 32]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
DATA = WORK / "data" / "ham_cls"
RUNS = WORK / "runs"
REPORTS = Path(__file__).resolve().parent / "reports"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default="ham_cls", help="dataset folder under <WORK>/data (ham_cls, skin3_cls, skin3bal_cls)")
    ap.add_argument("--model", default="yolo26n-cls.pt", help="pretrained weights file in <WORK> (yolo26n-cls.pt, yolo26s-cls.pt)")
    ap.add_argument("--patience", type=int, default=8, help="early-stopping patience; 0 disables")
    ap.add_argument("--save-period", type=int, default=-1, help="save a checkpoint every N epochs (for AUROC-based selection)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (--name) from weights/last.pt")
    ap.add_argument("--workers", type=int, default=0, help="parallel image loaders (each ~0.7 GB RAM on Windows)")
    ap.add_argument("--cache", default="", choices=["", "disk", "ram"], help="cache decoded images ('disk' = .npy files)")
    a = ap.parse_args()
    global DATA
    DATA = WORK / "data" / a.data

    assert (DATA / "train").is_dir() and (DATA / "val").is_dir(), "run training/make_splits.py first"
    assert not (DATA / "test").exists(), "test split must stay locked outside the training root"

    from ultralytics import YOLO, settings
    settings.update({"sync": False})

    prefix = "ham_mel" if a.data == "ham_cls" else "ham_mel_" + a.data.replace("skin3bal_cls", "skin3_cls_bal")
    name = a.name or f"{prefix}_yolo26n_cls_s{a.seed}_e{a.epochs}"
    t0 = time.time()
    if a.resume:  # same settings are restored from the checkpoint's saved training arguments
        YOLO(str(RUNS / name / "weights" / "last.pt")).train(resume=True)
    else:
        YOLO(str(WORK / a.model)).train(
            data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, amp=True,
            cache=a.cache or False,
            device=0, seed=a.seed, deterministic=True, patience=a.patience if a.patience > 0 else 10_000,
            save_period=a.save_period,
            fliplr=0.5, flipud=0.5,  # dermoscopy has no canonical orientation
            project=str(RUNS), name=name, exist_ok=False, plots=True,
        )
    run_dir = RUNS / name
    record = {
        "run": name, "run_dir": str(run_dir), "seconds": round(time.time() - t0),
        "data_root": str(DATA), "seed": a.seed, "epochs_requested": a.epochs, "batch": a.batch,
        "imgsz": a.imgsz, "pretrained": a.model, "patience": a.patience, "workers": a.workers, "cache": a.cache,
        "torch": torch.__version__,
        "ultralytics": __import__("ultralytics").__version__,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "endpoint": ("3-class melanoma / other lesion (including other cancers) / normal skin; "
                     "mixed-site dermoscopy and clinical close-ups; no hand, nail or screen validation claim"
                     if a.data in {"skin4_cls", "skin4rob_cls", "skin4scr_cls"} else
                     "mel vs other, dermoscopy, mixed body sites (HAM10000); not hand/nail/phone/tone"
                     if a.data == "ham_cls" else
                     "3-class mel / other lesion / normal skin, dermoscopy (HAM10000 + ISIC MSKCC normal skin); not hand/nail/phone"),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"train_{name}.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Verify the training environment on the RTX 3050 (4 GB) without touching any real data.

1. Disables Ultralytics analytics/sync (privacy).
2. Checks CUDA, runs an FP16 matmul on the GPU.
3. Trains YOLO26n-cls for 1 epoch on 16 SYNTHETIC noise images (2 classes) at 224 px,
   batch 4, workers 0, AMP on, and reports peak VRAM. Output goes outside OneDrive.

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\verify_env.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS; set before torch
import numpy as np
import torch
from PIL import Image

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
FIXTURE = WORK / "fixtures" / "synthetic_cls"
RUNS = WORK / "runs"


def main() -> int:
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no analytics / crash reports leave the machine
    print("ultralytics sync:", settings["sync"])

    print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
          "| cuda available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("FAIL: CUDA not available")
        return 1
    dev = torch.cuda.get_device_properties(0)
    print(f"GPU: {dev.name} | VRAM {dev.total_memory / 2**30:.2f} GiB | capability {dev.major}.{dev.minor}")
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = (a @ a).float().sum().item()
    print("fp16 matmul ok:", np.isfinite(b))

    # synthetic fixture: clearly fake noise images, never clinical data
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for cls, base in (("class_a", 60), ("class_b", 190)):
            d = FIXTURE / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(4 if split == "train" else 2):
                arr = np.clip(rng.normal(base, 40, (224, 224, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(d / f"noise_{i}.png")

    torch.cuda.reset_peak_memory_stats()
    model = YOLO("yolo26n-cls.pt")
    model.train(data=str(FIXTURE), epochs=1, imgsz=224, batch=4, workers=0, amp=True,
                device=0, seed=0, deterministic=True, project=str(RUNS), name="env_smoke",
                exist_ok=True, plots=False, verbose=False)
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"smoke train OK | peak VRAM allocated {peak:.0f} MiB")
    print("weights file:", Path(model.ckpt_path).resolve() if getattr(model, "ckpt_path", None) else "yolo26n-cls.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

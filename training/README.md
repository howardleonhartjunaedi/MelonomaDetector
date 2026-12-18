# Training environment (research only)

Offline research workflow. Nothing here is connected to the camera app (`vision/`) or the school app,
and no model output may be shown to users of those apps (see AGENTS.md).

## Environment (verified 2026-12-17)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GiB, compute 8.6 |
| Driver / max CUDA | 552.22 / 12.4 |
| Python | 3.13.17 |
| PyTorch | 2.6.0+cu124 (newest build for this driver) |
| torchvision | 0.21.0+cu124 |
| Ultralytics | 8.4.244 (AGPL-3.0; trained models are AGPL-3.0 too) |
| Pretrained weights | `yolo26n-cls.pt`, 5,786,434 B, SHA-256 `0DD6F8DBC448870AC98A3CBB7156F923F7CE21FED3755D4019169FFFFD279E81` (Ultralytics assets v8.4.0) |
| Full pin list | [`requirements-train.lock.txt`](requirements-train.lock.txt) |

Venv, weights, runs and fixtures live **outside OneDrive** in `%USERPROFILE%\nus_skin_work\`.
Ultralytics analytics sync is disabled (`settings sync=False`).

## Verify

```powershell
& "$env:USERPROFILE\nus_skin_work\.venv-train\Scripts\python.exe" -I training\verify_env.py
```

Result on 2026-12-17: CUDA available, FP16 matmul OK, AMP checks passed, 1-epoch YOLO26n-cls run on
16 synthetic noise images (224 px, batch 4, workers 0) completed; peak VRAM 105 MiB.
This proves the toolchain works. It is **not** a model result.

## Known constraint

The laptop has 7.8 GB RAM; Windows commit memory (RAM + 8 GB page file) ran out once during the
AMP check. Close large apps (browsers, extra VS Code windows) before training. Keep `workers=0`.

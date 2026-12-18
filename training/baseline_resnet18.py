"""Simple image-classification baseline on the SAME split: torchvision ResNet18 (ImageNet weights) fine-tuned.

Epoch selection uses validation AUROC. Writes per-image val scores (image_id, score) to the private dir so
training/evaluate.py reports both models with identical code.

Usage:
  & "$env:USERPROFILE\\nus_skin_work\\.venv-train\\Scripts\\python.exe" -I training\\baseline_resnet18.py [--epochs 8]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import roc_auc_score  # noqa: E402  (NumPy version; sklearn DLLs are blocked by Smart App Control)
from torchvision import datasets, models, transforms  # noqa: E402

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
DATA = WORK / "data" / "ham_cls"
PRIVATE = WORK / "private"
RUNS = WORK / "runs"
REPORTS = Path(__file__).resolve().parent / "reports"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    assert not (DATA / "test").exists(), "test split must stay locked"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = False

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_train = transforms.Compose([transforms.Resize(224), transforms.RandomHorizontalFlip(),
                                   transforms.RandomVerticalFlip(), transforms.ColorJitter(0.2, 0.2, 0.1),
                                   transforms.ToTensor(), norm])
    tf_val = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), norm])
    tr = datasets.ImageFolder(DATA / "train", tf_train)
    va = datasets.ImageFolder(DATA / "val", tf_val)
    mel = tr.class_to_idx["mel"]
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=0, generator=g)
    dl_va = torch.utils.data.DataLoader(va, batch_size=64, shuffle=False, num_workers=0)

    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net = net.cuda()
    counts = np.bincount(tr.targets)
    weight = torch.tensor(len(tr.targets) / (2 * counts), dtype=torch.float32).cuda()  # balance mel/other
    lossf = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda")

    out_dir = RUNS / f"baseline_resnet18_s{a.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best, history, t0 = -1.0, [], time.time()
    for ep in range(a.epochs):
        net.train()
        for x, yb in dl_tr:
            x, yb = x.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(x), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        net.eval(); scores = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in dl_va:
                scores.append(torch.softmax(net(x.cuda()).float(), 1)[:, mel].cpu().numpy())
        s = np.concatenate(scores); y = (np.array(va.targets) == mel).astype(int)
        auc = float(roc_auc_score(y, s))
        history.append({"epoch": ep + 1, "val_auroc": round(auc, 4)})
        print(f"epoch {ep + 1}/{a.epochs} val AUROC {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            torch.save(net.state_dict(), out_dir / "best.pt")
            with open(PRIVATE / "baseline_val_scores.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["image_id", "score"])
                w.writerows((Path(p).stem, float(v)) for (p, _), v in zip(va.samples, s))

    rec = {"model": "resnet18_imagenet_finetune", "seed": a.seed, "epochs": a.epochs, "batch": a.batch,
           "seconds": round(time.time() - t0), "best_val_auroc_epoch_selection": round(best, 4),
           "history": history, "weights": str(out_dir / "best.pt"),
           "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "train_baseline_resnet18.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

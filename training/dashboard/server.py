"""Local training-progress dashboard (research only). Standard library only.

Serves on http://127.0.0.1:8765 (localhost only). Shows AGGREGATE numbers only: per-epoch metrics,
GPU status, split counts and evaluation summaries. No images, image IDs or per-image predictions.

Run:  python training\\dashboard\\server.py      (or double-click Start-Training-Dashboard.cmd)
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "reports"
WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
RUNS = WORK / "runs"
PORT = int(os.environ.get("NUS_DASH_PORT", "8765"))


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def args_epochs(run: Path):
    try:
        for line in (run / "args.yaml").read_text(encoding="utf-8").splitlines():
            if line.startswith("epochs:"):
                return int(line.split(":", 1)[1])
    except Exception:
        pass
    return None


def yolo_runs():
    out = []
    if not RUNS.exists():
        return out
    # every YOLO classification run (has args.yaml); skip the synthetic environment smoke test
    runs = [p for p in RUNS.iterdir() if p.is_dir() and (p / "args.yaml").exists() and p.name != "env_smoke"]
    for run in sorted(runs, key=lambda p: p.stat().st_mtime):
        rows = []
        try:
            with open(run / "results.csv", newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    r = {k.strip(): v.strip() for k, v in r.items()}
                    rows.append({
                        "epoch": int(float(r["epoch"])),
                        "seconds": float(r["time"]),
                        "train_loss": float(r["train/loss"]),
                        "val_loss": float(r["val/loss"]),
                        "val_top1": float(r["metrics/accuracy_top1"]),
                    })
        except FileNotFoundError:
            pass
        record = read_json(REPORTS / f"train_{run.name}.json")
        last_write = max((p.stat().st_mtime for p in run.rglob("*") if p.is_file()), default=run.stat().st_mtime)
        out.append({
            "name": run.name, "epochs_requested": args_epochs(run), "epochs": rows,
            "finished": record is not None, "record": record,
            "seconds_since_update": round(time.time() - last_write),
        })
    return out


def gpu():
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
        name, used, total, util, temp = [x.strip() for x in q.stdout.strip().split(",")]
        return {"name": name, "mem_used_mib": int(used), "mem_total_mib": int(total),
                "util_pct": int(util), "temp_c": int(temp)}
    except Exception as e:  # GPU query is best-effort
        return {"error": type(e).__name__}


def status():
    evals = {}
    for p in sorted(REPORTS.glob("eval_*.json")):
        d = read_json(p)
        if d:
            evals[p.stem] = d
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": yolo_runs(),
        "baseline": read_json(REPORTS / "train_baseline_resnet18.json"),
        "split": read_json(REPORTS / "split_summary.json"),
        "evals": evals,
        "gpu": gpu(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body = json.dumps(status()).encode()
            ctype = "application/json"
        elif self.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            ctype = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the console quiet
        pass


if __name__ == "__main__":
    print(f"Training dashboard: http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

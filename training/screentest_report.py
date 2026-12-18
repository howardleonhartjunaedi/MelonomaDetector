"""Real screen-photo test: pair each phone scan (logs/scan_log_v2.csv, via=home-network) with the validation image
that was on the laptop screen at that moment (logs/screentest_shown.csv), then count real results per model run.

Pairing rule: a scan belongs to the most recent image shown before it, if shown at most 180 s earlier; only the
FIRST scan after each shown image counts (re-tries are reported separately). Unpaired scans are reported.

Usage: & $py -I training\\screentest_report.py
"""
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

WORK = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
LOGS = WORK / "logs"
REPORTS = Path(__file__).resolve().parent / "reports"


def t(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    shown = [dict(r, t=t(r["time"])) for r in csv.DictReader(open(LOGS / "screentest_shown.csv", encoding="utf-8"))]
    scans = [dict(r, t=t(r["time"])) for r in csv.DictReader(open(LOGS / "scan_log_v2.csv", encoding="utf-8"))
             if r["via"] == "home-network" and not r["error"]]
    used, pairs, retries, unpaired = set(), [], 0, 0
    for s in scans:
        prev = [x for x in shown if x["t"] <= s["t"] <= x["t"] + timedelta(seconds=180)]
        if not prev:
            unpaired += 1; continue
        img = prev[-1]
        if img["seq"] in used:
            retries += 1; continue
        used.add(img["seq"]); pairs.append((img, s))
    res = defaultdict(lambda: {"mel": [0, 0], "other": [0, 0], "normal": [0, 0]})
    for img, s in pairs:
        flagged = s["decision"] == "FLAGGED"
        r = res[s["run"]][img["label"]]
        r[1] += 1
        r[0] += int(flagged if img["label"] == "mel" else not flagged)  # correct = mel flagged / others not flagged
    out = {"pairs": len(pairs), "retries_ignored": retries, "unpaired_scans": unpaired, "by_run": {}}
    for run, d in res.items():
        out["by_run"][run] = {
            "melanoma_caught": d["mel"], "melanoma_caught_ci95": wilson(*d["mel"]),
            "other_correctly_not_flagged": d["other"], "normal_correctly_not_flagged": d["normal"]}
        print(f"{run}: melanoma caught {d['mel'][0]}/{d['mel'][1]} | other not flagged {d['other'][0]}/{d['other'][1]} | "
              f"normal not flagged {d['normal'][0]}/{d['normal'][1]}")
    print(f"paired scans {len(pairs)} | retries ignored {retries} | scans without a shown image {unpaired}")
    (REPORTS / "screentest_real.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Duplicate-grouping sensitivity: how many images merge at dHash distance 0..4, per source and across sources.
Reads the private manifest written by profile_sources.py; prints aggregate counts only."""
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

PRIVATE = Path(os.environ.get("NUS_PRIVATE_DIR", Path.home() / "nus_skin_work" / "private"))
rows = list(csv.DictReader(open(PRIVATE / "image_manifest.csv", encoding="utf-8")))
H = [int(r["dhash"], 16) for r in rows]


def groups(th):
    parent = list(range(len(rows)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    bands = defaultdict(list)
    for i, h in enumerate(H):
        for b in range(4):
            bands[(b, (h >> (16 * b)) & 0xFFFF)].append(i)
    big = 0
    for idx in bands.values():
        if len(idx) > 2000:
            big += 1
            continue
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                a, b = idx[x], idx[y]
                if bin(H[a] ^ H[b]).count("1") <= th:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra
    return [find(i) for i in range(len(rows))], big


print("threshold | source: images -> groups | largest group | cross-source groups")
for th in (0, 2, 4):
    g, big = groups(th)
    sizes = Counter(g)
    out = []
    for src in sorted({r["source"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["source"] == src]
        out.append(f"{src}: {len(ix)}->{len({g[i] for i in ix})}")
    srcs = defaultdict(set)
    for i, r in enumerate(rows):
        srcs[g[i]].add(r["source"])
    cross = Counter(" x ".join(sorted(s)) for s in srcs.values() if len(s) > 1)
    # HAM lesion check: how many HAM groups contain >1 lesion_id (merging different lesions = likely false merge)
    les = defaultdict(set)
    for i, r in enumerate(rows):
        if r["source"] == "hf_shards":
            les[g[i]].add(r["lesion_id"])
    multi_lesion = sum(len(v) > 1 for v in les.values())
    ham_lesions = len({r["lesion_id"] for r in rows if r["source"] == "hf_shards"})
    print(f"\n<= {th} bits (skipped degenerate buckets: {big})")
    print("  " + " | ".join(out))
    print(f"  largest group: {max(sizes.values())} images")
    print(f"  HAM groups merging >1 distinct lesion_id: {multi_lesion} (HAM has {ham_lesions} lesions)")
    for k, v in sorted(cross.items()):
        print(f"  cross-source {k}: {v}")

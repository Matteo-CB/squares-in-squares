#!/usr/bin/env python3
"""
structure_signature.py — Describe the tilted arms of each solution (family fingerprint)

For every cluster of tilted squares sharing (about) the same angle: size, angle, row
length p (squares per lattice row), side of the box it hugs, and its extent. Used to
compare puzzles that sit on the Kaggle per-puzzle frontier with puzzles that lag.

    python src/structure_signature.py 901-937 --solutions-dir solutions --frontier data/kaggle_per_puzzle_best_20261123.txt
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HALF_PI = math.pi / 2


def clusters(sq: np.ndarray, ang_tol: float = 0.03):
    a = np.mod(sq[:, 2], HALF_PI)
    tilted = (a > 0.01) & (a < HALF_PI - 0.01)
    idx = np.nonzero(tilted)[0]
    if len(idx) == 0:
        return []
    tree = cKDTree(sq[idx, :2])
    P = np.array(sorted(tree.query_pairs(1.6)), dtype=int).reshape(-1, 2)
    keep = np.abs(a[idx[P[:, 0]]] - a[idx[P[:, 1]]]) < ang_tol if len(P) else np.array([], bool)
    P = P[keep] if len(P) else P
    from scipy.sparse import coo_matrix
    m = len(idx)
    G = coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), shape=(m, m)) if len(P) else coo_matrix((m, m))
    ncomp, lab = connected_components(G, directed=False)
    out = []
    for c in range(ncomp):
        mem = idx[lab == c]
        if len(mem) < 8:
            continue
        th = float(np.median(a[mem]))
        u = np.array([math.cos(th), math.sin(th)])
        v = np.array([-math.sin(th), math.cos(th)])
        pts = sq[mem, :2]
        A, B = pts @ u, pts @ v
        rowsB = Counter(np.round(B - B.min()).astype(int))
        rowsA = Counter(np.round(A - A.min()).astype(int))
        p = max(Counter(rowsB.values()).most_common(1)[0][0], 1)
        q = max(Counter(rowsA.values()).most_common(1)[0][0], 1)
        out.append({"size": int(len(mem)), "deg": round(math.degrees(th), 2), "p_rows": p, "p_cols": q,
                    "x": (round(float(pts[:, 0].min()), 1), round(float(pts[:, 0].max()), 1)),
                    "y": (round(float(pts[:, 1].min()), 1), round(float(pts[:, 1].max()), 1))})
    out.sort(key=lambda d: -d["size"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("range")
    ap.add_argument("--solutions-dir", type=Path, default=Path("solutions"))
    ap.add_argument("--frontier", type=Path, default=Path("data/kaggle_per_puzzle_best_20261123.txt"))
    args = ap.parse_args()
    a, b = map(int, args.range.split("-"))
    best = {int(x): float(y) for x, y in re.findall(r"(\d+):([\d.]+)", args.frontier.read_text())}
    for n in range(a, b + 1):
        f = args.solutions_dir / f"n_{n:04d}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        sq = np.array(d["squares"])
        gap = d["L"] - best.get(n, d["L"])
        tag = "FRONT" if gap < 1e-4 else f"+{gap:.4f}"
        cl = clusters(sq)
        k = math.isqrt(n)
        desc = " | ".join(f"{c['size']}sq {c['deg']}deg p={c['p_rows']}/{c['p_cols']} x{c['x']} y{c['y']}" for c in cl[:4])
        print(f"n={n} j={n - k * k:2d} f={d['L'] - k:.4f} [{tag:>7}] {len(cl)} bras: {desc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

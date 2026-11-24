#!/usr/bin/env python3
"""
deep_strip_cut.py — Shell transfer k+d -> k by removing d outer L-strips (d = 1..5)

A packing of side L contains, for every corner and depth d, the sub-packing of the
squares lying inside the sub-square of side L - d anchored at the opposite corner.
lb_gap_hunter only tried d = 1; structures such as the 45-degree families transfer
between shells two or more apart. Every cut whose actual side beats the stored L for
its square count is saved (strict validation), then downward closures propagate.

    python src/deep_strip_cut.py --solutions-dir solutions [--max-depth 5]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from analytical_generators import propagate_closures_on_dir
from goal_campaign import load_all_L, load_squares
from merger import save_atomic_json
from validator import baseline_L, puzzle_score


def side(sq: np.ndarray) -> float:
    h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
    return float(max((sq[:, 0] + h).max() - (sq[:, 0] - h).min(), (sq[:, 1] + h).max() - (sq[:, 1] - h).min()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, required=True)
    ap.add_argument("--max-depth", type=int, default=5)
    args = ap.parse_args()

    L_map = load_all_L(args.solutions_dir)
    found = {}
    for n_big in range(20, 1001):
        if L_map[n_big][0] >= baseline_L(n_big) - 1e-9:
            continue
        sq = load_squares(args.solutions_dir, n_big)
        h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
        sq[:, 0] -= (sq[:, 0] - h).min()
        sq[:, 1] -= (sq[:, 1] - h).min()
        L = side(sq)
        lo_x, hi_x, lo_y, hi_y = sq[:, 0] - h, sq[:, 0] + h, sq[:, 1] - h, sq[:, 1] + h
        for d in range(1, args.max_depth + 1):
            Ls = L - d
            for x0 in (0.0, float(d)):
                for y0 in (0.0, float(d)):
                    mask = (lo_x >= x0 - 1e-12) & (hi_x <= x0 + Ls + 1e-12) & (lo_y >= y0 - 1e-12) & (hi_y <= y0 + Ls + 1e-12)
                    m = int(mask.sum())
                    if m < 2 or m > 1000:
                        continue
                    sub = sq[mask]
                    Lsub = side(sub)
                    cur = min(L_map[m][0], found.get(m, (1e9,))[0])
                    if Lsub < cur - 1e-9:
                        found[m] = (Lsub, sub, f"strip_cut_d{d}_from_{n_big}")
    print(f"candidats bruts plus petits que l'existant: {len(found)}")
    total = 0.0
    for m, (Lsub, sub, meth) in sorted(found.items()):
        old = load_all_L(args.solutions_dir)[m][0]
        ok, newL, msg = save_atomic_json(args.solutions_dir, m, sub, method=meth, safety_scale=0.0)
        if not ok and "Rejected" in msg:
            ok, newL, msg = save_atomic_json(args.solutions_dir, m, sub, method=meth, safety_scale=2e-9)
        if ok:
            g = puzzle_score(m, old) - puzzle_score(m, newL)
            total += g
            print(f"[WIN] n={m}: {old:.9f} -> {newL:.9f} ({meth}) dScore={g:+.7f}")
        else:
            print(f"[--] n={m}: {msg}")
    casc = propagate_closures_on_dir(args.solutions_dir)
    print(f"closures: +{casc} | gain direct total = {total:+.7f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

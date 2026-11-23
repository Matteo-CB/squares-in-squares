#!/usr/bin/env python3
"""
analytical_generators.py — Sprint 1 Analytical Pipeline & Closure Propagator

Imports raw analytical solutions produced by `sprint1_analytical` (or any solver),
runs Add-an-L + Downward removal closures in Python if needed, strictly certifies
every improved puzzle via `validator.py` (SAT float64 + exact mpmath interval
arithmetic + Shapely float64 + virtual side 1 + 1e-9), and writes atomic JSON
files `n_XXXX.json` into `solutions_dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from merger import save_atomic_json
from validator import baseline_L, canonicalize_squares, compute_bounding_square, puzzle_score, validate_puzzle


def load_raw_puzzles(raw_path: Path) -> Dict[int, Tuple[float, str, np.ndarray]]:
    out: Dict[int, Tuple[float, str, np.ndarray]] = {}
    with open(raw_path, "r", encoding="utf-8") as f:
        lines = iter(f)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("PUZZLE "):
                parts = line.split()
                n = int(parts[1])
                L_val = float(parts[2])
                method = parts[3]
                coords = []
                for _ in range(n):
                    x, y, a = map(float, next(lines).split())
                    coords.append((x, y, a))
                out[n] = (L_val, method, np.asarray(coords, dtype=np.float64))
    return out


def propagate_closures_on_dir(solutions_dir: Path, author: str = "Matteo Biyikli & Ajwad Daiki") -> int:
    """
    Load all existing validated `n_XXXX.json` solutions in `solutions_dir`,
    iteratively apply BOTH free closures (Add-an-L upward + Downward removal)
    to fixed point, and atomically save every newly improved puzzle after strict
    validation.
    """
    best: Dict[int, Tuple[float, np.ndarray, str]] = {}
    for jf in sorted(solutions_dir.glob("n_*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            n = int(data["n"])
            L_val = float(data["L"])
            sq = np.asarray(data["squares"], dtype=np.float64)
            meth = str(data.get("method", "loaded"))
            if L_val < baseline_L(n) - 1e-9:
                best[n] = (L_val, sq, meth)
        except Exception:
            continue

    total_saved = 0
    for _pass in range(25):
        changed = False

        # 1. Add-an-L upward propagation: (n, L) -> (n + 2*floor(L) + 1, L + 1)
        for n in range(1, 1001):
            if n not in best:
                continue
            L_cur, sq_cur, _ = best[n]
            fl = int(math.floor(L_cur + 1e-12))
            n_new = n + 2 * fl + 1
            if n_new > 1000:
                continue
            L_est = L_cur + 1.0
            inc_L = best[n_new][0] if n_new in best else baseline_L(n_new)
            if L_est >= inc_L - 1e-8:
                continue

            # Build Add-an-L packing: translate existing to min_x=0, min_y=0,
            # add small 2e-9 clearance to the new L strip so no overlap with existing
            arr = canonicalize_squares(sq_cur, safety_scale=0.0)
            L_exact, _, _, _, _ = compute_bounding_square(arr)
            gap = 2.5e-9
            L_wall = L_exact + gap
            extra = []
            # Right column: fl + 1 upright squares
            for j in range(fl + 1):
                extra.append([L_wall + 0.5, j * (1.0 + gap) + 0.5, 0.0])
            # Top row: fl upright squares
            for i in range(fl):
                extra.append([i * (1.0 + gap) + 0.5, L_wall + 0.5, 0.0])
            comb = np.vstack([arr, np.asarray(extra, dtype=np.float64)])
            # Note: arr already has safety gap >= 2e-9 from its own save!
            # Use tiny safety_scale=0 since comb already has gap >= 2e-9 everywhere, fallback to 2e-9 if needed
            saved, new_L, msg = save_atomic_json(
                solutions_dir, n_new, comb, method=f"add_L_from_{n}", author=author, safety_scale=0.0
            )
            if not saved and "Rejected" in msg:
                saved, new_L, msg = save_atomic_json(
                    solutions_dir, n_new, comb, method=f"add_L_from_{n}", author=author, safety_scale=2e-9
                )
            if saved:
                new_data = json.loads((solutions_dir / f"n_{n_new:04d}.json").read_text(encoding="utf-8"))
                best[n_new] = (new_L, np.asarray(new_data["squares"], dtype=np.float64), new_data["method"])
                total_saved += 1
                changed = True

        # 2. Downward removal propagation: n+1 -> n
        for n in range(999, 0, -1):
            if (n + 1) not in best:
                continue
            L_up, sq_up, _ = best[n + 1]
            inc_L = best[n][0] if n in best else baseline_L(n)
            if L_up >= inc_L - 1e-8:
                continue

            # Pick extreme boundary square whose removal minimizes L
            c = np.abs(np.cos(sq_up[:, 2]))
            s = np.abs(np.sin(sq_up[:, 2]))
            he = 0.5 * (c + s)
            cands = {
                int(np.argmin(sq_up[:, 0] - he)),
                int(np.argmax(sq_up[:, 0] + he)),
                int(np.argmin(sq_up[:, 1] - he)),
                int(np.argmax(sq_up[:, 1] + he)),
                len(sq_up) - 1,
            }
            best_sub = None
            best_sub_L = 1e30
            for drop in cands:
                sub = np.delete(sq_up, drop, axis=0)
                sub_L, _, _, _, _ = compute_bounding_square(sub)
                if sub_L < best_sub_L:
                    best_sub_L = sub_L
                    best_sub = sub

            saved, new_L, msg = save_atomic_json(
                solutions_dir, n, best_sub, method=f"down_prop_from_{n + 1}", author=author, safety_scale=0.0
            )
            if not saved and "Rejected" in msg:
                saved, new_L, msg = save_atomic_json(
                    solutions_dir, n, best_sub, method=f"down_prop_from_{n + 1}", author=author, safety_scale=2e-9
                )
            if saved:
                new_data = json.loads((solutions_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
                best[n] = (new_L, np.asarray(new_data["squares"], dtype=np.float64), new_data["method"])
                total_saved += 1
                changed = True

        if not changed:
            break

    return total_saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Import and certify Sprint 1 analytical solutions")
    parser.add_argument("--raw", type=Path, required=True, help="Raw puzzles file from sprint1_analytical")
    parser.add_argument("--solutions-dir", type=Path, required=True, help="Output directory for n_XXXX.json")
    parser.add_argument("--author", type=str, default="Matteo Biyikli & Ajwad Daiki")
    args = parser.parse_args()

    raw = load_raw_puzzles(args.raw)
    print(f"[IMPORT] Loaded {len(raw)} raw analytical candidates from {args.raw}")

    saved_cnt = 0
    rejected_cnt = 0
    for n in sorted(raw.keys()):
        _, method, coords = raw[n]
        ok, new_L, msg = save_atomic_json(
            args.solutions_dir,
            n=n,
            squares=coords,
            method=method,
            author=args.author,
            safety_scale=2e-9,
        )
        if ok:
            saved_cnt += 1
        elif "Rejected" in msg:
            rejected_cnt += 1
            print(f"[REJECT n={n} ({method})] {msg}", file=sys.stderr)

    print(f"[CERTIFIED] Saved {saved_cnt} strict JSONs (rejected={rejected_cnt})")

    # Run Python closure pass to ensure exact propagation after safety scaling
    extra = propagate_closures_on_dir(args.solutions_dir, author=args.author)
    print(f"[CLOSURES] Additional puzzles improved via certified closures: {extra}")

    # Diagnostic summary on Top 15 ROI
    top15 = [2, 5, 10, 6, 17, 11, 18, 26, 3, 12, 27, 37, 19, 38, 7]
    print("\n=== Top 15 ROI Status ===")
    for n in top15:
        jf = args.solutions_dir / f"n_{n:04d}.json"
        bl = baseline_L(n)
        if jf.exists():
            d = json.loads(jf.read_text(encoding="utf-8"))
            L_val = d["L"]
            meth = d["method"]
        else:
            L_val = bl
            meth = "baseline_grid"
        gain = puzzle_score(n, bl) - puzzle_score(n, L_val)
        print(f"  n={n:3d} | L0={bl:.1f} -> L={L_val:.8f} | gain={gain:+.6f} | {meth}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
vacancy_homotopy.py — Build S_n from S_{n+1}: remove one square, then compress gradually

Certified first-order optimality of the current packings means an improvement needs a
change of contact topology. A good S_{n+1} already has the right structure; removing
one well-chosen square and compressing the box by small affine steps (re-equilibrating
at each step, super_optimizer mode "homotopy") lets the arms re-tilt continuously and
absorb the vacancy. One-shot compression (drop_squeeze) crushes the structure instead.

    python src/vacancy_homotopy.py 916 --opt-bin build/super_optimizer.exe --solutions-dir solutions
    python src/vacancy_homotopy.py --sweep 900-960 ...   (targets where n+1 is relatively better)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from goal_campaign import load_all_L, load_squares, write_state_file
from merger import save_atomic_json
from validator import baseline_L, puzzle_score

HALF_PI = math.pi / 2


def contact_counts(sq: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    tree = cKDTree(sq[:, :2])
    P = np.array(sorted(tree.query_pairs(math.sqrt(2) + 0.01)), dtype=int).reshape(-1, 2)
    cnt = np.zeros(len(sq), dtype=int)
    if len(P) == 0:
        return cnt
    i, j = P[:, 0], P[:, 1]
    dx, dy = sq[j, 0] - sq[i, 0], sq[j, 1] - sq[i, 1]
    best = np.full(len(P), -np.inf)
    for phi, oth in ((sq[i, 2], sq[j, 2]), (sq[i, 2] + HALF_PI, sq[j, 2]), (sq[j, 2], sq[i, 2]), (sq[j, 2] + HALF_PI, sq[i, 2])):
        r = 0.5 * (np.abs(np.cos(oth - phi)) + np.abs(np.sin(oth - phi)))
        best = np.maximum(best, np.abs(dx * np.cos(phi) + dy * np.sin(phi)) - 0.5 - r)
    touch = best < tol
    np.add.at(cnt, i[touch], 1)
    np.add.at(cnt, j[touch], 1)
    # walls count as contacts too
    h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
    L = max((sq[:, 0] + h).max(), (sq[:, 1] + h).max())
    for lo, hi in (((sq[:, 0] - h) < tol, (sq[:, 0] + h) > L - tol), ((sq[:, 1] - h) < tol, (sq[:, 1] + h) > L - tol)):
        cnt += lo.astype(int) + hi.astype(int)
    return cnt


def candidates(sq: np.ndarray, k: int, seed: int) -> list[int]:
    cnt = contact_counts(sq)
    order = list(np.argsort(cnt, kind="stable"))
    rng = random.Random(seed)
    low = order[:k]
    rest = order[k:]
    rng.shuffle(rest)
    return [int(x) for x in low + rest[: max(2, k // 3)]]


def run_one(opt_bin: Path, n: int, L_target: float, arr: np.ndarray, seed: int, t: float):
    with tempfile.TemporaryDirectory() as td:
        init_f, out_f = Path(td) / "init.txt", Path(td) / "out.txt"
        write_state_file(init_f, arr)
        proc = subprocess.run([str(opt_bin), "homotopy", str(n), f"{L_target:.12f}", str(init_f), str(out_f),
                               str(seed), f"{t:.2f}"], capture_output=True, text=True)
        m = re.search(r"reached L=([\d.]+)", proc.stdout)
        reached = float(m.group(1)) if m else float("inf")
        if not out_f.exists():
            return reached, None
        lines = out_f.read_text(encoding="utf-8").strip().splitlines()
        return reached, np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)


def attack(n: int, args, L_map) -> tuple[float, float]:
    if n + 1 > 1000:
        return L_map[n][0], L_map[n][0]
    donor = load_squares(args.solutions_dir, n + 1)
    L_target = L_map[n][0]
    cands = candidates(donor, args.k, seed=n)
    best_reached, best_arr = float("inf"), None
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, args.opt_bin, n, L_target, np.delete(donor, c, axis=0), 1000 + c, args.time)
                for c in cands]
        for fut in concurrent.futures.as_completed(futs):
            reached, arr = fut.result()
            if reached < best_reached:
                best_reached = reached
            if arr is not None:
                h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
                Lr = max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(), (arr[:, 1] + h).max() - (arr[:, 1] - h).min())
                if best_arr is None or Lr < best_arr[0]:
                    best_arr = (Lr, arr)
    new_L = L_target
    if best_arr is not None:
        ok, sL, msg = save_atomic_json(args.solutions_dir, n, best_arr[1], method=f"vacancy_homotopy_from_{n + 1}", safety_scale=0.0)
        if not ok and "Rejected" in msg:
            ok, sL, msg = save_atomic_json(args.solutions_dir, n, best_arr[1], method=f"vacancy_homotopy_from_{n + 1}", safety_scale=2e-9)
        if ok:
            new_L = sL
    return best_reached, new_L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("ns", nargs="*", type=int)
    ap.add_argument("--sweep", type=str, default=None, help="range a-b: targets ordered from top to bottom")
    ap.add_argument("--opt-bin", type=Path, required=True)
    ap.add_argument("--solutions-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=24, help="lowest-contact squares tried as vacancy")
    ap.add_argument("--time", type=float, default=20.0, help="seconds per vacancy candidate")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    targets = list(args.ns)
    if args.sweep:
        a, b = map(int, args.sweep.split("-"))
        targets += list(range(b, a - 1, -1))      # top-down: an improved n helps n-1 next
    total = 0.0
    for n in targets:
        L_map = load_all_L(args.solutions_dir)
        if L_map[n][0] >= baseline_L(n) - 1e-9 and L_map[n + 1][0] >= baseline_L(n + 1) - 1e-9:
            continue
        old = L_map[n][0]
        reached, new = attack(n, args, L_map)
        gain = puzzle_score(n, old) - puzzle_score(n, new)
        total += gain
        tag = "WIN" if new < old - 1e-9 else "   "
        print(f"[{tag}] n={n}: L(n+1)={L_map[n + 1][0]:.6f} old L(n)={old:.6f} homotopy best={reached:.6f} -> {new:.6f} (dScore {gain:+.6f}, total {total:+.6f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

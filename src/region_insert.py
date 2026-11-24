#!/usr/bin/env python3
"""
region_insert.py — Try to fit one more square into S_n at the same side L(n)

1. Waste map: rasterise the packing (resolution RES) and measure the free area inside
   a disc of radius R around every point; windows are the local maxima.
2. For each window: the squares whose centre lies in the disc become movable, one new
   square is added at the freest point, everything else is frozen.
3. super_optimizer mode "repack" re-arranges the movable squares with many restarts
   (jiggles and fresh random layouts) at the fixed side L(n).
A success is a valid packing of n + 1 squares with side L(n) < L(n + 1): it is saved
as an improvement for n + 1 (strict validation, monotone save).

    python src/region_insert.py 913 916 --opt-bin build/super_optimizer.exe --solutions-dir solutions
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, maximum_filter

from goal_campaign import load_all_L, load_squares
from merger import save_atomic_json
from validator import baseline_L, puzzle_score

RES = 0.05


def free_mask(sq: np.ndarray, L: float):
    m = int(math.ceil(L / RES))
    xs = (np.arange(m) + 0.5) * RES
    covered = np.zeros((m, m), dtype=bool)
    for x, y, a in sq:
        c, s = math.cos(a), math.sin(a)
        h = 0.5 * (abs(c) + abs(s))
        i0, i1 = max(0, int((x - h) / RES)), min(m, int((x + h) / RES) + 2)
        j0, j1 = max(0, int((y - h) / RES)), min(m, int((y + h) / RES) + 2)
        px, py = np.meshgrid(xs[i0:i1] - x, xs[j0:j1] - y, indexing="ij")
        inside = (np.abs(px * c + py * s) <= 0.5) & (np.abs(-px * s + py * c) <= 0.5)
        covered[i0:i1, j0:j1] |= inside
    return ~covered, xs


def windows(sq: np.ndarray, L: float, R: float, top: int):
    free, xs = free_mask(sq, L)
    r = int(round(R / RES))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
    area = convolve(free.astype(np.float32), disc, mode="constant") * RES * RES
    rs = int(round(0.6 / RES))
    yy2, xx2 = np.mgrid[-rs:rs + 1, -rs:rs + 1]
    small = ((xx2 * xx2 + yy2 * yy2) <= rs * rs).astype(np.float32)
    local = convolve(free.astype(np.float32), small, mode="constant")
    peaks = (area == maximum_filter(area, size=2 * r + 1)) & (area > 0.6)
    idx = np.argwhere(peaks)
    order = np.argsort(-area[peaks])
    out = []
    for k in order:
        i, j = idx[k]
        cx, cy = xs[i], xs[j]
        if any((cx - a) ** 2 + (cy - b) ** 2 < (1.2 * R) ** 2 for a, b, *_ in out):
            continue
        # freest point near the window centre for the new square
        i0, i1 = max(0, i - r), min(len(xs), i + r + 1)
        j0, j1 = max(0, j - r), min(len(xs), j + r + 1)
        sub = local[i0:i1, j0:j1]
        pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
        nx_, ny_ = xs[i0 + pi], xs[j0 + pj]
        out.append((cx, cy, float(area[i, j]), nx_, ny_))
        if len(out) >= top:
            break
    return out


def run_repack(opt_bin, n_new, L, arr, movable, seed, t):
    with tempfile.TemporaryDirectory() as td:
        init_f, out_f = Path(td) / "init.txt", Path(td) / "out.txt"
        with open(init_f, "w", encoding="utf-8") as fh:
            fh.write(f"{n_new}\n")
            for (x, y, a), mv in zip(arr, movable):
                fh.write(f"{x:.17g} {y:.17g} {a:.17g} {int(mv)}\n")
        proc = subprocess.run([str(opt_bin), "repack", str(n_new), f"{L:.15f}", str(init_f), str(out_f), str(seed), f"{t:.2f}"],
                              capture_output=True, text=True)
        m = re.search(r"restarts=(\d+)", proc.stdout)
        restarts = int(m.group(1)) if m else 0
        if not out_f.exists():
            return restarts, None
        lines = out_f.read_text(encoding="utf-8").strip().splitlines()
        return restarts, np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)


def attack(n, args):
    sq = load_squares(args.solutions_dir, n)
    h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
    sq[:, 0] -= (sq[:, 0] - h).min()
    sq[:, 1] -= (sq[:, 1] - h).min()
    L = max((sq[:, 0] + h).max(), (sq[:, 1] + h).max())
    jobs = []
    for R in args.radii:
        for (cx, cy, area, nx_, ny_) in windows(sq, L, R, args.top):
            d2 = (sq[:, 0] - cx) ** 2 + (sq[:, 1] - cy) ** 2
            mov = d2 <= R * R
            arr = np.vstack([sq, [nx_, ny_, 0.0]])
            movable = np.append(mov, True)
            jobs.append((R, cx, cy, area, int(mov.sum()), arr, movable))
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_repack, args.opt_bin, n + 1, L, j[5], j[6], 7 + k, args.time): j for k, j in enumerate(jobs)}
        for fut in concurrent.futures.as_completed(futs):
            j = futs[fut]
            restarts, out = fut.result()
            results.append((j[0], j[1], j[2], j[3], j[4], restarts, out is not None))
            if out is not None:
                return L, out, results
    return L, None, results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("ns", nargs="*", type=int)
    ap.add_argument("--range", type=str, default=None)
    ap.add_argument("--opt-bin", type=Path, required=True)
    ap.add_argument("--solutions-dir", type=Path, required=True)
    ap.add_argument("--radii", type=float, nargs="+", default=[2.2, 3.0])
    ap.add_argument("--top", type=int, default=7)
    ap.add_argument("--time", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    targets = list(args.ns)
    if args.range:
        a, b = map(int, args.range.split("-"))
        targets += list(range(a, b + 1))
    total = 0.0
    for n in targets:
        if n + 1 > 1000:
            continue
        L_map = load_all_L(args.solutions_dir)
        if L_map[n][0] >= baseline_L(n) - 1e-9:
            continue
        L, out, res = attack(n, args)
        tried = len(res)
        if args.verbose:
            for r in sorted(res):
                print(f"   R={r[0]} centre=({r[1]:.2f},{r[2]:.2f}) free={r[3]:.2f} movable={r[4]} restarts={r[5]} ok={r[6]}")
        if out is None:
            print(f"[    ] n={n}->{n + 1}: L(n)={L:.6f} L(n+1)={L_map[n + 1][0]:.6f} | {tried} fenetres, aucune insertion", flush=True)
            continue
        old = L_map[n + 1][0]
        ok, newL, msg = save_atomic_json(args.solutions_dir, n + 1, out, method=f"region_insert_from_{n}", safety_scale=0.0)
        if not ok and "Rejected" in msg:
            ok, newL, msg = save_atomic_json(args.solutions_dir, n + 1, out, method=f"region_insert_from_{n}", safety_scale=2e-9)
        gain = puzzle_score(n + 1, old) - puzzle_score(n + 1, newL) if ok else 0.0
        total += gain
        print(f"[WIN ] n={n}->{n + 1}: L(n+1) {old:.6f} -> {newL:.6f} (dScore {gain:+.6f}, total {total:+.6f}) {msg}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

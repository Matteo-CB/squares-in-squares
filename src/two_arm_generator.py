#!/usr/bin/env python3
"""
two_arm_generator.py — Parametric "two tilted arms" constructions for the upper part of a shell

Model (side L = k + f, 0 < f < 1):
  * Arm A (left, vertical): strip x in [0, W1], W1 = m1 + f. Rows of p1 = m1 + 1 unit
    squares tilted by t1, with p1*cos(t1) + sin(t1) = W1, so a row exactly spans the
    strip. Rows are stacked vertically with pitch 1/cos(t1) (lattice translates, so
    they never overlap). The arm holds p1*cos(t1) squares per unit height instead of
    m1 for an upright grid.
  * Arm B (bottom, horizontal): same construction transposed, W2 = m2 + f.
  * Main grid: (k - m1) x (k - m2) upright squares filling [W1, L] x [W2, L] exactly.
  * The two arms meet near the bottom-left corner; squares of the two arms that
    collide there are removed greedily, then free space is filled with upright
    squares aligned to the four box corners.

`build(...)` returns an (N, 3) array of (x, y, angle) with no overlap (gap >= 0).
`scan` mode searches, for one n, the smallest f (and parameters) giving >= n
squares, writes the best layouts as init files for super_optimizer, and reports.

    python src/two_arm_generator.py scan 914 --top 5 --out build/two_arm
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

HALF_PI = math.pi / 2


# ----------------------------------------------------------------------------- geometry
def solve_theta(p: int, W: float) -> Optional[float]:
    """Angle t in (atan(1/p), pi/2) with p*cos(t) + sin(t) = W (decreasing there)."""
    lo, hi = math.atan(1.0 / p), HALF_PI
    g = lambda t: p * math.cos(t) + math.sin(t) - W  # noqa: E731
    if g(lo) < 0 or g(hi) > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def half_extent(a: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def sat_gaps(sq: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Separation (>= 0 means disjoint) between one square and many squares."""
    if len(others) == 0:
        return np.empty(0)
    x, y, a = sq
    ox, oy, oa = others[:, 0], others[:, 1], others[:, 2]
    dx, dy = ox - x, oy - y
    best = np.full(len(others), -np.inf)
    for ang in (np.full(len(others), a), oa):
        for axis_ang in (ang, ang + HALF_PI):
            cx, cy = np.cos(axis_ang), np.sin(axis_ang)
            dist = np.abs(dx * cx + dy * cy)
            r1 = 0.5 * (np.abs(np.cos(a - axis_ang)) + np.abs(np.sin(a - axis_ang)))
            r2 = 0.5 * (np.abs(np.cos(oa - axis_ang)) + np.abs(np.sin(oa - axis_ang)))
            best = np.maximum(best, dist - r1 - r2)
    return best


def vertical_arm(W: float, p: int, theta: float, y_low: float, y_high: float,
                 phase: float) -> np.ndarray:
    """Tilted-row arm in [0, W] x [y_low, y_high]; phase in [0, 1) shifts the rows."""
    c, s = math.cos(theta), math.sin(theta)
    h = 0.5 * (c + s)
    pitch = 1.0 / c
    xs = h + np.arange(p) * c                    # square centres along one row
    dys = np.arange(p) * s
    out = []
    y0 = y_low + h + phase * pitch - p * s - 2 * pitch
    r = 0
    while True:
        ys = y0 + r * pitch + dys
        if ys[0] - h > y_high:
            break
        ok = (ys - h >= y_low - 1e-12) & (ys + h <= y_high + 1e-12)
        for i in np.nonzero(ok)[0]:
            out.append((xs[i], ys[i], theta))
        r += 1
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def transpose(arr: np.ndarray) -> np.ndarray:
    """Reflect across y = x (a reflected unit square is a unit square at angle pi/2 - a)."""
    out = arr.copy()
    out[:, 0], out[:, 1] = arr[:, 1], arr[:, 0]
    out[:, 2] = np.mod(HALF_PI - arr[:, 2], HALF_PI)
    return out


def resolve_conflicts(A: np.ndarray, B: np.ndarray, W1: float, W2: float) -> Tuple[np.ndarray, np.ndarray]:
    """Drop the fewest squares so that arm A and arm B do not overlap (greedy)."""
    if len(A) == 0 or len(B) == 0:
        return A, B
    # A lives in x <= W1, B in y <= W2: only squares near that corner can collide
    near_A = np.nonzero(A[:, 1] - half_extent(A[:, 2]) < W2 + 1e-9)[0]
    near_B = np.nonzero(B[:, 0] - half_extent(B[:, 2]) < W1 + 1e-9)[0]
    conflicts = {}
    if len(near_A) and len(near_B):
        Bn = B[near_B]
        for i in near_A:
            g = sat_gaps(A[i], Bn)
            js = near_B[np.nonzero(g < -1e-12)[0]]
            if len(js):
                conflicts[("A", int(i))] = set(("B", int(j)) for j in js)
    if not conflicts:
        return A, B
    graph = {}
    for a_key, bs in conflicts.items():
        graph.setdefault(a_key, set()).update(bs)
        for b_key in bs:
            graph.setdefault(b_key, set()).add(a_key)
    removed = set()
    while True:
        live = {k: {v for v in vs if v not in removed} for k, vs in graph.items() if k not in removed}
        live = {k: vs for k, vs in live.items() if vs}
        if not live:
            break
        worst = max(live, key=lambda k: len(live[k]))
        removed.add(worst)
    keepA = np.array([i for i in range(len(A)) if ("A", i) not in removed], dtype=int)
    keepB = np.array([j for j in range(len(B)) if ("B", j) not in removed], dtype=int)
    return A[keepA], B[keepB]


def greedy_fill(squares: np.ndarray, L: float, region: Tuple[float, float, float, float]) -> np.ndarray:
    """Add upright squares aligned to each box corner inside region (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = region
    cands = []
    for i in range(int(math.ceil(max(x1 - x0, 0))) + 2):
        for j in range(int(math.ceil(max(y1 - y0, 0))) + 2):
            for cx, cy in ((i + 0.5, j + 0.5), (L - 0.5 - i, j + 0.5),
                           (i + 0.5, L - 0.5 - j), (L - 0.5 - i, L - 0.5 - j)):
                if x0 - 1e-9 <= cx - 0.5 and cx + 0.5 <= x1 + 1e-9 and y0 - 1e-9 <= cy - 0.5 and cy + 0.5 <= y1 + 1e-9:
                    cands.append((cx, cy))
    cands = sorted(set((round(a, 12), round(b, 12)) for a, b in cands), key=lambda t: (t[0] + t[1], t[0]))
    cur = squares
    added = []
    for cx, cy in cands:
        if cx - 0.5 < -1e-12 or cy - 0.5 < -1e-12 or cx + 0.5 > L + 1e-12 or cy + 0.5 > L + 1e-12:
            continue
        sq = np.array([cx, cy, 0.0])
        near = cur[(np.abs(cur[:, 0] - cx) < 1.5) & (np.abs(cur[:, 1] - cy) < 1.5)]
        if len(near) == 0 or sat_gaps(sq, near).min() >= -1e-12:
            cur = np.vstack([cur, sq])
            added.append(sq)
    return cur


def build(k: int, f: float, m1: int, m2: int, low1: float, low2: float,
          ph1: float, ph2: float) -> Optional[np.ndarray]:
    L = k + f
    W1, W2 = m1 + f, m2 + f
    t1, t2 = solve_theta(m1 + 1, W1), solve_theta(m2 + 1, W2)
    if t1 is None or t2 is None or m1 >= k or m2 >= k:
        return None
    A = vertical_arm(W1, m1 + 1, t1, low1, L, ph1)
    B = transpose(vertical_arm(W2, m2 + 1, t2, low2, L, ph2))
    A, B = resolve_conflicts(A, B, W1, W2)
    gx, gy = np.meshgrid(W1 + 0.5 + np.arange(k - m1), W2 + 0.5 + np.arange(k - m2), indexing="ij")
    G = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    sq = np.vstack([G, A, B])
    # corner zone below arm A / left of arm B, plus the two far arm ends
    sq = greedy_fill(sq, L, (0.0, 0.0, max(W1, low2 + 1.0), max(W2, low1 + 1.0)))
    sq = greedy_fill(sq, L, (0.0, L - 3.0, W1, L))
    sq = greedy_fill(sq, L, (L - 3.0, 0.0, L, W2))
    return sq


# ----------------------------------------------------------------------------- search
def count(k, f, m1, m2, low1, low2, ph1, ph2) -> int:
    sq = build(k, f, m1, m2, low1, low2, ph1, ph2)
    return -1 if sq is None else len(sq)


def scan_n(n: int, f_step: float = 0.002, phases=(0.0, 0.25, 0.5, 0.75),
           widths: Optional[List[int]] = None, lows=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
           f_max: float = 0.9999, f_min: float = 0.30, top: int = 5):
    k = math.isqrt(n)
    if widths is None:
        widths = list(range(4, min(14, k - 2)))
    results = []
    for m1, m2 in itertools.combinations_with_replacement(widths, 2):
        for low1, low2 in itertools.product(lows, lows):
            # coarse: smallest f on the grid with count >= n for the best phase pair
            best_f = None
            f = f_min
            while f <= f_max:
                ok = False
                for ph1, ph2 in itertools.product(phases, phases):
                    if count(k, f, m1, m2, low1, low2, ph1, ph2) >= n:
                        ok = True
                        best_params = (ph1, ph2)
                        break
                if ok:
                    best_f = f
                    break
                f += f_step
            if best_f is None:
                continue
            # refine f downward by bisection with the found phases
            lo, hi = best_f - f_step, best_f
            ph1, ph2 = best_params
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if count(k, mid, m1, m2, low1, low2, ph1, ph2) >= n:
                    hi = mid
                else:
                    lo = mid
            results.append((hi, m1, m2, low1, low2, ph1, ph2))
    results.sort()
    return k, results[:top]


def write_init(path: Path, sq: np.ndarray, n: int) -> None:
    # keep n squares: drop extras farthest from the box origin corner of the main grid
    if len(sq) > n:
        order = np.argsort(-(sq[:, 0] + sq[:, 1]))
        sq = np.delete(sq, order[: len(sq) - n], axis=0)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{n}\n")
        for x, y, a in sq:
            fh.write(f"{x:.17g} {y:.17g} {a:.17g}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("n", type=int)
    sc.add_argument("--top", type=int, default=5)
    sc.add_argument("--f-step", type=float, default=0.002)
    sc.add_argument("--f-min", type=float, default=0.30)
    sc.add_argument("--out", type=Path, default=Path("build/two_arm"))
    args = ap.parse_args()

    k, res = scan_n(args.n, f_step=args.f_step, f_min=args.f_min, top=args.top)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for rank, (f, m1, m2, low1, low2, ph1, ph2) in enumerate(res):
        sq = build(k, f + 1e-9, m1, m2, low1, low2, ph1, ph2)
        init = args.out / f"init_{args.n}_{rank}.txt"
        write_init(init, sq, args.n)
        report.append({"rank": rank, "L": k + f, "m1": m1, "m2": m2, "low1": low1, "low2": low2,
                       "ph1": ph1, "ph2": ph2, "count": int(len(sq)), "init": str(init)})
        print(f"#{rank} L={k + f:.6f} m1={m1} m2={m2} low=({low1},{low2}) ph=({ph1},{ph2}) count={len(sq)}")
    (args.out / f"scan_{args.n}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
band_generator.py — Corner-to-corner 45-degree band seeds for large n

Construction (advice of the competition leader for large n, public forum): a thick
band of squares tilted at 45 degrees runs from corner (0, 0) to corner (L, L); the two
remaining triangles are filled with upright unit grids anchored at the free corners
(L, 0) and (0, L), and the leftover pockets at the two band ends get upright squares
too. Band width (R rows + slack s) and offset o from the diagonal are searched per n:
for every random parameter set the smallest side L giving >= n squares is found by
bisection, and one of the best sets is returned. The seed has no overlap; it is meant
to be relaxed by super_optimizer mode "perturb_shrink" (Gensane & Ryckelynck), during
which other angles appear.

    python src/band_generator.py scan 491 --samples 600 --top 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

SQ2 = math.sqrt(2.0)
H45 = SQ2 / 2.0          # half bounding extent of a 45-degree unit square
QUARTER = math.pi / 4.0


# ----------------------------------------------------------------------------- pieces
def band_squares(L: float, R: int, o: float, pu: float, stagger: float) -> np.ndarray:
    """45-degree squares of the band: R rows parallel to the main diagonal, centred on
    v = o (v = (y - x)/sqrt 2), unit pitch along u = (x + y)/sqrt 2, row r shifted by
    (pu + r * stagger) mod 1. Only squares fully inside [0, L]^2 are kept."""
    v = o - R / 2.0 + 0.5 + np.arange(R)
    M = int(L * SQ2) + 3
    ph = (pu + stagger * np.arange(R)) % 1.0
    u = ph[:, None] + np.arange(-1, M)[None, :]
    vv = np.broadcast_to(v[:, None], u.shape)
    x = (u - vv) / SQ2
    y = (u + vv) / SQ2
    ok = (x >= H45) & (x <= L - H45) & (y >= H45) & (y <= L - H45)
    return np.stack([x[ok], y[ok], np.full(int(ok.sum()), QUARTER)], axis=1)


def triangle_counts(L: float, W: float, o: float) -> int:
    """Number of upright squares of the two corner grids that clear the band
    |v - o| <= W/2 (fast count used by the search)."""
    j = np.arange(int(L))
    yc = 0.5 + j
    yc = yc[yc <= L - 0.5 + 1e-12]
    # lower-right grid anchored at (L, 0): x_c = L - 0.5 - i, need y_c - x_c + 1 <= T1
    T1 = SQ2 * (o - W / 2.0)
    xmin = np.maximum(0.5, yc + 1.0 - T1)
    c1 = np.floor(L - 0.5 - xmin + 1e-12) + 1
    # upper-left grid anchored at (0, L): x_c = 0.5 + i, y_c = L - 0.5 - j,
    # need y_c - x_c - 1 >= T2  ->  x_c <= y_c - 1 - T2
    T2 = SQ2 * (o + W / 2.0)
    xmax = np.minimum(L - 0.5, (L - yc) - 1.0 - T2)
    c2 = np.floor(xmax - 0.5 + 1e-12) + 1
    return int(np.clip(c1, 0, None).sum() + np.clip(c2, 0, None).sum())


def triangle_squares(L: float, W: float, o: float) -> np.ndarray:
    out = []
    T1, T2 = SQ2 * (o - W / 2.0), SQ2 * (o + W / 2.0)
    k = int(L)
    for j in range(k):
        yc = 0.5 + j
        for i in range(k):
            xc = L - 0.5 - i
            if xc >= 0.5 - 1e-12 and yc - xc + 1.0 <= T1 + 1e-12:
                out.append((xc, yc, 0.0))
            xu, yu = 0.5 + i, L - 0.5 - j
            if xu <= L - 0.5 + 1e-12 and yu - xu - 1.0 >= T2 - 1e-12:
                out.append((xu, yu, 0.0))
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def sat_gap(x: float, y: float, a: float, X: np.ndarray, Y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Separating-axis gap between one unit square and many (negative = overlap)."""
    ci, si = math.cos(a), math.sin(a)
    cj, sj = np.cos(A), np.sin(A)
    dx, dy = X - x, Y - y
    dot_c = ci * cj + si * sj
    dot_s = -si * cj + ci * sj
    ext = 0.5 * (1.0 + np.abs(dot_c) + np.abs(dot_s))
    g = np.abs(dx * ci + dy * si) - ext
    g = np.maximum(g, np.abs(-dx * si + dy * ci) - ext)
    g = np.maximum(g, np.abs(dx * cj + dy * sj) - ext)
    g = np.maximum(g, np.abs(-dx * sj + dy * cj) - ext)
    return g


def fill_band_ends(sq: np.ndarray, L: float, W: float) -> np.ndarray:
    """Greedily add upright squares in the pockets left where the band meets the walls
    (lattices anchored at (0, 0) and (L, L)), checking overlaps exactly."""
    cur = sq
    k = int(L)
    dmax = min(2 * k, int(2.0 * (W + 3.0)))
    for corner in ((0, 0), (1, 1)):
        for d in range(dmax):             # sweep outward from the corner, diagonal by diagonal
            for i in range(d + 1):
                j = d - i
                if i >= k or j >= k:
                    continue
                xc = 0.5 + i if corner[0] == 0 else L - 0.5 - i
                yc = 0.5 + j if corner[1] == 0 else L - 0.5 - j
                near = (np.abs(cur[:, 0] - xc) < 1.5) & (np.abs(cur[:, 1] - yc) < 1.5)
                if near.any() and sat_gap(xc, yc, 0.0, cur[near, 0], cur[near, 1], cur[near, 2]).min() < 0.0:
                    continue
                cur = np.vstack([cur, [xc, yc, 0.0]])
    return cur


# ----------------------------------------------------------------------------- search
def count_at(L: float, R: int, s: float, o: float, pu: float, stagger: float) -> int:
    return len(band_squares(L, R, o, pu, stagger)) + triangle_counts(L, R + s, o)


def min_side(n: int, lo: float, hi: float, R: int, s: float, o: float, pu: float, stagger: float) -> Optional[float]:
    if count_at(hi, R, s, o, pu, stagger) < n:
        return None
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if count_at(mid, R, s, o, pu, stagger) >= n:
            hi = mid
        else:
            lo = mid
    return hi


def search(n: int, L_ref: float, rng: random.Random, samples: int = 300):
    """Random search over (R, s, o, pu, stagger); returns a list of
    (L_seed, params) sorted by L_seed."""
    res = []
    # A seed side reaching the next integer would allow a full wall-to-wall row of
    # ceil(L_ref) upright squares, which no relaxation can compress below that integer.
    lo, hi = max(math.sqrt(n), L_ref - 0.4), min(L_ref + 1.6, math.ceil(L_ref - 1e-9) - 1e-6)
    if hi <= lo:
        return res
    Rmax = max(2, int(0.42 * L_ref))
    for _ in range(samples):
        R = 1 + int(Rmax * rng.random() ** 2)          # thin bands are feasible far more often
        s = rng.choice([0.0, 0.1, 0.2, 0.35, 0.5])
        W = R + s
        omax = max(0.0, L_ref / SQ2 - W / 2.0 - 1.0) * 0.6
        o = rng.uniform(-omax, omax)
        pu = rng.random()
        stagger = rng.choice([0.0, 0.0, 0.5, rng.random()])
        Ls = min_side(n, lo, hi, R, s, o, pu, stagger)
        if Ls is not None:
            res.append((Ls, dict(R=R, s=s, o=o, pu=pu, stagger=stagger)))
    res.sort(key=lambda t: t[0])
    return res


def build_seed(n: int, L: float, p: dict, rng: random.Random) -> Optional[np.ndarray]:
    band = band_squares(L, p["R"], p["o"], p["pu"], p["stagger"])
    tri = triangle_squares(L, p["R"] + p["s"], p["o"])
    sq = fill_band_ends(np.vstack([band, tri]), L, p["R"] + p["s"])
    if len(sq) < n:
        return None
    extra = len(sq) - n
    if extra:
        # vacancies on the band / grid seam help the relaxation re-arrange it
        v = (sq[:, 1] - sq[:, 0]) / SQ2
        W = p["R"] + p["s"]
        seam_d = np.minimum(np.abs(v - (p["o"] - W / 2.0)), np.abs(v - (p["o"] + W / 2.0)))
        order = np.argsort(seam_d + np.array([rng.random() * 0.8 for _ in range(len(sq))]))
        sq = np.delete(sq, order[:extra], axis=0)
    return sq


def random_band_start(n: int, L_ref: float, rng: random.Random, samples: int = 600) -> Tuple[np.ndarray, str]:
    """Seed for mega_campaign strategy "band": one of the best band layouts for n."""
    cands = search(n, L_ref, rng, samples)
    if not cands:
        cands = search(n, L_ref, rng, 3 * samples)
    if not cands:
        raise ValueError(f"no band layout reaches n={n} below the next integer side")
    top = cands[: max(1, min(8, len(cands)))]
    Ls, p = top[min(len(top) - 1, int(len(top) * rng.random() ** 2))]
    for bump in (0.0, 0.002, 0.01, 0.03):
        sq = build_seed(n, Ls + bump, p, rng)
        if sq is not None:
            info = f"band R={p['R']} s={p['s']} o={p['o']:.2f} pu={p['pu']:.2f} st={p['stagger']:.2f} Lseed={Ls + bump:.4f}"
            return sq, info
    raise ValueError("band seed construction failed")


def main() -> int:
    ap = argparse.ArgumentParser(description="Corner-to-corner 45-degree band seeds")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("n", type=int)
    sc.add_argument("--samples", type=int, default=600)
    sc.add_argument("--top", type=int, default=8)
    sc.add_argument("--seed", type=int, default=1)
    sc.add_argument("--solutions-dir", type=Path, default=Path(__file__).resolve().parent.parent / "solutions")
    sc.add_argument("--out", type=Path, default=None, help="write the best seeds as init files here")
    a = ap.parse_args()
    jf = a.solutions_dir / f"n_{a.n:04d}.json"
    L_ref = float(json.loads(jf.read_text(encoding="utf-8"))["L"]) if jf.exists() else math.ceil(math.sqrt(a.n))
    rng = random.Random(a.seed)
    res = search(a.n, L_ref, rng, a.samples)
    print(f"n={a.n} L_current={L_ref:.6f}  ({len(res)} feasible parameter sets)")
    for Ls, p in res[: a.top]:
        print(f"  L_seed={Ls:.4f} (+{Ls - L_ref:.4f})  R={p['R']} s={p['s']} o={p['o']:.2f} "
              f"pu={p['pu']:.2f} stagger={p['stagger']:.2f}")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        for k, (Ls, p) in enumerate(res[: a.top]):
            sq = build_seed(a.n, Ls, p, rng)
            if sq is None:
                continue
            with open(a.out / f"band_{a.n}_{k}.txt", "w", encoding="utf-8") as fh:
                fh.write(f"{len(sq)}\n")
                for x, y, ang in sq:
                    fh.write(f"{x:.17g} {y:.17g} {ang:.17g}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

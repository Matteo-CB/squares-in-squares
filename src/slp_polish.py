#!/usr/bin/env python3
"""
slp_polish.py — Sequential linear programming polish of a packing (exact first order)

At each iteration, every near-contact pair (SAT gap < CONTACT) and every square near
the box boundary gives a constraint linearised in (dx, dy, dtheta) of each square.
A sparse LP (HiGHS) minimises dL inside a trust region; the step is then applied
with an exact SAT / bounding-box check (backtracking). Unlike the penalty L-BFGS of
super_optimizer, the LP sees all contacts at once, so it either finds a direction
that lowers L or certifies (to first order, for the current separating axes) that
none exists.

    python src/slp_polish.py 914 --solutions-dir solutions [--iters 60] [--save]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

HALF_PI = math.pi / 2
CONTACT = 0.06
EPS_FD = 1e-7


def half_ext(a):
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def pair_axes_sep(ci, ai, cj, aj):
    """Separations along the 4 SAT axes for squares i, j (arrays of shape (m,))."""
    dx, dy = cj[:, 0] - ci[:, 0], cj[:, 1] - ci[:, 1]
    out = []
    for phi, other in ((ai, aj), (ai + HALF_PI, aj), (aj, ai), (aj + HALF_PI, ai)):
        ux, uy = np.cos(phi), np.sin(phi)
        r_other = 0.5 * (np.abs(np.cos(other - phi)) + np.abs(np.sin(other - phi)))
        out.append(np.abs(dx * ux + dy * uy) - 0.5 - r_other)
    return np.stack(out, axis=1)  # (m, 4)


def bbox_L(sq):
    h = half_ext(sq[:, 2])
    return max((sq[:, 0] + h).max() - (sq[:, 0] - h).min(), (sq[:, 1] + h).max() - (sq[:, 1] - h).min())


def min_gap(sq, pairs):
    if len(pairs) == 0:
        return np.inf
    i, j = pairs[:, 0], pairs[:, 1]
    return pair_axes_sep(sq[i, :2], sq[i, 2], sq[j, :2], sq[j, 2]).max(axis=1).min()


def near_pairs(sq, cutoff):
    tree = cKDTree(sq[:, :2])
    P = np.array(sorted(tree.query_pairs(math.sqrt(2) + cutoff)), dtype=int).reshape(-1, 2)
    if len(P) == 0:
        return P
    g = pair_axes_sep(sq[P[:, 0], :2], sq[P[:, 0], 2], sq[P[:, 1], :2], sq[P[:, 1], 2]).max(axis=1)
    return P[g < cutoff]


KINK = 1e-7


def r_slopes(psi):
    """One-sided slopes of r(psi) = 0.5(|cos psi| + |sin psi|); two slopes at a kink."""
    s, c = math.sin(psi), math.cos(psi)
    if abs(s) < KINK or abs(c) < KINK:
        return (0.5, -0.5)          # r grows by 0.5|dpsi| on both sides
    return (0.5 * (-math.copysign(1.0, c) * s + math.copysign(1.0, s) * c),)


def slp_step(sq, L, rho, rho_t, margin=0.0):
    n = len(sq)
    nv = 3 * n + 1                      # dx, dy, dt per square, then dL
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    # --- pair constraints on the currently separating axis, analytic gradient:
    #     s = |p| - 0.5 - r(psi),  p = (cj - ci).u(phi),  psi = theta_other - phi
    P = near_pairs(sq, CONTACT)
    if len(P):
        i_all, j_all = P[:, 0], P[:, 1]
        base = pair_axes_sep(sq[i_all, :2], sq[i_all, 2], sq[j_all, :2], sq[j_all, 2])
        astar = base.argmax(axis=1)
        for m in range(len(P)):
            i, j, ax = int(i_all[m]), int(j_all[m]), int(astar[m])
            s0 = base[m, ax]
            owner, other = (i, j) if ax < 2 else (j, i)
            phi = sq[owner, 2] + (HALF_PI if ax % 2 == 1 else 0.0)
            ux, uy = math.cos(phi), math.sin(phi)
            dxv, dyv = sq[other, 0] - sq[owner, 0], sq[other, 1] - sq[owner, 1]
            p = dxv * ux + dyv * uy
            sg = 1.0 if p >= 0 else -1.0
            dp_dphi = sg * (-dxv * uy + dyv * ux)
            psi = sq[other, 2] - phi
            for dr in r_slopes(psi):
                # ds = sg*u.(d_other - d_owner) + (dp_dphi + dr) dth_owner - dr dth_other
                g = {3 * other: sg * ux, 3 * other + 1: sg * uy,
                     3 * owner: -sg * ux, 3 * owner + 1: -sg * uy}
                g[3 * owner + 2] = g.get(3 * owner + 2, 0.0) + dp_dphi + dr
                g[3 * other + 2] = g.get(3 * other + 2, 0.0) - dr
                for col, v in g.items():
                    rows.append(r); cols.append(col); vals.append(-v)
                rhs.append(s0 - margin); r += 1
    # --- box constraints (box fixed at [0, L + dL]); h(theta) has kinks at 0 and pi/2
    h = half_ext(sq[:, 2])
    for q in range(n):
        th = sq[q, 2]
        slopes = r_slopes(th)            # same function: h(theta) = r(theta)
        for coord, base_idx in ((sq[q, 0], 3 * q), (sq[q, 1], 3 * q + 1)):
            if coord + h[q] > L - CONTACT:   # c + dc + h + dh*dt <= L + dL
                for dh in slopes:
                    rows += [r, r, r]; cols += [base_idx, 3 * q + 2, nv - 1]
                    vals += [1.0, dh, -1.0]; rhs.append(L - coord - h[q] - margin); r += 1
            if coord - h[q] < CONTACT:       # c + dc - h - dh*dt >= 0
                for dh in slopes:
                    rows += [r, r]; cols += [base_idx, 3 * q + 2]
                    vals += [-1.0, dh]; rhs.append(coord - h[q] - margin); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    c = np.zeros(nv); c[-1] = 1.0
    bounds = []
    for q in range(n):
        bounds += [(-rho, rho), (-rho, rho), (-rho_t, rho_t)]
    bounds.append((-rho, rho))
    res = linprog(c, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method="highs")
    if res.status != 0:
        return None, 0.0
    d = res.x
    return d, d[-1]


def polish(sq, iters=60, verbose=True):
    sq = sq.copy()
    L = bbox_L(sq)
    rho, rho_t = 0.02, 0.02
    pairs_all = near_pairs(sq, 0.5)
    for it in range(iters):
        d, dL = slp_step(sq, L, rho, rho_t)
        if d is None or dL > -1e-12:
            if rho < 1e-6:
                break
            rho *= 0.5; rho_t *= 0.5
            continue
        step = np.stack([d[0:-1:3], d[1:-1:3], d[2:-1:3]], axis=1)
        alpha, accepted = 1.0, False
        for _ in range(25):
            cand = sq + alpha * step
            cand[:, 0] -= (cand[:, 0] - half_ext(cand[:, 2])).min()
            cand[:, 1] -= (cand[:, 1] - half_ext(cand[:, 2])).min()
            pairs_all = near_pairs(cand, 0.5)
            g = min_gap(cand, pairs_all)
            if g < 0:
                # second-order penetration from sliding/rotation: minimal dilation repair
                kappa = -g * 1.05 + 1e-13
                cx, cy = cand[:, 0].mean(), cand[:, 1].mean()
                cand[:, 0] = cx + (cand[:, 0] - cx) * (1 + kappa)
                cand[:, 1] = cy + (cand[:, 1] - cy) * (1 + kappa)
                cand[:, 0] -= (cand[:, 0] - half_ext(cand[:, 2])).min()
                cand[:, 1] -= (cand[:, 1] - half_ext(cand[:, 2])).min()
                g = min_gap(cand, pairs_all)
            if g >= -1e-13 and bbox_L(cand) < L - 1e-13:
                accepted = True
                break
            alpha *= 0.5
        if accepted:
            newL = bbox_L(cand)
            if verbose:
                print(f"  it={it:3d} rho={rho:.2e} LP dL={dL:+.3e} alpha={alpha:.3g} L {L:.10f} -> {newL:.10f}", flush=True)
            sq, L = cand, newL
            rho = min(rho * 1.5, 0.05); rho_t = min(rho_t * 1.5, 0.05)
        else:
            rho *= 0.3; rho_t *= 0.3
            if rho < 1e-7:
                break
    return sq, L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("ns", nargs="+", type=int)
    ap.add_argument("--solutions-dir", type=Path, default=Path("solutions"))
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--save", action="store_true", help="save improvements via merger.save_atomic_json")
    args = ap.parse_args()
    for n in args.ns:
        d = json.loads((args.solutions_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
        sq = np.array(d["squares"], dtype=np.float64)
        L0 = bbox_L(sq)
        t = time.time()
        out, L1 = polish(sq, args.iters)
        print(f"n={n}: L {L0:.10f} -> {L1:.10f} (dL={L0 - L1:.3e}) in {time.time() - t:.1f}s", flush=True)
        if args.save and L1 < L0 - 1e-9:
            sys.path.insert(0, str(Path(__file__).parent))
            from merger import save_atomic_json
            ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method=f"slp_polish", safety_scale=0.0)
            if not ok and "Rejected" in msg:
                ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method="slp_polish", safety_scale=2e-9)
            print(f"   save: {ok} {newL:.10f} {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

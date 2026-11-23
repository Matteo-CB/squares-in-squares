#!/usr/bin/env python3
"""
polish_slsqp.py — Stage 3 Continuous Nonlinear Polish (SLSQP / Active SAT Constraints)

Given an existing valid packing of n unit squares, formulates the exact continuous
nonlinear optimization problem:
    minimize    L
    subject to  all 4 corners of square i in [0, L] x [0, L]
                SAT separation along the active separating axis >= margin for all close pairs (i, j)

Iteratively updates the active separating axes and runs SciPy SLSQP, then strictly
certifies the polished solution with validator.py (virtual side 1 + 1e-9, Shapely, mpmath.iv).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

from merger import save_atomic_json
from validator import canonicalize_squares, compute_bounding_square, validate_puzzle


def _active_pairs_and_axes(arr: np.ndarray, cutoff: float = 0.25) -> List[Tuple[int, int, int, float]]:
    """
    Identify all close pairs (i, j) whose minimum SAT gap is <= cutoff, and record
    each pair's currently active separating axis (0..3) and sign (+1/-1).
    """
    n = arr.shape[0]
    active: List[Tuple[int, int, int, float]] = []
    c = np.cos(arr[:, 2])
    s = np.sin(arr[:, 2])
    he = 0.5 * (np.abs(c) + np.abs(s))

    for i in range(n):
        for j in range(i + 1, n):
            dx = arr[j, 0] - arr[i, 0]
            dy = arr[j, 1] - arr[i, 1]
            if abs(dx) > he[i] + he[j] + cutoff or abs(dy) > he[i] + he[j] + cutoff:
                continue
            ci, si = c[i], s[i]
            cj, sj = c[j], s[j]
            c_rel = abs(ci * cj + si * sj)
            s_rel = abs(-si * cj + ci * sj)
            sum_ext = 0.5 * (1.0 + c_rel + s_rel)

            projs = [
                dx * ci + dy * si,
                -dx * si + dy * ci,
                dx * cj + dy * sj,
                -dx * sj + dy * cj,
            ]
            gaps = [abs(p) - sum_ext for p in projs]
            best_ax = int(np.argmax(gaps))
            if gaps[best_ax] <= cutoff:
                sign = 1.0 if projs[best_ax] >= 0.0 else -1.0
                active.append((i, j, best_ax, sign))
    return active


def polish_packing_slsqp(
    squares: np.ndarray,
    rounds: int = 5,
    margin: float = 0.0,
    maxiter: int = 150,
) -> Tuple[np.ndarray, float]:
    """
    Run Sequential Quadratic Programming (SLSQP) to squeeze container side L while
    maintaining strict SAT separation along active separating axes.
    Uses smooth 4-corner box constraints and smooth conservative |u| -> sqrt(u^2 + 1e-16)
    so SLSQP never stalls on angle=0 kinks.
    """
    arr = canonicalize_squares(squares, safety_scale=0.0)
    n = arr.shape[0]
    best_arr = canonicalize_squares(arr, safety_scale=2e-9)
    vres0 = validate_puzzle(n, best_arr, check_canonical_angle=True, virtual_side_eps=1e-9)
    best_L = vres0.L if vres0.valid else compute_bounding_square(best_arr)[0]

    uv = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    smooth_eps = 1e-16

    for rnd in range(rounds):
        cur_L, _, _, _, _ = compute_bounding_square(arr)
        active = _active_pairs_and_axes(arr, cutoff=0.40 if rnd == 0 else 0.25)
        if not active:
            break

        z0 = np.concatenate([arr[:, 0], arr[:, 1], arr[:, 2], [cur_L]])

        def obj(z: np.ndarray) -> float:
            return float(z[-1])

        def obj_jac(z: np.ndarray) -> np.ndarray:
            g = np.zeros_like(z)
            g[-1] = 1.0
            return g

        idx_i = np.array([p[0] for p in active], dtype=np.int64)
        idx_j = np.array([p[1] for p in active], dtype=np.int64)
        axes = np.array([p[2] for p in active], dtype=np.int64)
        signs = np.array([p[3] for p in active], dtype=np.float64)

        def ineq_cons(z: np.ndarray) -> np.ndarray:
            xs = z[:n]
            ys = z[n:2 * n]
            ang = z[2 * n:3 * n]
            L_var = z[-1]

            c = np.cos(ang)
            s = np.sin(ang)

            # Smooth 4-corner box constraints (no abs() kinks at a=0 or pi/2)
            # Corner coordinates: (n, 4)
            cx = xs[:, None] + uv[None, :, 0] * c[:, None] - uv[None, :, 1] * s[:, None]
            cy = ys[:, None] + uv[None, :, 0] * s[:, None] + uv[None, :, 1] * c[:, None]
            box_c = np.concatenate([
                cx.ravel(),
                (L_var - cx).ravel(),
                cy.ravel(),
                (L_var - cy).ravel(),
            ])

            dx = xs[idx_j] - xs[idx_i]
            dy = ys[idx_j] - ys[idx_i]
            ci, si = c[idx_i], s[idx_i]
            cj, sj = c[idx_j], s[idx_j]
            dot_c = ci * cj + si * sj
            dot_s = -si * cj + ci * sj
            # Smooth conservative upper bound on |dot_c| + |dot_s|
            sum_ext = 0.5 * (
                1.0 + np.sqrt(dot_c * dot_c + smooth_eps) + np.sqrt(dot_s * dot_s + smooth_eps)
            )

            p = np.where(
                axes == 0, dx * ci + dy * si,
                np.where(
                    axes == 1, -dx * si + dy * ci,
                    np.where(axes == 2, dx * cj + dy * sj, -dx * sj + dy * cj)
                )
            )
            sat_c = signs * p - sum_ext - margin
            return np.concatenate([box_c, sat_c])

        bounds = (
            [(0.0, cur_L + 0.1)] * (2 * n)
            + [(-0.4, math.pi / 2.0 + 0.4)] * n
            + [(math.sqrt(n), cur_L + 0.1)]
        )

        res = minimize(
            obj,
            z0,
            jac=obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": ineq_cons},
            options={"maxiter": maxiter, "ftol": 1e-11, "disp": False},
        )

        cand = np.column_stack([res.x[:n], res.x[n:2 * n], res.x[2 * n:3 * n]])
        cand_safe = canonicalize_squares(cand, safety_scale=2e-9)
        vres = validate_puzzle(n, cand_safe, check_canonical_angle=True, virtual_side_eps=1e-9)
        if vres.valid and vres.L < best_L - 1e-9:
            best_L = vres.L
            best_arr = cand_safe
            arr = canonicalize_squares(cand, safety_scale=0.0)
        else:
            break

    return best_arr, best_L


def main() -> int:
    parser = argparse.ArgumentParser(description="SLSQP continuous nonlinear polisher for n_XXXX.json")
    parser.add_argument("json_file", type=Path, help="Input n_XXXX.json file to polish")
    parser.add_argument("--solutions-dir", type=Path, required=True, help="Output solutions directory")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()

    data = json.loads(args.json_file.read_text(encoding="utf-8"))
    n = int(data["n"])
    old_L = float(data["L"])
    sq = np.asarray(data["squares"], dtype=np.float64)

    polished, new_L = polish_packing_slsqp(sq, rounds=args.rounds)
    if new_L < old_L - 1e-9:
        saved, final_L, msg = save_atomic_json(
            args.solutions_dir,
            n,
            polished,
            method=f"{data.get('method', 'unknown')}+slsqp",
            safety_scale=0.0,  # already scaled & validated inside polish_packing_slsqp
        )
        print(f"[POLISH n={n}] {old_L:.10f} -> {final_L:.10f} (delta={old_L - final_L:.3e}, {msg})")
    else:
        print(f"[POLISH n={n}] No further gain (L={old_L:.10f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

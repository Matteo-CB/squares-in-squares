#!/usr/bin/env python3
"""
tilted_strip_solver.py — Slanted-lattice donor surgery + Chung-Graham (W+f)x(H+f) 4-corner
parametric solver paired with Wide-TR Contact-LP (SLP) and C++ squeeze.

Implements two complementary geometric operators:
1. Slanted-Lattice Surgery (DOWN & UP): removes/duplicates interior u-slices along the
   principal tilted lattice vector e1 = (cos theta, sin theta) alongside matching upright
   axis-aligned strips (e.g., 842 -> 785 -> 730, 536 -> 491 -> 448, 406 -> 367, 536 -> 738).
2. Parametric Chung-Graham (W+f) x (H+f) 4-Corner Gadget: places a rotated P x Q tilted
   core inside [0, W+f] x [0, K+f], fills the upright complement using exact DP prefix-sum
   row/column splits across all 4 wall-anchored lattices (BL, BR, TL, TR), and appends
   (K - W) full upright columns before Wide-TR SLP polishing and closure propagation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from slp_polish import half_ext, min_gap, near_pairs, repair_and_polish  # noqa: E402
from validator import puzzle_score  # noqa: E402


def _sat_ok_upright_vs_tilted(ux: np.ndarray, uy: np.ndarray, T: np.ndarray, tol: float) -> np.ndarray:
    """Boolean mask of upright squares (ux, uy) having SAT gap >= -tol against all squares in T."""
    if len(T) == 0:
        return np.ones(len(ux), dtype=bool)
    th = float(T[0, 2])
    c, s = math.cos(th), math.sin(th)
    r_ut = 0.5 * (abs(c) + abs(s))
    dx = ux[:, None] - T[:, 0][None, :]
    dy = uy[:, None] - T[:, 1][None, :]
    s1 = np.abs(dx) - 0.5 - r_ut
    s2 = np.abs(dy) - 0.5 - r_ut
    s3 = np.abs(dx * c + dy * s) - 0.5 - r_ut
    s4 = np.abs(-dx * s + dy * c) - 0.5 - r_ut
    gap = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))
    return gap.min(axis=1) >= -tol


def _sat_pairwise_min_gap(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """For each square in A, return min SAT gap against general-angle squares in B."""
    if len(A) == 0:
        return np.empty(0, dtype=np.float64)
    if len(B) == 0:
        return np.full(len(A), 1e9, dtype=np.float64)
    dx = A[:, 0:1] - B[:, 0][None, :]
    dy = A[:, 1:2] - B[:, 1][None, :]
    dist2 = dx * dx + dy * dy
    ca, sa = np.cos(A[:, 2])[:, None], np.sin(A[:, 2])[:, None]
    cb, sb = np.cos(B[:, 2])[None, :], np.sin(B[:, 2])[None, :]
    sep1 = np.abs(dx * ca + dy * sa) - 0.5 - 0.5 * (np.abs(ca * cb + sa * sb) + np.abs(-ca * sb + sa * cb))
    sep2 = np.abs(-dx * sa + dy * ca) - 0.5 - 0.5 * (np.abs(-sa * cb + ca * sb) + np.abs(sa * sb + ca * cb))
    sep3 = np.abs(dx * cb + dy * sb) - 0.5 - 0.5 * (np.abs(ca * cb + sa * sb) + np.abs(-sa * cb + ca * sb))
    sep4 = np.abs(-dx * sb + dy * cb) - 0.5 - 0.5 * (np.abs(-ca * sb + sa * cb) + np.abs(sa * sb + ca * cb))
    sat = np.maximum(np.maximum(sep1, sep2), np.maximum(sep3, sep4))
    sat = np.where(dist2 > 2.05, 1.0, sat)
    return sat.min(axis=1)


def _trim_or_pad(sq: np.ndarray, L_box: float, target_n: int, rng: np.random.Generator) -> Optional[np.ndarray]:
    """Adjust count to `target_n` by dropping highest-overlap/lowest-contact or probing slack slots."""
    cur = sq.copy()
    if len(cur) < target_n - 2:
        return None
    # Insert 1..2 missing squares into cleanest void on a coarse lattice if short by 1..2
    while len(cur) < target_n:
        gx, gy = np.meshgrid(np.linspace(0.5, L_box - 0.5, 18), np.linspace(0.5, L_box - 0.5, 18), indexing="ij")
        cands = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        gaps = _sat_pairwise_min_gap(cands, cur)
        best_i = int(np.argmax(gaps))
        if gaps[best_i] < -0.045:
            return None
        cur = np.vstack([cur, cands[best_i : best_i + 1]])

    while len(cur) > target_n:
        pairs = near_pairs(cur, 0.06)
        score = np.zeros(len(cur), dtype=np.float64)
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            c_cos, c_sin = np.cos(cur[:, 2]), np.sin(cur[:, 2])
            dx, dy = cur[i, 0] - cur[j, 0], cur[i, 1] - cur[j, 1]
            ci, si, cj, sj = c_cos[i], c_sin[i], c_cos[j], c_sin[j]
            s1 = np.abs(dx * ci + dy * si) - 0.5 - 0.5 * (np.abs(ci * cj + si * sj) + np.abs(-ci * sj + si * cj))
            s2 = np.abs(-dx * si + dy * ci) - 0.5 - 0.5 * (np.abs(-si * cj + ci * sj) + np.abs(si * sj + ci * cj))
            s3 = np.abs(dx * cj + dy * sj) - 0.5 - 0.5 * (np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
            s4 = np.abs(-dx * sj + dy * cj) - 0.5 - 0.5 * (np.abs(-ci * sj + si * cj) + np.abs(si * cj + ci * cj))
            gij = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))
            neg = np.maximum(0.0, -gij)
            np.add.at(score, i, neg * 200.0)
            np.add.at(score, j, neg * 200.0)
            cnt = np.zeros(len(cur), dtype=np.float64)
            np.add.at(cnt, i, 1.0)
            np.add.at(cnt, j, 1.0)
            score -= 0.25 * cnt
        score += rng.uniform(0.0, 0.02, len(cur))
        drop_k = 1 if np.any(score > 0.1) else min(len(cur) - target_n, max(1, (len(cur) - target_n) // 3))
        worst = np.argsort(-score)[:drop_k]
        keep = np.ones(len(cur), dtype=bool)
        keep[worst] = False
        cur = cur[keep]
    return cur


def chung_graham_candidates(
    n: int,
    L_inc: float,
    L_front: float,
    max_seeds: int = 5,
    seed_rng: int = 17,
) -> List[Tuple[float, float, np.ndarray, str]]:
    """
    Construct exact Chung-Graham (W+f) x (H+f) 4-corner upright + P x Q tilted core packings
    appended with (K - W) upright columns to fit [0, K+f]^2.
    """
    rng = np.random.default_rng(seed_rng + n)
    K = int(math.floor(L_inc + 1e-12))
    rem = n - K * K
    f_vals = sorted(set(round(v, 5) for v in (
        max(0.02, L_front - K + 0.0005),
        max(0.02, 0.5 * (L_front + L_inc) - K),
        max(0.02, L_inc - K - 0.001),
    )))

    # Angle and strip range tailored by square-excess rem
    degs = [21.7, 24.5, 29.0, 35.0, 45.0] if rem <= 2 else [45.0, 38.0, 31.0, 26.5, 23.0]
    W_vals = sorted(set([max(6, K - 12), max(6, K - 8), max(6, K - 5), max(6, K - 2), K]))
    if K <= 17:
        W_vals = sorted(set([max(6, K - 4), max(6, K - 2), K]))

    hits: List[Tuple[float, float, np.ndarray, str]] = []
    for f in f_vals:
        Lx_box = K + f
        for W in W_vals:
            Lx = W + f
            Ly = K + f
            # Prebuild left/right/bot/top upright rows/cols for this (W, K, f)
            xs_l = np.arange(W, dtype=np.float64) + 0.5
            xs_r = Lx - 0.5 - np.arange(W, dtype=np.float64)
            ys_b = np.arange(K, dtype=np.float64) + 0.5
            ys_t = Ly - 0.5 - np.arange(K, dtype=np.float64)

            for deg in degs:
                th = math.radians(deg)
                c, s = math.cos(th), math.sin(th)
                he = 0.5 * (abs(c) + abs(s))
                P_opts = sorted(set([max(5, W - 4), max(6, (W + K) // 2 - 2), K]))
                Q_opts = sorted(set([max(4, W - 6), max(5, W - 2), min(W + 2, K)]))
                for P in P_opts:
                    ii = np.arange(P, dtype=np.float64) - 0.5 * (P - 1)
                    for Q in Q_opts:
                        jj = np.arange(Q, dtype=np.float64) - 0.5 * (Q - 1)
                        I, J = np.meshgrid(ii, jj, indexing="ij")
                        for du, dv in ((0.0, 0.0), (0.35, 0.0), (0.0, 0.35), (0.35, 0.35)):
                            tx = 0.5 * Lx + du + I.ravel() * c - J.ravel() * s
                            ty = 0.5 * Ly + dv + I.ravel() * s + J.ravel() * c
                            in_b = (tx >= he - 0.02) & (tx <= Lx - he + 0.02) & (ty >= he - 0.02) & (ty <= Ly - he + 0.02)
                            nt = int(in_b.sum())
                            if nt < 20:
                                continue
                            T = np.column_stack([tx[in_b], ty[in_b], np.full(nt, th)])

                            for tol in (0.015, 0.028):
                                # Row-wise split: h_b bottom rows, K - h_b top rows
                                for h_b in (K // 2, max(1, K // 3), min(K - 1, (2 * K) // 3)):
                                    ys = np.concatenate([ys_b[:h_b], ys_t[: K - h_b]])
                                    XL, YL = np.meshgrid(xs_l, ys, indexing="ij")
                                    XR, YR = np.meshgrid(xs_r, ys, indexing="ij")
                                    okL = _sat_ok_upright_vs_tilted(XL.ravel(), YL.ravel(), T, tol).reshape(W, K)
                                    okR = _sat_ok_upright_vs_tilted(XR.ravel(), YR.ravel(), T, tol).reshape(W, K)
                                    prefL = np.vstack([np.zeros((1, K), dtype=int), np.cumsum(okL, axis=0)])
                                    prefR = np.vstack([np.zeros((1, K), dtype=int), np.cumsum(okR, axis=0)])
                                    sums = prefL + prefR[::-1, :]
                                    best_s = np.argmax(sums, axis=0)
                                    tot_cnt = nt + int(sums[best_s, np.arange(K)].sum()) + (K - W) * K
                                    if tot_cnt < n - 1:
                                        continue
                                    # Build actual upright coordinates
                                    u_pts = []
                                    for r_idx in range(K):
                                        s_idx = int(best_s[r_idx])
                                        for c_idx in range(s_idx):
                                            if okL[c_idx, r_idx]:
                                                u_pts.append((float(XL[c_idx, r_idx]), float(YL[c_idx, r_idx]), 0.0))
                                        for c_idx in range(W - s_idx):
                                            if okR[c_idx, r_idx]:
                                                u_pts.append((float(XR[c_idx, r_idx]), float(YR[c_idx, r_idx]), 0.0))
                                    for c_ext in range(W, K):
                                        x_c = Lx + 0.5 + (c_ext - W)
                                        for y_c in ys:
                                            u_pts.append((float(x_c), float(y_c), 0.0))
                                    arr = np.vstack([T, np.asarray(u_pts, dtype=np.float64)]) if u_pts else T
                                    arr_n = _trim_or_pad(arr, Lx_box, n, rng)
                                    if arr_n is None:
                                        continue
                                    mg = min_gap(arr_n, near_pairs(arr_n, 0.10))
                                    if mg >= -0.040:
                                        hits.append((Lx_box, mg, arr_n, f"cg_W{W}_a{deg:.0f}_P{P}x{Q}"))
                                        if len(hits) >= 20:
                                            break
                        if len(hits) >= 20:
                            break
                    if len(hits) >= 20:
                        break
                if len(hits) >= 20:
                    break
            if len(hits) >= 20:
                break

    hits.sort(key=lambda t: (round(t[0], 4), -t[1]))
    out: List[Tuple[float, float, np.ndarray, str]] = []
    seen = set()
    for Lt, mg, arr, tag in hits:
        sig = (round(Lt, 3), tag)
        if sig in seen:
            continue
        seen.add(sig)
        out.append((Lt, mg, arr, tag))
        if len(out) >= max_seeds:
            break
    return out


def slanted_donor_surgery(
    tgt_n: int,
    L_inc: float,
    solutions_dir: Path,
    donors: Tuple[int, ...] = (842, 626, 962, 536, 406, 748, 862),
    max_seeds: int = 8,
) -> List[Tuple[float, float, np.ndarray, str]]:
    """
    Slanted-lattice surgery on our best tilted+upright donor packings:
      - DOWN step(s): delete interior tilted u-slice(s) shifted by -e1 or (0,-1), plus
        matching rightmost upright column(s) & horizontal upright slice(s), then shift.
      - UP step(s): replicate interior u-slice shifted by +e1 + expand opposite upright cols.
    """
    rng = np.random.default_rng(777 + tgt_n)
    k_t = int(math.floor(L_inc + 1e-12))
    out: List[Tuple[float, float, np.ndarray, str]] = []

    for dn in donors:
        p = solutions_dir / f"n_{dn:04d}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        sq = np.asarray(d["squares"], dtype=np.float64)
        L_d = float(d["L"])
        k_d = int(math.floor(L_d + 1e-12))
        dk = tgt_n - dn  # sign tells UP vs DOWN, step count is k_t - k_d
        step_k = k_t - k_d
        if step_k == 0 or abs(step_k) > 5 or L_d + step_k > L_inc + 0.03:
            continue

        ang = np.mod(sq[:, 2], math.pi / 2)
        ang_f = np.minimum(ang, math.pi / 2 - ang)
        is_t = ang_f > 0.03
        if int(is_t.sum()) < 40:
            continue

        T = sq[is_t].copy()
        U = sq[~is_t].copy()
        th = float(np.median(T[:, 2]))
        c, s = math.cos(th), math.sin(th)
        # Rotate tilted coords along dominant y-advancing lattice vector (e1 or e2)
        vec_u = np.array([c, s]) if abs(s) >= abs(c) else np.array([-s, c])
        if vec_u[1] < 0:
            vec_u = -vec_u
        proj_u = T[:, 0] * vec_u[0] + T[:, 1] * vec_u[1]

        # Test trying 3 slice positions across interior of the tilted block
        u_lo, u_hi = float(np.quantile(proj_u, 0.25)), float(np.quantile(proj_u, 0.75))
        for u_cut in np.linspace(u_lo, u_hi, 3):
            if step_k < 0:
                m = -step_k  # number of unit steps to shrink container
                # Pick width w_u matching approx m tilted slices along vec_u
                y_cut = float(np.median(T[np.abs(proj_u - u_cut) < 1.0, 1])) if np.any(np.abs(proj_u - u_cut) < 1.0) else 0.5 * L_d
                # Delete upright columns on whichever edge has most full columns
                col_right = U[:, 0] > L_d - 0.5 - m
                col_left = U[:, 0] < 0.5 + m
                use_right = int(col_right.sum()) >= int(col_left.sum())

                for shift_mode, t_shift in (("e1", -m * vec_u), ("vert", np.array([0.0, -float(m)]))):
                    # Delete T squares in slab [u_cut - 0.5*m, u_cut + 0.5*m] along vec_u
                    slab_t = np.abs(proj_u - u_cut) <= 0.5 * m + 0.02
                    if not np.any(slab_t):
                        continue
                    keep_t = ~slab_t
                    T_new = T[keep_t].copy()
                    upper_t = proj_u[keep_t] > u_cut
                    T_new[upper_t, 0] += t_shift[0]
                    T_new[upper_t, 1] += t_shift[1]
                    if not use_right:
                        T_new[:, 0] -= float(m)

                    # Delete U squares in outer column(s) + interior y-slab [y_cut - 0.5*m, y_cut + 0.5*m]
                    if use_right:
                        keep_ux = U[:, 0] <= L_d - m - 0.05
                    else:
                        keep_ux = U[:, 0] >= m + 0.05
                    keep_uy = np.abs(U[:, 1] - y_cut) > 0.5 * m - 0.02
                    U_new = U[keep_ux & keep_uy].copy()
                    if not use_right:
                        U_new[:, 0] -= float(m)
                    upper_u = U_new[:, 1] > y_cut
                    U_new[upper_u, 1] -= float(m)

                    comb = np.vstack([T_new, U_new])
                    he_c = half_ext(comb[:, 2])
                    L_new = L_d - float(m)
                    in_b = (
                        (comb[:, 0] - he_c >= -0.025)
                        & (comb[:, 0] + he_c <= L_new + 0.025)
                        & (comb[:, 1] - he_c >= -0.025)
                        & (comb[:, 1] + he_c <= L_new + 0.025)
                    )
                    comb = comb[in_b]
                    arr_n = _trim_or_pad(comb, L_new, tgt_n, rng)
                    if arr_n is None:
                        continue
                    mg = min_gap(arr_n, near_pairs(arr_n, 0.10))
                    if mg >= -0.048:
                        out.append((L_new, mg, arr_n, f"surg_dn_{dn}->{tgt_n}_{shift_mode}_u{u_cut:.1f}"))
            else:
                # UP step: duplicate m interior tilted slices shifted along +vec_u + duplicate opposite upright col & row
                m = step_k
                y_cut = float(np.median(T[np.abs(proj_u - u_cut) < 1.0, 1])) if np.any(np.abs(proj_u - u_cut) < 1.0) else 0.5 * L_d
                slab_t = np.abs(proj_u - u_cut) <= 0.5 * m + 0.02
                if not np.any(slab_t):
                    continue
                T_upper = T[proj_u > u_cut + 0.5 * m - 0.02].copy()
                T_upper[:, 0] += m * vec_u[0]
                T_upper[:, 1] += m * vec_u[1]
                T_mid = T[slab_t].copy()
                # If m > 1, step copies incrementally by vec_u
                T_mids = []
                for step_i in range(m + 1):
                    tc = T_mid.copy()
                    tc[:, 0] += step_i * vec_u[0]
                    tc[:, 1] += step_i * vec_u[1]
                    T_mids.append(tc)
                T_new = np.vstack([T[proj_u < u_cut - 0.5 * m + 0.02]] + T_mids + [T_upper])
                # Deduplicate close tilted centers (< 0.5)
                keep_idx = []
                for idx in range(len(T_new)):
                    if not keep_idx:
                        keep_idx.append(idx)
                    else:
                        d2 = np.min((T_new[keep_idx, 0] - T_new[idx, 0]) ** 2 + (T_new[keep_idx, 1] - T_new[idx, 1]) ** 2)
                        if d2 > 0.35:
                            keep_idx.append(idx)
                T_new = T_new[keep_idx]

                # Split U vertically around y_cut and duplicate rightmost upright cols
                U_lo = U[U[:, 1] <= y_cut].copy()
                U_hi = U[U[:, 1] > y_cut].copy()
                U_hi[:, 1] += float(m)
                U_dup_row = U[np.abs(U[:, 1] - y_cut) <= 0.52].copy()
                U_x_right = U[U[:, 0] > L_d - 1.5].copy()
                U_xr_cols = []
                for ci in range(1, m + 1):
                    uc = U_x_right.copy()
                    uc[:, 0] += float(ci)
                    uc[uc[:, 1] > y_cut, 1] += float(m)
                    U_xr_cols.append(uc)
                U_all = np.vstack([U_lo, U_dup_row, U_hi] + U_xr_cols)
                L_new = L_d + float(m)
                comb = np.vstack([T_new, U_all])
                arr_n = _trim_or_pad(comb, L_new, tgt_n, rng)
                if arr_n is None:
                    continue
                mg = min_gap(arr_n, near_pairs(arr_n, 0.10))
                if mg >= -0.048:
                    out.append((L_new, mg, arr_n, f"surg_up_{dn}->{tgt_n}_u{u_cut:.1f}"))

    out.sort(key=lambda t: (round(t[0], 4), -t[1]))
    uniq, seen = [], set()
    for Lt, mg, arr, tag in out:
        key = (round(Lt, 3), tag.split("_u")[0])
        if key in seen:
            continue
        seen.add(key)
        uniq.append((Lt, mg, arr, tag))
        if len(uniq) >= max_seeds:
            break
    return uniq


def _run_cpp_squeeze(opt_bin: Path, mode: str, n: int, L_bar: float, arr: np.ndarray, seed: int, seconds: float) -> Optional[np.ndarray]:
    if not opt_bin.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        inf, outf = Path(td) / "init.txt", Path(td) / "out.txt"
        write_state_file(inf, arr)
        try:
            subprocess.run(
                [str(opt_bin), mode, str(n), f"{L_bar:.15f}", str(inf), str(outf), str(seed), f"{seconds:.2f}"],
                capture_output=True, text=True, timeout=seconds * 3 + 60,
            )
        except Exception:
            return None
        if not outf.exists():
            return None
        lines = outf.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) < n + 1:
            return None
        return np.asarray([list(map(float, ln.split())) for ln in lines[1 : n + 1]], dtype=np.float64)


def _load_lb(lb_path: Path) -> Dict[int, float]:
    raw = json.loads(lb_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {int(d.get("n", i + 1)): float(d.get("L", d.get("best_L", d.get("frontier_L")))) for i, d in enumerate(raw)}
    return {int(k): float(v) for k, v in raw.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261124.json")
    ap.add_argument("--targets", type=str, default=None, help="comma-separated n targets")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--max-n", type=int, default=970)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--max-seeds", type=int, default=8)
    ap.add_argument("--cpp-sec", type=float, default=14.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lb = _load_lb(args.lb_json) if args.lb_json.exists() else {}
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())

    if args.targets:
        targets = [int(x.strip()) for x in args.targets.split(",") if x.strip()]
    else:
        ranked = sorted(
            ((puzzle_score(n, L_now[n]) - puzzle_score(n, lb.get(n, L_now[n])), n)
             for n in range(100, args.max_n + 1)),
            reverse=True,
        )
        targets = [n for g, n in ranked[: args.top_k] if g > 5e-5]

    targets.sort()
    print(f"[INIT] score_before={score_before:.10f}, targets={targets}", flush=True)

    seed_tasks = []
    for n in targets:
        inc = L_now[n]
        fr = lb.get(n, inc - 0.005)
        c1 = slanted_donor_surgery(n, inc, args.solutions_dir, max_seeds=5)
        c2 = chung_graham_candidates(n, inc, fr, max_seeds=max(3, args.max_seeds - len(c1)))
        cands = (c1 + c2)[: args.max_seeds]
        print(f"[SEED] n={n:4d} inc={inc:.6f} fr={fr:.6f} surg={len(c1)} cg={len(c2)} "
              f"best={(round(cands[0][0], 5), round(cands[0][1], 4), cands[0][3]) if cands else None}", flush=True)
        for idx, (Lt, mg, arr, tag) in enumerate(cands):
            seed_tasks.append((n, idx, Lt, mg, arr, tag))

    if args.dry_run:
        print(f"[DRY ] total_seeds={len(seed_tasks)} in {time.time()-t0:.1f}s", flush=True)
        return 0
    if not seed_tasks:
        print("[STOP] no valid geometric seeds constructed", flush=True)
        return 1

    save_lock = threading.Lock()
    L_cur = dict(L_now)

    def solve_seed(item):
        n, idx, Lt, mg, arr, tag = item
        with save_lock:
            inc = L_cur[n]
        pol, Lp, ok = repair_and_polish(
            arr, target_L=inc + 0.005, max_overlap=0.055, iters=args.iters,
            rho_init=0.07, rho_max=0.15, margin=2.5e-9,
        )
        if not ok:
            return None
        if Lp < inc + 0.005:
            out = _run_cpp_squeeze(args.opt_bin, "perturb_shrink", n, min(Lp, inc), pol, 2000 + n * 17 + idx, args.cpp_sec)
            if out is not None:
                pol2, Lp2, ok2 = repair_and_polish(
                    out, target_L=inc, max_overlap=0.025, iters=45,
                    rho_init=0.05, rho_max=0.14, margin=2.5e-9,
                )
                if ok2 and Lp2 < Lp:
                    pol, Lp = pol2, Lp2
        with save_lock:
            cur_inc = L_cur[n]
            if Lp < cur_inc - 1e-9:
                for scale in (0.0, 2e-9, 5e-9):
                    saved, newL, msg = save_atomic_json(
                        args.solutions_dir, n, pol, method="tilted_strip_slp",
                        safety_scale=scale, source=f"tilted_strip:{tag}",
                    )
                    if saved and newL < cur_inc - 1e-9:
                        L_cur[n] = newL
                        g = puzzle_score(n, cur_inc) - puzzle_score(n, newL)
                        return ("win", n, cur_inc, newL, g, tag)
                    if "Rejected" not in msg:
                        break
        return ("near", n, inc, Lp, 0.0, tag) if Lp < inc + 0.003 else None

    wins = 0
    gain = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(solve_seed, seed_tasks), 1):
            if res is None:
                continue
            kind, n, oldL, newL, g, tag = res
            if kind == "win":
                wins += 1
                gain += g
                print(f"[WIN ] n={n:4d} {oldL:.9f} -> {newL:.9f} (+{g:.7f}) [{tag}] ({i}/{len(seed_tasks)})", flush=True)
            else:
                print(f"[NEAR] n={n:4d} {newL:.9f} vs inc={oldL:.9f} [{tag}] ({i}/{len(seed_tasks)})", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] closures propagated: +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] wins={wins} direct_gain=+{gain:.7f} score={score_after:.10f} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

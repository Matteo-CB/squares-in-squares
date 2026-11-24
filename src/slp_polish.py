#!/usr/bin/env python3
"""
slp_polish.py — Vectorized Wide-Trust-Region Sequential Linear Programming (HiGHS)
for contact-graph polishing and near-feasible packing repair.

At each iteration, every near-contact pair (SAT gap < contact) and every square near
the box boundary gives exact first-order linearised constraints in (dx, dy, dtheta)
with two-sided kink slopes at relative angles 0 and pi/2. A sparse LP (HiGHS)
minimises dL inside a trust region (or drives overlap violations to zero via elastic
slacks when repairing overlapping starts), followed by backtracking and exact SAT checks.

    python src/slp_polish.py 914 --solutions-dir solutions [--iters 80] [--save]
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
CONTACT = 0.12
KINK = 1e-7


def half_ext(a: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def bbox_L(sq: np.ndarray) -> float:
    h = half_ext(sq[:, 2])
    return float(max((sq[:, 0] + h).max() - (sq[:, 0] - h).min(),
                     (sq[:, 1] + h).max() - (sq[:, 1] - h).min()))


def shift_to_origin(sq: np.ndarray) -> tuple[np.ndarray, float]:
    out = sq.copy()
    h = half_ext(out[:, 2])
    out[:, 0] -= (out[:, 0] - h).min()
    out[:, 1] -= (out[:, 1] - h).min()
    L = float(max((out[:, 0] + h).max(), (out[:, 1] + h).max()))
    return out, L


def pair_axes_sep(ci: np.ndarray, ai: np.ndarray, cj: np.ndarray, aj: np.ndarray) -> np.ndarray:
    """Separations along the 4 SAT axes for square pairs (shape (m, 4))."""
    dx = cj[:, 0] - ci[:, 0]
    dy = cj[:, 1] - ci[:, 1]
    out = []
    for phi, other in ((ai, aj), (ai + HALF_PI, aj), (aj, ai), (aj + HALF_PI, ai)):
        ux, uy = np.cos(phi), np.sin(phi)
        r_other = 0.5 * (np.abs(np.cos(other - phi)) + np.abs(np.sin(other - phi)))
        out.append(np.abs(dx * ux + dy * uy) - 0.5 - r_other)
    return np.stack(out, axis=1)


def near_pairs(sq: np.ndarray, cutoff: float) -> np.ndarray:
    tree = cKDTree(sq[:, :2])
    pairs = tree.query_pairs(math.sqrt(2.0) + cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int64)
    g = pair_axes_sep(sq[pairs[:, 0], :2], sq[pairs[:, 0], 2],
                      sq[pairs[:, 1], :2], sq[pairs[:, 1], 2]).max(axis=1)
    return pairs[g < cutoff]


def pair_gaps(sq: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    if len(pairs) == 0:
        return np.empty(0, dtype=np.float64)
    i, j = pairs[:, 0], pairs[:, 1]
    return pair_axes_sep(sq[i, :2], sq[i, 2], sq[j, :2], sq[j, 2]).max(axis=1)


def min_gap(sq: np.ndarray, pairs: np.ndarray) -> float:
    if len(pairs) == 0:
        return math.inf
    return float(pair_gaps(sq, pairs).min())


def r_slopes(psi: float) -> tuple[float, ...]:
    """One-sided slopes of r(psi) = 0.5(|cos psi| + |sin psi|); two slopes at a kink."""
    s, c = math.sin(psi), math.cos(psi)
    if abs(s) < KINK or abs(c) < KINK:
        return (0.5, -0.5)
    return (0.5 * (-math.copysign(1.0, c) * s + math.copysign(1.0, s) * c),)


def _build_constraints(sq: np.ndarray, L: float, margin: float, contact: float,
                       rho_t: float = 0.03):
    """Vectorized assembly of active pair + box linear constraints (-ds <= s0 - margin).
    Includes exact two-sided branches for any relative/wall angle within 2.1*rho_t of a kink.
    """
    n = len(sq)
    nv_base = 3 * n + 1
    row_chunks, col_chunks, val_chunks, rhs_chunks = [], [], [], []
    r_offset = 0
    kink_pair = max(KINK, 2.1 * rho_t + 1e-6)
    kink_wall = max(KINK, 1.1 * rho_t + 1e-6)

    def _emit_pairs(ow, ot, ux_k, uy_k, sg_k, dp_k, dr_arr, rhs_arr):
        nonlocal r_offset
        cnt = len(ow)
        if not cnt:
            return
        rr = np.arange(r_offset, r_offset + cnt, dtype=np.int64)
        row_chunks.append(np.repeat(rr, 6))
        col_chunks.append(np.column_stack([
            3 * ot, 3 * ot + 1, 3 * ow, 3 * ow + 1, 3 * ow + 2, 3 * ot + 2
        ]).ravel())
        val_chunks.append(np.column_stack([
            -sg_k * ux_k, -sg_k * uy_k, sg_k * ux_k, sg_k * uy_k,
            -(dp_k + dr_arr), dr_arr
        ]).ravel())
        rhs_chunks.append(rhs_arr)
        r_offset += cnt

    P = near_pairs(sq, contact)
    if len(P):
        i_all, j_all = P[:, 0], P[:, 1]
        base = pair_axes_sep(sq[i_all, :2], sq[i_all, 2], sq[j_all, :2], sq[j_all, 2])
        astar = base.argmax(axis=1)
        m = len(P)
        s0 = base[np.arange(m), astar]

        owner = np.where(astar < 2, i_all, j_all)
        other = np.where(astar < 2, j_all, i_all)
        phi = sq[owner, 2] + np.where((astar % 2) == 1, HALF_PI, 0.0)
        ux, uy = np.cos(phi), np.sin(phi)
        dxv = sq[other, 0] - sq[owner, 0]
        dyv = sq[other, 1] - sq[owner, 1]
        p = dxv * ux + dyv * uy
        sg = np.where(p >= 0.0, 1.0, -1.0)
        dp_dphi = sg * (-dxv * uy + dyv * ux)

        psi = sq[other, 2] - phi
        s_psi, c_psi = np.sin(psi), np.cos(psi)
        near_sin = np.abs(s_psi) < kink_pair
        near_cos = np.abs(c_psi) < kink_pair
        is_kink = near_sin | near_cos

        if np.any(~is_kink):
            nk = ~is_kink
            dr_nk = 0.5 * (-np.copysign(1.0, c_psi[nk]) * s_psi[nk]
                           + np.copysign(1.0, s_psi[nk]) * c_psi[nk])
            _emit_pairs(owner[nk], other[nk], ux[nk], uy[nk], sg[nk],
                        dp_dphi[nk], dr_nk, s0[nk] - margin)

        if np.any(near_sin):
            kk = near_sin
            c_s = np.copysign(1.0, c_psi[kk])
            # Branch +: 0.5*(|cos| + sin), Branch -: 0.5*(|cos| - sin)
            dr_p = 0.5 * (-c_s * s_psi[kk] + c_psi[kk])
            dr_m = 0.5 * (-c_s * s_psi[kk] - c_psi[kk])
            d_p = np.where(s_psi[kk] >= 0.0, 0.0, -s_psi[kk])
            d_m = np.where(s_psi[kk] <= 0.0, 0.0, s_psi[kk])
            _emit_pairs(owner[kk], other[kk], ux[kk], uy[kk], sg[kk],
                        dp_dphi[kk], dr_p, s0[kk] + d_p - margin)
            _emit_pairs(owner[kk], other[kk], ux[kk], uy[kk], sg[kk],
                        dp_dphi[kk], dr_m, s0[kk] + d_m - margin)

        if np.any(near_cos & (~near_sin)):
            kk = near_cos & (~near_sin)
            s_s = np.copysign(1.0, s_psi[kk])
            # Branch +: 0.5*(cos + |sin|), Branch -: 0.5*(-cos + |sin|)
            dr_p = 0.5 * (-s_psi[kk] + s_s * c_psi[kk])
            dr_m = 0.5 * (s_psi[kk] + s_s * c_psi[kk])
            d_p = np.where(c_psi[kk] >= 0.0, 0.0, -c_psi[kk])
            d_m = np.where(c_psi[kk] <= 0.0, 0.0, c_psi[kk])
            _emit_pairs(owner[kk], other[kk], ux[kk], uy[kk], sg[kk],
                        dp_dphi[kk], dr_p, s0[kk] + d_p - margin)
            _emit_pairs(owner[kk], other[kk], ux[kk], uy[kk], sg[kk],
                        dp_dphi[kk], dr_m, s0[kk] + d_m - margin)

    n_pair_rows = r_offset

    # Box constraints (vectorized, exact two-sided branches near theta = 0 or pi/2)
    th = sq[:, 2]
    st, ct = np.sin(th), np.cos(th)
    h = 0.5 * (np.abs(ct) + np.abs(st))
    w_sin = np.abs(st) < kink_wall
    w_cos = (np.abs(ct) < kink_wall) & (~w_sin)
    th_kink = w_sin | w_cos
    dh_smooth = 0.5 * (-np.copysign(1.0, ct) * st + np.copysign(1.0, st) * ct)

    def add_box_side(mask, is_upper, axis_offset, dh_val_arr, extra_rhs=None):
        nonlocal r_offset
        idx = np.nonzero(mask)[0]
        cnt = len(idx)
        if not cnt:
            return
        rr = np.arange(r_offset, r_offset + cnt, dtype=np.int64)
        coord = sq[idx, axis_offset]
        hi = h[idx]
        dhi = dh_val_arr[idx]
        ex = extra_rhs[idx] if extra_rhs is not None else 0.0
        if is_upper:
            row_chunks.append(np.repeat(rr, 3))
            col_chunks.append(np.column_stack([3 * idx + axis_offset, 3 * idx + 2, np.full(cnt, nv_base - 1)]).ravel())
            val_chunks.append(np.column_stack([np.ones(cnt), dhi, -np.ones(cnt)]).ravel())
            rhs_chunks.append(L - coord - hi + ex - margin)
        else:
            row_chunks.append(np.repeat(rr, 2))
            col_chunks.append(np.column_stack([3 * idx + axis_offset, 3 * idx + 2]).ravel())
            val_chunks.append(np.column_stack([-np.ones(cnt), dhi]).ravel())
            rhs_chunks.append(coord - hi + ex - margin)
        r_offset += cnt

    for axis_offset in (0, 1):
        coord_all = sq[:, axis_offset]
        hi_mask = coord_all + h > L - contact
        lo_mask = coord_all - h < contact
        add_box_side(hi_mask & (~th_kink), True, axis_offset, dh_smooth)
        add_box_side(lo_mask & (~th_kink), False, axis_offset, dh_smooth)
        if np.any(w_sin):
            cs = np.copysign(1.0, ct)
            dh_p = 0.5 * (-cs * st + ct)
            dh_m = 0.5 * (-cs * st - ct)
            ex_p = np.where(st >= 0.0, 0.0, -st)
            ex_m = np.where(st <= 0.0, 0.0, st)
            add_box_side(hi_mask & w_sin, True, axis_offset, dh_p, ex_p)
            add_box_side(hi_mask & w_sin, True, axis_offset, dh_m, ex_m)
            add_box_side(lo_mask & w_sin, False, axis_offset, dh_p, ex_p)
            add_box_side(lo_mask & w_sin, False, axis_offset, dh_m, ex_m)
        if np.any(w_cos):
            ss = np.copysign(1.0, st)
            dh_p = 0.5 * (-st + ss * ct)
            dh_m = 0.5 * (st + ss * ct)
            ex_p = np.where(ct >= 0.0, 0.0, -ct)
            ex_m = np.where(ct <= 0.0, 0.0, ct)
            add_box_side(hi_mask & w_cos, True, axis_offset, dh_p, ex_p)
            add_box_side(hi_mask & w_cos, True, axis_offset, dh_m, ex_m)
            add_box_side(lo_mask & w_cos, False, axis_offset, dh_p, ex_p)
            add_box_side(lo_mask & w_cos, False, axis_offset, dh_m, ex_m)

    if r_offset == 0:
        return None, np.empty(0), 0
    rows = np.concatenate(row_chunks)
    cols = np.concatenate(col_chunks)
    vals = np.concatenate(val_chunks)
    rhs = np.concatenate(rhs_chunks)
    return (rows, cols, vals), rhs, n_pair_rows


def slp_step(sq: np.ndarray, L: float, rho: float, rho_t: float, margin: float = 0.0,
             contact: float = CONTACT):
    n = len(sq)
    nv = 3 * n + 1
    built, rhs, _ = _build_constraints(sq, L, margin, contact, rho_t=rho_t)
    if built is None:
        return None, 0.0
    rows, cols, vals = built
    A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), nv)).tocsc()
    c = np.zeros(nv)
    c[-1] = 1.0
    bounds = [(-rho, rho), (-rho, rho), (-rho_t, rho_t)] * n + [(-rho, rho)]
    res = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs")
    if res.status != 0:
        return None, 0.0
    d = res.x
    return d, float(d[-1])


def elastic_feasibility_step(sq: np.ndarray, L: float, rho: float, rho_t: float,
                             margin: float = 2.5e-9, contact: float = CONTACT):
    """
    Elastic LP feasibility step: adds per-tight-pair nonnegative slack variables
    s_k >= 0 (penalty 1e4) plus one global safety slack s_glob >= 0 (penalty 1e6)
    so the LP is always feasible and minimizes total overlap violation + dL.
    """
    n = len(sq)
    nv_base = 3 * n + 1
    built, rhs, n_pair_rows = _build_constraints(sq, L, margin, contact, rho_t=rho_t)
    if built is None:
        return None, 0.0
    rows, cols, vals = built
    n_rows = len(rhs)

    # Global slack on all pair rows (plus any negative-rhs box row)
    neg_box = np.nonzero(rhs[n_pair_rows:] < 0.0)[0] + n_pair_rows
    glob_rows = np.concatenate([np.arange(n_pair_rows, dtype=np.int64), neg_box])
    glob_col = nv_base

    # Per-row slacks on pair rows with rhs < 0.015 (violated or close to contact)
    tight_pair_rows = np.nonzero(rhs[:n_pair_rows] < 0.015)[0]
    n_slacks = len(tight_pair_rows)
    slack_cols = nv_base + 1 + np.arange(n_slacks, dtype=np.int64)

    rows_ext = np.concatenate([rows, glob_rows, tight_pair_rows])
    cols_ext = np.concatenate([cols, np.full(len(glob_rows), glob_col, dtype=np.int64), slack_cols])
    vals_ext = np.concatenate([vals, np.full(len(glob_rows), -1.0), np.full(n_slacks, -1.0)])
    nv_tot = nv_base + 1 + n_slacks

    A = coo_matrix((vals_ext, (rows_ext, cols_ext)), shape=(n_rows, nv_tot)).tocsc()
    c = np.zeros(nv_tot)
    c[nv_base - 1] = 1.0          # dL
    c[glob_col] = 1e6             # global violation fallback
    if n_slacks:
        c[nv_base + 1:] = 1e4     # per-pair violation sum

    bounds = [(-rho, rho), (-rho, rho), (-rho_t, rho_t)] * n + [(-rho, rho)] + [(0.0, None)] * (1 + n_slacks)
    res = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs")
    if res.status != 0:
        return None, 0.0
    return res.x[:nv_base], float(res.x[nv_base - 1])


def polish(sq: np.ndarray, iters: int = 80, verbose: bool = True,
           rho_init: float = 0.03, rho_max: float = 0.12,
           margin: float = 0.0, contact: float = CONTACT):
    sq, L = shift_to_origin(sq)
    rho = rho_init
    L_hist = [L]
    for it in range(iters):
        rho_t = min(rho, 0.03)
        step_contact = min(contact, max(0.06, 2.5 * rho))
        d, dL = slp_step(sq, L, rho, rho_t, margin=margin, contact=step_contact)
        if d is None or dL > -1e-12:
            if rho < 1e-6:
                break
            rho *= 0.4
            continue
        step = np.stack([d[0:-1:3], d[1:-1:3], d[2:-1:3]], axis=1)
        alpha, accepted = 1.0, False
        best_cand = None
        for _ in range(25):
            cand, _ = shift_to_origin(sq + alpha * step)
            pairs_all = near_pairs(cand, 0.45)
            g = min_gap(cand, pairs_all)
            if g < margin:
                kappa = (margin - g) * 1.05 + 1e-12
                cx, cy = cand[:, 0].mean(), cand[:, 1].mean()
                cand[:, 0] = cx + (cand[:, 0] - cx) * (1.0 + kappa)
                cand[:, 1] = cy + (cand[:, 1] - cy) * (1.0 + kappa)
                cand, _ = shift_to_origin(cand)
                g = min_gap(cand, pairs_all)
            if g >= margin - 1e-13 and bbox_L(cand) < L - 1e-12:
                accepted = True
                best_cand = cand
                break
            alpha *= 0.5
        if accepted and best_cand is not None:
            newL = bbox_L(best_cand)
            if verbose:
                print(f"  it={it:3d} rho={rho:.2e} LP dL={dL:+.3e} alpha={alpha:.3g} L {L:.10f} -> {newL:.10f}", flush=True)
            sq, L = best_cand, newL
            L_hist.append(L)
            if it >= 15 and len(L_hist) > 10 and L_hist[-11] - L < 5e-7:
                break
            if alpha >= 0.75:
                rho = min(rho * 1.35, rho_max)
            elif alpha < 0.25:
                rho = max(1e-6, rho * 0.5)
        else:
            rho *= 0.4
            L_hist.append(L)
            if rho < 1e-7 or (it >= 15 and len(L_hist) > 10 and L_hist[-11] - L < 5e-7):
                break
    return sq, L


def _inflate_to_feasible(sq: np.ndarray, margin: float = 2.5e-9) -> tuple[np.ndarray, float, bool]:
    cand, L = shift_to_origin(sq)
    for _ in range(6):
        P = near_pairs(cand, 0.35)
        g = min_gap(cand, P)
        if g >= margin:
            return cand, L, True
        kappa = (margin - g) * 1.08 + 1e-8
        cx, cy = cand[:, 0].mean(), cand[:, 1].mean()
        cand[:, 0] = cx + (cand[:, 0] - cx) * (1.0 + kappa)
        cand[:, 1] = cy + (cand[:, 1] - cy) * (1.0 + kappa)
        cand, L = shift_to_origin(cand)
    P = near_pairs(cand, 0.35)
    return cand, L, min_gap(cand, P) >= 0.0


def _elastic_repair(sq: np.ndarray, margin: float = 2.5e-9, max_iters: int = 30,
                    rho_init: float = 0.02, rho_max: float = 0.08,
                    contact: float = CONTACT, verbose: bool = False) -> tuple[np.ndarray, float, bool]:
    cur, L = shift_to_origin(sq)
    rho = min(rho_init, 0.025)

    def merit(arr: np.ndarray):
        P = near_pairs(arr, 0.35)
        gv = pair_gaps(arr, P)
        deficit = float(np.sum(np.maximum(0.0, margin - gv))) if len(gv) else 0.0
        ming = float(gv.min()) if len(gv) else math.inf
        return deficit, ming, bbox_L(arr)

    def_cur, ming_cur, L = merit(cur)
    if ming_cur >= margin:
        return cur, L, True

    for it in range(max_iters):
        if ming_cur >= margin:
            return cur, L, True
        rho_t = min(rho, 0.015)
        step_contact = min(contact, max(0.08, 2.5 * rho))
        d, _ = elastic_feasibility_step(cur, L, rho, rho_t, margin=margin, contact=step_contact)
        if d is None:
            rho *= 0.5
            if rho < 1e-6:
                break
            continue
        step = np.stack([d[0:-1:3], d[1:-1:3], d[2:-1:3]], axis=1)
        alpha, accepted = 1.0, False
        cur_score = 1e4 * def_cur + L
        for _ in range(18):
            cand, Lc = shift_to_origin(cur + alpha * step)
            def_c, ming_c, Lc = merit(cand)
            if 1e4 * def_c + Lc < cur_score - 1e-11:
                cur, def_cur, ming_cur, L = cand, def_c, ming_c, Lc
                accepted = True
                if verbose:
                    print(f"  [ELASTIC it={it:2d} r={rho:.2e}] a={alpha:.2g} def={def_cur:.3e} min_g={ming_cur:.3e} L={L:.9f}", flush=True)
                break
            alpha *= 0.5
        if accepted:
            if alpha >= 0.75:
                rho = min(rho * 1.35, rho_max)
            elif alpha < 0.25:
                rho = max(1e-6, rho * 0.5)
        else:
            rho *= 0.45
            if rho < 1e-6:
                break

    if ming_cur >= 0.0:
        return cur, L, True
    # Tiny final inflation if almost feasible
    if ming_cur > -5e-3:
        return _inflate_to_feasible(cur, margin=margin)
    return cur, L, False


def repair_and_polish(sq: np.ndarray, target_L: float | None = None,
                      max_overlap: float = 0.035, iters: int = 100,
                      rho_init: float = 0.06, rho_max: float = 0.15,
                      margin: float = 2.5e-9, verbose: bool = False) -> tuple[np.ndarray, float, bool]:
    """
    Repair an overlapping or loose packing and polish with Wide-TR HiGHS Contact-LP.
    Path A: Inflate-to-feasible + Wide-TR SLP.
    Path B (for initially overlapping layouts where Path A doesn't beat target_L):
      Elastic Feasibility LP -> Wide-TR SLP.
    """
    cand, L0 = shift_to_origin(sq)
    g0 = min_gap(cand, near_pairs(cand, 0.35))
    if g0 < -max_overlap:
        return cand, L0, False

    best_sq, best_L, best_ok = cand, L0, (g0 >= 0.0)

    # Path A: Inflate-to-Feasible + Wide-TR SLP
    inf_sq, inf_L, inf_ok = _inflate_to_feasible(cand, margin=margin)
    if inf_ok:
        pol_sq, pol_L = polish(inf_sq, iters=iters, verbose=verbose,
                               rho_init=rho_init, rho_max=rho_max,
                               margin=margin, contact=CONTACT)
        gA = min_gap(pol_sq, near_pairs(pol_sq, 0.35))
        if gA >= 0.0 and (not best_ok or pol_L < best_L):
            best_sq, best_L, best_ok = pol_sq, pol_L, True

    # Path B: Elastic Feasibility LP -> Wide-TR SLP
    need_path_b = (g0 < -1e-5) and (
        not best_ok
        or (target_L is not None and best_L >= target_L - 1e-8)
        or (target_L is None)
    )
    if need_path_b:
        el_sq, el_L, el_ok = _elastic_repair(cand, margin=margin, max_iters=15,
                                             rho_init=rho_init, rho_max=rho_max,
                                             contact=CONTACT, verbose=verbose)
        if el_ok:
            pol2_sq, pol2_L = polish(el_sq, iters=iters, verbose=verbose,
                                     rho_init=rho_init, rho_max=rho_max,
                                     margin=margin, contact=CONTACT)
            gB = min_gap(pol2_sq, near_pairs(pol2_sq, 0.35))
            if gB >= 0.0 and (not best_ok or pol2_L < best_L):
                best_sq, best_L, best_ok = pol2_sq, pol2_L, True

    return best_sq, best_L, best_ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("ns", nargs="+", type=int)
    ap.add_argument("--solutions-dir", type=Path, default=Path("solutions"))
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--rho-init", type=float, default=0.04)
    ap.add_argument("--rho-max", type=float, default=0.15)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--save", action="store_true", help="save improvements via merger.save_atomic_json")
    args = ap.parse_args()
    for n in args.ns:
        d = json.loads((args.solutions_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
        sq = np.array(d["squares"], dtype=np.float64)
        L0 = bbox_L(sq)
        t = time.time()
        out, L1 = polish(sq, args.iters, rho_init=args.rho_init, rho_max=args.rho_max, margin=args.margin)
        print(f"n={n}: L {L0:.10f} -> {L1:.10f} (dL={L0 - L1:.3e}) in {time.time() - t:.1f}s", flush=True)
        if args.save and L1 < L0 - 1e-9:
            sys.path.insert(0, str(Path(__file__).parent))
            from merger import save_atomic_json
            ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method="slp_polish", safety_scale=0.0)
            if not ok and "Rejected" in msg:
                ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method="slp_polish", safety_scale=2e-9)
            print(f"   save: {ok} {newL:.10f} {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

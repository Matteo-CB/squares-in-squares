#!/usr/bin/env python3
"""
force_hopper.py — Adaptive Force-Guided Rigid-Body LP Hopper & Deletion-Hole Search

Combines:
1. Fast Numba-compiled L-BFGS local cluster overlap relaxation + SAT geometry;
2. Warm-started HiGHS rigid-body compactor & incremental LocalLP surrogate (~1 ms/eval);
3. Adaptive unwelding (loose cores -> tilted blocks -> high-dual-load squares) so rigid
   analytical packings can also escape local basins;
4. Direct multi-seed search, n+1 -> n deletion-hole seeding, and C++ escape chaining,
   followed by full-square unwelded polishing, SLP tightening, strict certification,
   and closure propagation.
"""

from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import highspy
import numba as nb
import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import load_squares, write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from region_insert import windows as find_disc_windows  # noqa: E402
from slp_polish import repair_and_polish  # noqa: E402
from validator import puzzle_score  # noqa: E402

HALF_PI = math.pi / 2.0
INF = highspy.kHighsInf


@nb.njit(cache=True)
def pair_gap(xi: float, yi: float, ti: float, xj: float, yj: float, tj: float) -> float:
    dx = xj - xi
    dy = yj - yi
    d = tj - ti
    r = 0.5 * (abs(math.cos(d)) + abs(math.sin(d)))
    ci = math.cos(ti)
    si = math.sin(ti)
    cj = math.cos(tj)
    sj = math.sin(tj)
    best = max(
        abs(dx * ci + dy * si),
        abs(-dx * si + dy * ci),
        abs(dx * cj + dy * sj),
        abs(-dx * sj + dy * cj),
    )
    return best - 0.5 - r


@nb.njit(cache=True)
def corners(P: np.ndarray) -> np.ndarray:
    n = P.shape[0]
    C = np.empty((n, 4, 2))
    for i in range(n):
        c = math.cos(P[i, 2])
        s = math.sin(P[i, 2])
        hx = 0.5 * (c - s)
        hy = 0.5 * (s + c)
        C[i, 0, 0] = P[i, 0] + hx
        C[i, 0, 1] = P[i, 1] + hy
        C[i, 1, 0] = P[i, 0] - hy
        C[i, 1, 1] = P[i, 1] + hx
        C[i, 2, 0] = P[i, 0] - hx
        C[i, 2, 1] = P[i, 1] - hy
        C[i, 3, 0] = P[i, 0] + hy
        C[i, 3, 1] = P[i, 1] - hx
    return C


@nb.njit(cache=True)
def extent(P: np.ndarray) -> Tuple[float, float]:
    lo = 1e18
    hi = -1e18
    for i in range(P.shape[0]):
        w = 0.5 * (abs(math.cos(P[i, 2])) + abs(math.sin(P[i, 2])))
        for a in range(2):
            if P[i, a] - w < lo:
                lo = P[i, a] - w
            if P[i, a] + w > hi:
                hi = P[i, a] + w
    return lo, hi


@nb.njit(cache=True)
def side(P: np.ndarray) -> float:
    xl = 1e18
    xh = -1e18
    yl = 1e18
    yh = -1e18
    for i in range(P.shape[0]):
        w = 0.5 * (abs(math.cos(P[i, 2])) + abs(math.sin(P[i, 2])))
        xl = min(xl, P[i, 0] - w)
        xh = max(xh, P[i, 0] + w)
        yl = min(yl, P[i, 1] - w)
        yh = max(yh, P[i, 1] + w)
    return max(xh - xl, yh - yl)


@nb.njit(cache=True)
def neighbour_pairs(P: np.ndarray, cut: float) -> np.ndarray:
    n = P.shape[0]
    xs = P[:, 0]
    ys = P[:, 1]
    x0 = xs.min()
    y0 = ys.min()
    nx = int((xs.max() - x0) / cut) + 1
    ny = int((ys.max() - y0) / cut) + 1
    head = -np.ones(nx * ny, np.int64)
    nxt = -np.ones(n, np.int64)
    for i in range(n):
        c = int((xs[i] - x0) / cut) + nx * int((ys[i] - y0) / cut)
        nxt[i] = head[c]
        head[c] = i
    cap = n * 12 + 16
    out = np.empty((cap, 2), np.int64)
    k = 0
    c2 = cut * cut
    for i in range(n):
        ci = int((xs[i] - x0) / cut)
        cj = int((ys[i] - y0) / cut)
        for a in range(max(0, ci - 1), min(nx, ci + 2)):
            for b in range(max(0, cj - 1), min(ny, cj + 2)):
                j = head[a + nx * b]
                while j >= 0:
                    if j > i:
                        dx = xs[j] - xs[i]
                        dy = ys[j] - ys[i]
                        if dx * dx + dy * dy < c2:
                            if k == cap:
                                cap *= 2
                                bigger = np.empty((cap, 2), np.int64)
                                bigger[:k] = out[:k]
                                out = bigger
                            out[k, 0] = i
                            out[k, 1] = j
                            k += 1
                    j = nxt[j]
    return out[:k].copy()


@nb.njit(cache=True)
def min_gap_over(P: np.ndarray, pairs: np.ndarray) -> float:
    m = 1e9
    for p in range(pairs.shape[0]):
        i = pairs[p, 0]
        j = pairs[p, 1]
        dx = P[j, 0] - P[i, 0]
        dy = P[j, 1] - P[i, 1]
        if dx * dx + dy * dy < 2.0000001:
            g = pair_gap(P[i, 0], P[i, 1], P[i, 2], P[j, 0], P[j, 1], P[j, 2])
            if g < m:
                m = g
    return m


def min_gap(P: np.ndarray) -> float:
    P = np.ascontiguousarray(P, dtype=np.float64)
    return 1e9 if len(P) < 2 else float(min_gap_over(P, neighbour_pairs(P, 1.4143)))


@nb.njit(cache=True)
def min_gap_strict(P: np.ndarray) -> float:
    n = P.shape[0]
    m = 1e9
    for i in range(n):
        hi = (P[i, 0] * 2.0 == math.floor(P[i, 0] * 2.0)) and (P[i, 1] * 2.0 == math.floor(P[i, 1] * 2.0))
        for j in range(i + 1, n):
            dx = P[j, 0] - P[i, 0]
            dy = P[j, 1] - P[i, 1]
            if dx * dx + dy * dy < 2.0000001:
                hj = (P[j, 0] * 2.0 == math.floor(P[j, 0] * 2.0)) and (P[j, 1] * 2.0 == math.floor(P[j, 1] * 2.0))
                if P[i, 2] == 0.0 and P[j, 2] == 0.0 and hi and hj:
                    g = max(abs(dx), abs(dy)) - 1.0
                    if g >= 0.0:
                        continue
                else:
                    g = pair_gap(P[i, 0], P[i, 1], P[i, 2], P[j, 0], P[j, 1], P[j, 2])
                if g < m:
                    m = g
    return m


def to_origin(P: np.ndarray) -> np.ndarray:
    P = np.array(P, dtype=np.float64, copy=True)
    w = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
    P[:, 0] -= (P[:, 0] - w).min()
    P[:, 1] -= (P[:, 1] - w).min()
    return P


def fold(t: np.ndarray) -> np.ndarray:
    arr = np.asarray(t, dtype=np.float64)
    return arr - HALF_PI * np.round(arr / HALF_PI)


def open_contacts(P: np.ndarray, target: float = 3e-12) -> Optional[np.ndarray]:
    P = np.array(P, dtype=np.float64, copy=True)
    a = fold(P[:, 2])
    a[np.abs(a) < 1e-15] = 0.0
    P[:, 2] = a
    C = corners(P)
    P[:, 0] -= C[:, :, 0].min()
    P[:, 1] -= C[:, :, 1].min()
    for _ in range(60):
        g = min_gap_strict(P)
        if g >= target:
            return P
        lam = (target - g) * 1.5 + 1e-13
        if lam > 0.01:
            return None
        P[:, 0] *= 1.0 + lam
        P[:, 1] *= 1.0 + lam
    return None


@nb.njit(cache=True)
def _find(par: np.ndarray, i: int) -> int:
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


@nb.njit(cache=True)
def _weld(P: np.ndarray, pairs: np.ndarray, tol: float) -> np.ndarray:
    n = P.shape[0]
    par = np.arange(n)
    for p in range(pairs.shape[0]):
        i = pairs[p, 0]
        j = pairs[p, 1]
        d = P[j, 2] - P[i, 2]
        d = d - HALF_PI * round(d / HALF_PI)
        if abs(d) > tol:
            continue
        c = math.cos(P[i, 2])
        s = math.sin(P[i, 2])
        dx = P[j, 0] - P[i, 0]
        dy = P[j, 1] - P[i, 1]
        u = dx * c + dy * s
        v = -dx * s + dy * c
        if (abs(abs(u) - 1.0) < tol and abs(v) < tol) or (abs(abs(v) - 1.0) < tol and abs(u) < tol):
            a = _find(par, i)
            b = _find(par, j)
            if a != b:
                par[a] = b
    out = np.empty(n, np.int64)
    for i in range(n):
        out[i] = _find(par, i)
    return out


def find_bodies(P: np.ndarray, tol: float = 1e-3, singles: Optional[np.ndarray] = None):
    P = np.ascontiguousarray(P, dtype=np.float64)
    n = P.shape[0]
    root = _weld(P, neighbour_pairs(P, 1.2), tol) if n > 1 else np.zeros(n, np.int64)
    if singles is not None and len(singles):
        root = root.copy()
        root[np.asarray(singles, dtype=np.int64)] = n + np.arange(len(singles))
    _, body = np.unique(root, return_inverse=True)
    size = np.bincount(body)
    upright = np.zeros(len(size), bool)
    np.logical_or.at(upright, body, np.abs(fold(P[:, 2])) < 1e-9)
    kind = np.where(upright & (size > 1), 2, 3).astype(np.int64)
    start = np.zeros(len(size), np.int64)
    start[1:] = np.cumsum(kind)[:-1]
    return body.astype(np.int64), kind, start, size


def body_centres(P: np.ndarray, body: np.ndarray, size: np.ndarray) -> np.ndarray:
    c = np.zeros((len(size), 2))
    np.add.at(c[:, 0], body, P[:, 0])
    np.add.at(c[:, 1], body, P[:, 1])
    return c / size[:, None]


@nb.njit(cache=True)
def move_bodies(P: np.ndarray, body: np.ndarray, ref: np.ndarray, start: np.ndarray, kind: np.ndarray, x: np.ndarray) -> np.ndarray:
    Q = P.copy()
    for i in range(P.shape[0]):
        A = body[i]
        s = start[A]
        if kind[A] == 3:
            ph = x[s + 2]
            rx = P[i, 0] - ref[A, 0]
            ry = P[i, 1] - ref[A, 1]
            c = math.cos(ph)
            sn = math.sin(ph)
            Q[i, 0] = ref[A, 0] + x[s] + c * rx - sn * ry
            Q[i, 1] = ref[A, 1] + x[s + 1] + sn * rx + c * ry
            Q[i, 2] = P[i, 2] + ph
        else:
            Q[i, 0] = P[i, 0] + x[s]
            Q[i, 1] = P[i, 1] + x[s + 1]
    return Q


@nb.njit(cache=True)
def _branches(c: float, s: float) -> Tuple[float, float, float]:
    s1 = 1.0 if c >= 0 else -1.0
    s2 = 1.0 if s >= 0 else -1.0
    da = 0.5 * (-s1 * s + s2 * c)
    if abs(s) <= abs(c):
        return da, 0.5 * (-s1 * s - s2 * c), abs(s)
    return da, 0.5 * (s1 * s + s2 * c), abs(c)


@nb.njit(cache=True)
def lp_rows(
    P: np.ndarray,
    body: np.ndarray,
    ref: np.ndarray,
    start: np.ndarray,
    kind: np.ndarray,
    pairs: np.ndarray,
    walls: np.ndarray,
    nv: int,
    r: float,
    S: float,
    fixed: bool,
):
    KINK = 0.12
    npair = pairs.shape[0]
    nwall = walls.shape[0]
    maxrow = 2 * npair + 4 * nwall
    rstart = np.empty(maxrow + 1, np.int32)
    rhs = np.empty(maxrow)
    ri = np.empty(maxrow, np.int64)
    rj = np.empty(maxrow, np.int64)
    idx = np.empty(maxrow * 13 + 1, np.int32)
    val = np.empty(maxrow * 13 + 1)
    cut = 6.0 * r + 1e-6
    k = 0
    row = 0
    for p in range(npair):
        i = pairs[p, 0]
        j = pairs[p, 1]
        dx = P[j, 0] - P[i, 0]
        dy = P[j, 1] - P[i, 1]
        ti = P[i, 2]
        tj = P[j, 2]
        ci = math.cos(ti)
        si = math.sin(ti)
        cj = math.cos(tj)
        sj = math.sin(tj)
        d = tj - ti
        cd = math.cos(d)
        sd = math.sin(d)
        rho = 0.5 * (abs(cd) + abs(sd))
        best = -1e9
        kb = 0
        pb = 0.0
        for q in range(4):
            if q == 0:
                ax = ci
                ay = si
            elif q == 1:
                ax = -si
                ay = ci
            elif q == 2:
                ax = cj
                ay = sj
            else:
                ax = -sj
                ay = cj
            pr = dx * ax + dy * ay
            g = abs(pr) - 0.5 - rho
            if g > best:
                best = g
                kb = q
                pb = pr
        reach = best <= cut
        if (not reach) and (not fixed):
            continue
        if kb == 0:
            ax = ci
            ay = si
            apx = -si
            apy = ci
        elif kb == 1:
            ax = -si
            ay = ci
            apx = -ci
            apy = -si
        elif kb == 2:
            ax = cj
            ay = sj
            apx = -sj
            apy = cj
        else:
            ax = -sj
            ay = cj
            apx = -cj
            apy = -sj
        sg = 1.0 if pb >= 0 else -1.0
        gth = sg * (dx * apx + dy * apy)
        da, db, slack = _branches(cd, sd)
        for ver in range(2):
            on = reach and (ver == 0 or slack < KINK)
            if (not on) and (not fixed):
                continue
            drho = da if ver == 0 else db
            rstart[row] = k
            for which in range(2):
                sq = i if which == 0 else j
                B = body[sq]
                sgn = 1.0 if which == 0 else -1.0
                s0 = start[B]
                c0 = sgn * sg * ax if on else 0.0
                c1 = sgn * sg * ay if on else 0.0
                idx[k] = s0
                val[k] = c0
                k += 1
                idx[k] = s0 + nv
                val[k] = -c0
                k += 1
                idx[k] = s0 + 1
                val[k] = c1
                k += 1
                idx[k] = s0 + 1 + nv
                val[k] = -c1
                k += 1
                if kind[B] == 3:
                    rx = P[sq, 0] - ref[B, 0]
                    ry = P[sq, 1] - ref[B, 1]
                    v = sgn * (sg * ax * (-ry) + sg * ay * rx - drho)
                    if (which == 0 and kb < 2) or (which == 1 and kb >= 2):
                        v -= gth
                    if not on:
                        v = 0.0
                    idx[k] = s0 + 2
                    val[k] = v
                    k += 1
                    idx[k] = s0 + 2 + nv
                    val[k] = -v
                    k += 1
            rhs[row] = (best if ver == 0 else best + slack) if on else 1e30
            ri[row] = i
            rj[row] = j
            row += 1
    for w in range(nwall):
        i = walls[w, 0]
        a = walls[w, 1]
        A = body[i]
        t = P[i, 2]
        c = math.cos(t)
        s = math.sin(t)
        hw = 0.5 * (abs(c) + abs(s))
        da, db, slack = _branches(c, s)
        x = P[i, a]
        for far in range(2):
            reach = (x + hw >= S - 14.0 * r) if far == 1 else (x - hw <= cut)
            if (not reach) and (not fixed):
                continue
            for ver in range(2):
                on = reach and (ver == 0 or slack < KINK)
                if (not on) and (not fixed):
                    continue
                dw = da if ver == 0 else db
                rstart[row] = k
                s0 = start[A]
                sgn = 1.0 if far == 1 else -1.0
                c0 = (sgn if a == 0 else 0.0) if on else 0.0
                c1 = (sgn if a == 1 else 0.0) if on else 0.0
                idx[k] = s0
                val[k] = c0
                k += 1
                idx[k] = s0 + nv
                val[k] = -c0
                k += 1
                idx[k] = s0 + 1
                val[k] = c1
                k += 1
                idx[k] = s0 + 1 + nv
                val[k] = -c1
                k += 1
                if kind[A] == 3:
                    rx = P[i, 0] - ref[A, 0]
                    ry = P[i, 1] - ref[A, 1]
                    if far == 1:
                        lever = -ry if a == 0 else rx
                    else:
                        lever = ry if a == 0 else -rx
                    v = (lever + dw) if on else 0.0
                    idx[k] = s0 + 2
                    val[k] = v
                    k += 1
                    idx[k] = s0 + 2 + nv
                    val[k] = -v
                    k += 1
                if far == 1:
                    idx[k] = 2 * nv
                    val[k] = -1.0 if on else 0.0
                    k += 1
                    b = -(x + hw)
                else:
                    b = x - hw
                rhs[row] = (b if ver == 0 else b + slack) if on else 1e30
                ri[row] = i
                rj[row] = -1 - a - 2 * far
                row += 1
    rstart[row] = k
    return rstart[: row + 1].copy(), idx[:k].copy(), val[:k].copy(), rhs[:row].copy(), ri[:row].copy(), rj[:row].copy()


def new_solver() -> highspy.Highs:
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.setOptionValue("presolve", "off")
    return h


class Compactor:
    MU = 1e-4
    REACH = 0.14

    def __init__(self, P: np.ndarray, tol: float = 1e-3, singles: Optional[np.ndarray] = None, r: float = 0.02):
        self.tol = tol
        self.r = r
        self.free = new_solver()
        self.fix = new_solver()
        self.nsolve = 0
        self.build(P, singles)

    def build(self, P: np.ndarray, singles: Optional[np.ndarray] = None):
        P = to_origin(P)
        self.P = P
        self.singles = singles
        self.body, self.kind, self.start, self.size = find_bodies(P, self.tol, singles)
        nb_count = len(self.kind)
        nv = int(self.kind.sum())
        self.nv = nv
        cand = neighbour_pairs(P, 1.4143 + 2 * self.REACH + 0.05) if len(P) > 1 else np.zeros((0, 2), np.int64)
        self.near = cand
        self.pairs = np.ascontiguousarray(cand[self.body[cand[:, 0]] != self.body[cand[:, 1]]])
        S = extent(P)[1]
        w = 0.5 * (np.abs(np.cos(P[:, 2])) + np.abs(np.sin(P[:, 2])))
        m = self.REACH + 0.25
        near_wall = (P[:, :2] - w[:, None] < m) | (P[:, :2] + w[:, None] > S - m)
        self.walls = np.array([(q, a) for a in (0, 1) for q in np.where(near_wall[:, a])[0]], np.int64).reshape(-1, 2)
        ref = body_centres(P, self.body, self.size)
        self.rad = np.zeros(nb_count)
        np.maximum.at(self.rad, self.body, np.hypot(P[:, 0] - ref[self.body, 0], P[:, 1] - ref[self.body, 1]))
        self.trust = np.empty(nv)
        self.trust_fixed = np.empty(nv)
        weight = np.ones(nv)
        for b in range(nb_count):
            s = self.start[b]
            self.trust[s] = self.trust[s + 1] = self.r
            self.trust_fixed[s] = self.trust_fixed[s + 1] = 2 * self.r
            if self.kind[b] == 3:
                self.trust[s + 2] = self.r / max(1.0, self.rad[b])
                self.trust_fixed[s + 2] = 0.0
                weight[s + 2] = max(1.0, self.rad[b])
        self.cost = np.concatenate([self.MU * weight, self.MU * weight, [1.0]])
        self.basis = {id(self.free): None, id(self.fix): None}
        self.anchor = P[:, :2].copy()

    def stale(self, P: np.ndarray) -> bool:
        return bool(np.abs(P[:, :2] - self.anchor).max() > 0.85 * self.REACH)

    def _solve(self, h: highspy.Highs, P: np.ndarray, trust: np.ndarray, S: float, width: float, duals: bool = False):
        ref = body_centres(P, self.body, self.size)
        st, idx, val, rhs, ri, rj = lp_rows(
            P, self.body, ref, self.start, self.kind, self.pairs, self.walls, self.nv, self.r, S, True
        )
        nv = self.nv
        m = highspy.HighsLp()
        m.num_col_ = 2 * nv + 1
        m.num_row_ = len(rhs)
        m.col_cost_ = self.cost
        m.col_lower_ = np.concatenate([np.zeros(2 * nv), [S - width]])
        m.col_upper_ = np.concatenate([trust, trust, [S + width]])
        m.row_lower_ = np.full(len(rhs), -INF)
        m.row_upper_ = np.minimum(rhs, INF)
        m.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        m.a_matrix_.start_ = st
        m.a_matrix_.index_ = idx
        m.a_matrix_.value_ = val
        self.nsolve += 1
        key = id(h)
        for attempt in range(2):
            h.passModel(m)
            warm = attempt == 0 and self.basis[key] is not None
            if warm:
                h.setBasis(self.basis[key])
            h.setOptionValue("simplex_iteration_limit", 3000 if warm else 2000000)
            h.setOptionValue("time_limit", 1.0 if warm else 60.0)
            h.run()
            if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                break
            h.clearSolver()
            self.basis[key] = None
        else:
            return None
        self.basis[key] = h.getBasis()
        sol = h.getSolution()
        z = np.array(sol.col_value)
        return z[:nv] - z[nv : 2 * nv], z[2 * nv], ref, (-np.array(sol.row_dual) if duals else None), ri, rj

    def direction(self, P: np.ndarray, S: float, scale: float = 1.0, duals: bool = False):
        return self._solve(self.free, P, self.trust * scale, S, 8 * self.r * scale, duals)

    def repair(self, Q: np.ndarray, scale: float = 1.0):
        S = extent(Q)[1]
        out = self._solve(self.fix, Q, self.trust_fixed * scale, S, 16 * self.r * scale)
        if out is None:
            return None
        Q2 = move_bodies(Q, self.body, out[2], self.start, self.kind, out[0])
        lo, hi = extent(Q2)
        gap_viol = -min_gap_over(Q2, self.near) if len(self.near) else -1e9
        return Q2, hi, max(gap_viol, -lo)

    def improve(self, P: np.ndarray, S: float, alpha: float, scale: float, tol: float = 1e-11):
        d = self.direction(P, S, scale)
        if d is None:
            return None
        x, pred, ref = d[0], d[1], d[2]
        if S - pred < tol:
            return "stationary"
        while alpha > 2e-3:
            out = self.repair(move_bodies(P, self.body, ref, self.start, self.kind, alpha * x), scale)
            if out is not None and out[2] < 2e-9 and out[1] < S - tol:
                return out[0], out[1], alpha
            alpha *= 0.4
        return None

    def compact(self, P: Optional[np.ndarray] = None, max_iter: int = 400, patience: int = 6):
        P = self.P if P is None else to_origin(P)
        if P.shape[0] != self.P.shape[0]:
            self.build(P, self.singles)
        elif self.stale(P):
            self.build(P, self.singles)
        S = extent(P)[1]
        alpha = 1.0
        scale = 1.0
        fails = 0
        for _ in range(max_iter):
            out = self.improve(P, S, alpha, scale)
            if isinstance(out, str):
                break
            if out is None:
                if alpha < 1.0:
                    alpha = 1.0
                else:
                    scale *= 0.2
                    fails += 1
                    if fails >= patience:
                        break
                continue
            P, S, a = out
            alpha = min(1.0, a * 2.5)
            scale = min(1.0, scale * 2.0)
            if self.stale(P):
                self.build(P, self.singles)
        self.P = P
        lo, _ = extent(P)
        gap_viol = -min_gap_over(P, self.near) if len(self.near) else -1e9
        return P, S, max(gap_viol, -lo)


@nb.njit(cache=True)
def _energy(X: np.ndarray, pairs: np.ndarray, S: float, G: np.ndarray, free: np.ndarray) -> float:
    n = X.shape[0] // 3
    E = 0.0
    for i in range(3 * n):
        G[i] = 0.0
    for p in range(pairs.shape[0]):
        i = pairs[p, 0]
        j = pairs[p, 1]
        dx = X[3 * j] - X[3 * i]
        dy = X[3 * j + 1] - X[3 * i + 1]
        if dx * dx + dy * dy > 2.0:
            continue
        ti = X[3 * i + 2]
        tj = X[3 * j + 2]
        ci = math.cos(ti)
        si = math.sin(ti)
        cj = math.cos(tj)
        sj = math.sin(tj)
        d = tj - ti
        cd = math.cos(d)
        sd = math.sin(d)
        r = 0.5 * (abs(cd) + abs(sd))
        best = -1e9
        kb = 0
        pb = 0.0
        for k in range(4):
            if k == 0:
                ax = ci
                ay = si
            elif k == 1:
                ax = -si
                ay = ci
            elif k == 2:
                ax = cj
                ay = sj
            else:
                ax = -sj
                ay = cj
            pr = dx * ax + dy * ay
            g = abs(pr) - 0.5 - r
            if g > best:
                best = g
                kb = k
                pb = pr
        if best >= 0:
            continue
        v = -best
        E += v * v
        if kb == 0:
            ax = ci
            ay = si
            apx = -si
            apy = ci
        elif kb == 1:
            ax = -si
            ay = ci
            apx = -ci
            apy = -si
        elif kb == 2:
            ax = cj
            ay = sj
            apx = -sj
            apy = cj
        else:
            ax = -sj
            ay = cj
            apx = -cj
            apy = -sj
        sg = 1.0 if pb >= 0 else -1.0
        drd = 0.5 * (-sd * (1.0 if cd >= 0 else -1.0) + cd * (1.0 if sd >= 0 else -1.0))
        f = -2.0 * v
        G[3 * j] += f * sg * ax
        G[3 * j + 1] += f * sg * ay
        G[3 * i] -= f * sg * ax
        G[3 * i + 1] -= f * sg * ay
        gth = sg * (dx * apx + dy * apy)
        if kb < 2:
            G[3 * i + 2] += f * gth
        else:
            G[3 * j + 2] += f * gth
        G[3 * j + 2] -= f * drd
        G[3 * i + 2] += f * drd
    for i in range(n):
        if not free[i]:
            continue
        t = X[3 * i + 2]
        c = math.cos(t)
        s = math.sin(t)
        w = 0.5 * (abs(c) + abs(s))
        dw = 0.5 * (-s * (1.0 if c >= 0 else -1.0) + c * (1.0 if s >= 0 else -1.0))
        for a in range(2):
            x = X[3 * i + a]
            v = w - x
            if v > 0:
                E += v * v
                G[3 * i + a] -= 2.0 * v
                G[3 * i + 2] += 2.0 * v * dw
            v = x + w - S
            if v > 0:
                E += v * v
                G[3 * i + a] += 2.0 * v
                G[3 * i + 2] += 2.0 * v * dw
    for i in range(n):
        if not free[i]:
            G[3 * i] = 0.0
            G[3 * i + 1] = 0.0
            G[3 * i + 2] = 0.0
    return E


@nb.njit(cache=True)
def _pairs_with_free(P: np.ndarray, free: np.ndarray, cut: float) -> np.ndarray:
    n = P.shape[0]
    out = np.empty((n * 40 + 8, 2), np.int64)
    k = 0
    c2 = cut * cut
    for i in range(n):
        for j in range(i + 1, n):
            if not (free[i] or free[j]):
                continue
            dx = P[j, 0] - P[i, 0]
            dy = P[j, 1] - P[i, 1]
            if dx * dx + dy * dy < c2 and k < out.shape[0]:
                out[k, 0] = i
                out[k, 1] = j
                k += 1
    return out[:k].copy()


@nb.njit(cache=True)
def relax(P: np.ndarray, free: np.ndarray, S: float, maxiter: int = 400, etol: float = 1e-19, m: int = 8):
    n = P.shape[0]
    pairs = _pairs_with_free(P, free, 2.3)
    N = 3 * n
    X = P.copy().reshape(-1)
    G = np.zeros(N)
    Gn = np.zeros(N)
    Xn = np.zeros(N)
    D = np.zeros(N)
    Sh = np.zeros((m, N))
    Yh = np.zeros((m, N))
    rho = np.zeros(m)
    al = np.zeros(m)
    E = _energy(X, pairs, S, G, free)
    hist = 0
    head = 0
    for _ in range(maxiter):
        if E < etol:
            break
        for k in range(N):
            D[k] = -G[k]
        for q in range(hist):
            idx = (head - 1 - q) % m
            a = 0.0
            for k in range(N):
                a += Sh[idx, k] * D[k]
            a *= rho[idx]
            al[idx] = a
            for k in range(N):
                D[k] -= a * Yh[idx, k]
        if hist > 0:
            idx = (head - 1) % m
            yy = 0.0
            sy = 0.0
            for k in range(N):
                yy += Yh[idx, k] * Yh[idx, k]
                sy += Sh[idx, k] * Yh[idx, k]
            if yy > 0:
                scale = sy / yy
                for k in range(N):
                    D[k] *= scale
        else:
            for k in range(N):
                D[k] *= 0.5
        for q in range(hist - 1, -1, -1):
            idx = (head - 1 - q) % m
            b = 0.0
            for k in range(N):
                b += Yh[idx, k] * D[k]
            b *= rho[idx]
            for k in range(N):
                D[k] += Sh[idx, k] * (al[idx] - b)
        gd = 0.0
        for k in range(N):
            gd += G[k] * D[k]
        if gd >= 0:
            for k in range(N):
                D[k] = -G[k]
            gd = 0.0
            for k in range(N):
                gd -= G[k] * G[k]
            hist = 0
            if gd == 0:
                break
        dm = 0.0
        for k in range(N):
            dm = max(dm, abs(D[k]))
        t = 1.0 if dm <= 0.2 else 0.2 / dm
        ok = False
        En = E
        for _ in range(25):
            for k in range(N):
                Xn[k] = X[k] + t * D[k]
            En = _energy(Xn, pairs, S, Gn, free)
            if En <= E + 1e-4 * t * gd:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        sy = 0.0
        for k in range(N):
            Sh[head, k] = Xn[k] - X[k]
            Yh[head, k] = Gn[k] - G[k]
            sy += Sh[head, k] * Yh[head, k]
        if sy > 1e-30:
            rho[head] = 1.0 / sy
            head = (head + 1) % m
            hist = min(hist + 1, m)
        for k in range(N):
            X[k] = Xn[k]
            G[k] = Gn[k]
        E = En
    return X.reshape(n, 3).copy(), E


@nb.njit(cache=True)
def _pairs_of(P: np.ndarray, moved: np.ndarray, is_moved: np.ndarray, reach: float) -> np.ndarray:
    n = P.shape[0]
    out = np.empty((moved.shape[0] * 48 + 8, 2), np.int64)
    k = 0
    r2 = reach * reach
    for a in range(moved.shape[0]):
        i = moved[a]
        for j in range(n):
            if j == i or (is_moved[j] and j < i):
                continue
            dx = P[j, 0] - P[i, 0]
            dy = P[j, 1] - P[i, 1]
            if dx * dx + dy * dy < r2 and k < out.shape[0]:
                out[k, 0] = i
                out[k, 1] = j
                k += 1
    return out[:k].copy()


class LocalLP:
    def __init__(self, C: Compactor):
        self.C = C
        P = C.P
        nv = C.nv
        self.P = P
        self.S = extent(P)[1]
        self.nv = nv
        n = P.shape[0]
        self.ref = body_centres(P, C.body, C.size)
        every = np.array([(q, a) for a in (0, 1) for q in range(n)], np.int64)
        st, idx, val, rhs, ri, rj = lp_rows(
            P, C.body, self.ref, C.start, C.kind, C.pairs, every, nv, C.r, self.S, False
        )
        self.nrow = len(rhs)
        self.rhs = rhs
        self.ri = ri
        self.rj = rj
        rows_of: List[List[int]] = [[] for _ in range(n)]
        for q in range(self.nrow):
            rows_of[ri[q]].append(q)
            if rj[q] >= 0:
                rows_of[rj[q]].append(q)
        self.rows_of = [np.array(v, np.int32) for v in rows_of]
        h = new_solver()
        m = highspy.HighsLp()
        m.num_col_ = 2 * nv + 1
        m.num_row_ = self.nrow
        m.col_cost_ = C.cost
        m.col_lower_ = np.concatenate([np.zeros(2 * nv), [self.S - 8 * C.r]])
        m.col_upper_ = np.concatenate([C.trust, C.trust, [self.S + 8 * C.r]])
        m.row_lower_ = np.full(self.nrow, -INF)
        m.row_upper_ = rhs
        m.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        m.a_matrix_.start_ = st
        m.a_matrix_.index_ = idx
        m.a_matrix_.value_ = val
        h.passModel(m)
        h.run()
        self.h = h
        self.ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        self.base = h.getBasis() if self.ok else None
        sol = h.getSolution()
        self.lam = -np.array(sol.row_dual) if self.ok else np.zeros(self.nrow)
        self.is_moved = np.zeros(n, np.bool_)

    def loads(self) -> np.ndarray:
        load = np.zeros(self.P.shape[0])
        for q in np.where(self.lam > 1e-9)[0]:
            load[self.ri[q]] += self.lam[q]
            if self.rj[q] >= 0:
                load[self.rj[q]] += self.lam[q]
        return load

    def evaluate(self, Q: np.ndarray, moved: np.ndarray) -> Optional[float]:
        C = self.C
        h = self.h
        nv = self.nv
        moved = np.asarray(moved, np.int64)
        if len(moved) == 0:
            return None
        old_list = [self.rows_of[int(i)] for i in moved if len(self.rows_of[int(i)]) > 0]
        old = np.unique(np.concatenate(old_list)).astype(np.int32) if old_list else np.zeros(0, np.int32)
        self.is_moved[:] = False
        self.is_moved[moved] = True
        pairs = _pairs_of(Q, moved, self.is_moved, 1.4143 + 6 * C.r + 1e-3)
        pairs = pairs[C.body[pairs[:, 0]] != C.body[pairs[:, 1]]]
        walls = np.array([(q, a) for a in (0, 1) for q in moved], np.int64)
        st, idx, val, rhs, _, _ = lp_rows(Q, C.body, self.ref, C.start, C.kind, pairs, walls, nv, C.r, self.S, False)
        k = len(rhs)
        if len(old):
            h.changeRowsBounds(int(len(old)), old, np.full(len(old), -INF), np.full(len(old), INF))
        if k:
            h.addRows(int(k), np.full(k, -INF), rhs, int(len(idx)), st[:-1], idx, val)
        h.setOptionValue("simplex_iteration_limit", 4000)
        h.run()
        sig = float(h.getSolution().col_value[2 * nv]) if h.getModelStatus() == highspy.HighsModelStatus.kOptimal else None
        if k:
            h.deleteRows(int(k), np.arange(self.nrow, self.nrow + k, dtype=np.int32))
        if len(old):
            h.changeRowsBounds(int(len(old)), old, np.full(len(old), -INF), self.rhs[old])
        if self.base is not None:
            h.setBasis(self.base)
        return sig


def full_square_loads(P: np.ndarray) -> np.ndarray:
    n = len(P)
    C = Compactor(P, singles=np.arange(n))
    L = LocalLP(C)
    return np.maximum(np.nan_to_num(L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0)


class AdaptiveHopper:
    def __init__(self, P: np.ndarray, seed: int = 0, tol: float = 1e-3, unweld: str = "auto"):
        self.rng = np.random.default_rng(seed)
        self.tol = tol
        self.unweld = unweld
        self.stats = dict(trials=0, fit=0, promising=0, wins=0)
        self.t0 = time.time()
        self.reset(to_origin(P))

    def reset(self, P: np.ndarray):
        n = len(P)
        body, _, _, size = find_bodies(P, self.tol)
        core = size[body] <= 2
        free_ = core.copy()
        for i, j in neighbour_pairs(np.ascontiguousarray(P), 1.45):
            if core[i] and size[body[j]] <= 12:
                free_[j] = True
            if core[j] and size[body[i]] <= 12:
                free_[i] = True

        # Adaptive unwelding for analytical/rigid basins
        tilted = np.abs(fold(P[:, 2])) > 0.02
        if self.unweld == "tilted" or (self.unweld == "auto" and int(free_.sum()) < 12):
            free_ = free_ | tilted
        if self.unweld == "stressed" or int(free_.sum()) < 12:
            fload = full_square_loads(P)
            top_idx = np.argsort(fload)[-min(n, 24):]
            free_[top_idx] = True

        loose = np.where(free_)[0]
        self.C = Compactor(P, self.tol, singles=loose)
        self.P = self.C.P
        self.S = extent(self.P)[1]
        self.loose = np.zeros(n, bool)
        self.loose[loose] = True
        self.L = LocalLP(self.C)
        w = np.maximum(np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0) * self.loose
        # Fallback if dual load happens to be 0 on loose subset: expand loose to stressed squares
        if float(w.sum()) <= 1e-12:
            fload = full_square_loads(self.P)
            extra = np.argsort(fload)[-min(n, 32):]
            self.loose[extra] = True
            loose = np.where(self.loose)[0]
            self.C = Compactor(self.P, self.tol, singles=loose)
            self.P = self.C.P
            self.S = extent(self.P)[1]
            self.L = LocalLP(self.C)
            w = np.maximum(np.nan_to_num(self.L.loads(), nan=0.0, posinf=0.0, neginf=0.0), 0.0) * self.loose
        self.w = w
        tilts = fold(self.P[:, 2])
        tilts = tilts[np.abs(tilts) > 0.02]
        self.palette = np.concatenate([[0.0], np.unique(np.round(tilts, 3))[:10]]) if len(tilts) else np.array([0.0])
        self.cen = body_centres(self.P, self.C.body, self.C.size)
        self.C.direction(self.P, self.S)
        self.C.repair(self.P)
        self.warm = dict(self.C.basis)

    def applicable(self) -> bool:
        return bool(self.L.ok and np.isfinite(self.w).all() and float(self.w.sum()) > 1e-12)

    def trial(self) -> bool:
        rng = self.rng
        P = self.P
        S = self.S
        C = self.C
        self.stats["trials"] += 1
        wsum = float(self.w.sum())
        if wsum <= 1e-12:
            return False
        i0 = int(rng.choice(len(P), p=self.w / wsum))
        wide_move = rng.random() < 0.15
        c0 = P[i0, :2] + rng.normal(0.0, 0.45 if wide_move else 0.4, 2)
        rho = rng.uniform(1.8, 3.0) if wide_move else rng.uniform(1.0, 2.3)
        max_cluster = 14 if wide_move else 9
        d = np.hypot(P[:, 0] - c0[0], P[:, 1] - c0[1])
        cluster = np.where((d < rho) & self.loose)[0]
        if len(cluster) == 0 or len(cluster) > max_cluster:
            return False
        near = np.where(d < rho + 1.5)[0]
        ring = np.where((d >= rho + 1.5) & (d < rho + 3.9))[0]
        sub = np.concatenate([near, ring])
        free = np.zeros(len(sub), np.bool_)
        free[: len(near)] = self.loose[near] | (d[near] < rho)
        Q = P.copy()
        room = rng.random() < 0.65
        eta = 0.0
        axis = 0
        up = None
        if room:
            eta = rng.uniform(0.04, 0.18) if wide_move else rng.uniform(0.03, 0.13)
            axis = int(rng.integers(2))
            up = self.cen[C.body, axis] > c0[axis] + rng.uniform(-1.0, 1.0)
            Q[up, axis] += eta
            if len(C.near) and min_gap_over(Q, C.near) < -1e-9:
                return False
        if wide_move:
            delta_a = rng.normal(0.0, 0.08)
            cx_m, cy_m = float(Q[cluster, 0].mean()), float(Q[cluster, 1].mean())
            dx_c = Q[cluster, 0] - cx_m
            dy_c = Q[cluster, 1] - cy_m
            ca, sa = math.cos(delta_a), math.sin(delta_a)
            Q[cluster, 0] = cx_m + ca * dx_c - sa * dy_c
            Q[cluster, 1] = cy_m + sa * dx_c + ca * dy_c
            Q[cluster, 2] += delta_a
        for i in cluster:
            Q[i, :2] += rng.normal(0.0, 0.12 if rng.random() < 0.5 else 0.3, 2)
            u = rng.random()
            if u < 0.35:
                pass
            elif u < 0.60:
                Q[i, 2] = float(rng.choice(self.palette))
            elif u < 0.80:
                Q[i, 2] += rng.normal(0.0, 0.05)
            else:
                Q[i, 2] = rng.uniform(-0.78, 0.78)
        R, E = relax(Q[sub], free, S + (eta if room else 0.0) + 1e-9, 250, 1e-16)
        if E <= 1e-14 and room:
            Q[near] = R[: len(near)]
            Q[up, axis] -= eta
            R, E = relax(Q[sub], free, S + 1e-9, 250, 1e-16)
        if E > 1e-14:
            return False
        Q[near] = R[: len(near)]
        shift = np.abs(Q[near] - P[near]).max(axis=1)
        if float(shift.max()) < 1e-3:
            return False
        Q[near[shift <= 1e-9]] = P[near[shift <= 1e-9]]
        self.stats["fit"] += 1
        pred = self.L.evaluate(Q, near[shift > 1e-9])
        if pred is None or pred > S - 2e-8:
            return False
        self.stats["promising"] += 1
        C.basis = dict(self.warm)
        Q2, S2, ov = C.compact(Q, max_iter=70, patience=1)
        if ov > 2e-9 or S2 > S - 1e-8:
            if not np.array_equal(C.anchor, self.P[:, :2]):
                C.build(self.P, np.where(self.loose)[0])
            C.P = self.P
            return False
        self.stats["wins"] += 1
        self.reset(Q2)
        return True

    def run(self, seconds: float):
        t0 = time.time()
        while time.time() - t0 < seconds and self.applicable():
            self.trial()
        return self.P, self.S


def polish_and_save(solutions_dir: Path, n: int, cand_P: np.ndarray, cur_L: float, method: str, source: str) -> Tuple[bool, float, str]:
    best_P = to_origin(cand_P)
    best_S = side(best_P)
    # Full-square LP compaction
    try:
        Cf = Compactor(best_P, singles=np.arange(len(best_P)))
        Pf, Sf, ovf = Cf.compact(max_iter=200)
        if ovf < 2e-9 and Sf < best_S:
            best_P, best_S = Pf, Sf
    except Exception:
        pass
    # Optional Contact-LP tightener
    if best_S < cur_L + 5e-4:
        try:
            pol, Lp, ok_pol = repair_and_polish(best_P, target_L=cur_L, max_overlap=0.015, iters=35, rho_init=0.02, rho_max=0.08, margin=2.5e-9)
            if ok_pol and Lp < best_S:
                best_P, best_S = pol, Lp
        except Exception:
            pass
    opened = open_contacts(best_P, target=3e-12)
    arr = opened if opened is not None else best_P
    for scale in (0.0, 2e-9, 5e-9):
        ok, newL, msg = save_atomic_json(
            solutions_dir, n, arr, method=method, author="Matteo Biyikli & Ajwad Daiki", safety_scale=scale, source=source
        )
        if ok:
            return True, newL, msg
        if "Rejected" not in msg:
            return False, cur_L, msg
    return False, cur_L, "not saved"


def _load_txt_state(path: Path, n: int) -> Optional[np.ndarray]:
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        arr = np.asarray([list(map(float, ln.split())) for ln in lines[1 : n + 1]], dtype=np.float64)
        return arr if len(arr) == n and np.all(np.isfinite(arr)) else None
    except Exception:
        return None


def _ensure_feasible_for_hop(P: np.ndarray) -> Optional[np.ndarray]:
    P = to_origin(P)
    mg = min_gap_strict(P)
    if mg >= -1e-9:
        return P
    if mg < -0.04:
        return None
    pol, _, ok = repair_and_polish(P, max_overlap=0.04, iters=50, rho_init=0.04, rho_max=0.12, margin=2e-9)
    return pol if ok else None


def worker_direct(args_tuple):
    n, start_arr, tag, solutions_dir_s, pool_dir_s, cur_L, seconds, seed, unweld = args_tuple
    solutions_dir = Path(solutions_dir_s)
    P0 = _ensure_feasible_for_hop(start_arr)
    if P0 is None:
        return (n, tag, cur_L, cur_L, {"skip": 1}, False, "start infeasible")
    S0 = side(P0)
    H = AdaptiveHopper(P0, seed=seed, unweld=unweld)
    if not H.applicable():
        return (n, tag, S0, S0, dict(H.stats, skip=1), False, "not applicable")
    Q, S = H.run(seconds)
    st = dict(H.stats)
    ok = False
    newL = S
    msg = ""
    if S < cur_L + 5e-4:
        ok, newL, msg = polish_and_save(solutions_dir, n, Q, cur_L, "force_hopper", f"{tag} seed={seed}")
        if ok:
            return (n, tag, S0, newL, st, True, msg)
    if (not ok) and tag != "inc" and pool_dir_s and S < S0 - 1e-5:
        try:
            opened = open_contacts(Q, target=3e-12)
            Q_ckpt = opened if opened is not None else to_origin(Q)
            S_ckpt = side(Q_ckpt)
            ckpt_path = Path(pool_dir_s) / f"n_{n:04d}_{S_ckpt:.9f}_hop{seed % 1000:03d}.txt"
            if not ckpt_path.exists():
                write_state_file(ckpt_path, Q_ckpt)
                msg = f"ckpt {ckpt_path.name}"
        except Exception:
            pass
    return (n, tag, S0, S, st, False, msg)


def worker_drop1(args_tuple):
    n, hole_idx, dist_t, ld_val, solutions_dir_s, cur_L, seconds, seed, unweld = args_tuple
    solutions_dir = Path(solutions_dir_s)
    P_big = load_squares(solutions_dir, n + 1)
    keep = np.ones(len(P_big), dtype=bool)
    keep[hole_idx] = False
    P0 = _ensure_feasible_for_hop(P_big[keep])
    if P0 is None:
        return (n, f"drop1({hole_idx})", cur_L, cur_L, {"skip": 1}, False, "hole infeasible")
    S0 = side(P0)
    H = AdaptiveHopper(P0, seed=seed, unweld=unweld)
    if not H.applicable():
        return (n, f"drop1({hole_idx})", S0, S0, dict(H.stats, skip=1), False, "not applicable")
    Q, S = H.run(seconds)
    st = dict(H.stats)
    # Polish + SLP even if slightly above cur_L to recover tiny gaps
    if S < cur_L + 3e-4:
        ok, newL, msg = polish_and_save(
            solutions_dir, n, Q, cur_L, "force_hopper_drop1", f"n+1 drop idx={hole_idx} d={dist_t:.2f} load={ld_val:.3f}"
        )
        return (n, f"drop1({hole_idx},d={dist_t:.1f})", S0, newL if ok else S, st, ok, msg)
    return (n, f"drop1({hole_idx},d={dist_t:.1f})", S0, S, st, False, "")


def worker_cpp_escape(args_tuple):
    n, solutions_dir_s, opt_bin_s, cur_L, cpp_sec, hop_sec, seeds_per_n, unweld = args_tuple
    solutions_dir = Path(solutions_dir_s)
    opt_bin = Path(opt_bin_s)
    P_start = load_squares(solutions_dir, n)
    if not opt_bin.exists():
        return (n, "cpp_escape", cur_L, cur_L, {}, False, "missing opt_bin")

    candidates = []
    modes = ("deep_flip", "expand_jitter", "pit_flip")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        in_f = td_p / "in.txt"
        write_state_file(in_f, P_start)
        for idx_m, mode in enumerate(modes):
            out_f = td_p / f"out_{idx_m}.txt"
            try:
                subprocess.run(
                    [str(opt_bin), mode, str(n), f"{cur_L:.15f}", str(in_f), str(out_f), str(500 + n * 7 + idx_m), f"{cpp_sec:.1f}"],
                    capture_output=True, text=True, timeout=cpp_sec * 3 + 60,
                )
            except Exception:
                continue
            if not out_f.exists():
                continue
            arr = _load_txt_state(out_f, n)
            if arr is None:
                continue
            Pf = _ensure_feasible_for_hop(arr)
            if Pf is not None:
                Sf = side(Pf)
                if Sf < cur_L + 0.015:
                    candidates.append((Sf, mode, Pf))

    # Deduplicate by rounded side
    candidates.sort(key=lambda x: x[0])
    unique = []
    for Sf, mode, Pf in candidates:
        if any(abs(Sf - prev[0]) < 1e-6 for prev in unique):
            continue
        unique.append((Sf, mode, Pf))
        if len(unique) >= seeds_per_n:
            break

    best_S = side(P_start)
    best_stats: Dict[str, int] = {"cands": len(unique)}
    won = False
    best_msg = ""
    cur_best_L = cur_L
    for c_idx, (Sf, mode, Pf) in enumerate(unique):
        if Sf < cur_best_L - 1e-9:
            ok, newL, msg = polish_and_save(solutions_dir, n, Pf, cur_best_L, f"cpp_{mode}", f"cpp {mode}")
            if ok:
                won = True
                cur_best_L = newL
                best_S = newL
                best_msg = f"direct {mode}"
                Pf = load_squares(solutions_dir, n)
        H = AdaptiveHopper(Pf, seed=7000 + n * 13 + c_idx, unweld=unweld)
        if not H.applicable():
            continue
        Q, S = H.run(hop_sec)
        for k in ("trials", "fit", "promising", "wins"):
            best_stats[k] = best_stats.get(k, 0) + H.stats[k]
        if S < best_S:
            best_S = S
        if S < cur_best_L - 1e-9:
            ok, newL, msg = polish_and_save(solutions_dir, n, Q, cur_best_L, f"cpp_{mode}_hop", f"cpp {mode} + hopper")
            if ok:
                won = True
                cur_best_L = newL
                best_S = newL
                best_msg = f"{mode}+hop"
    return (n, "cpp_escape", cur_L, best_S, best_stats, won, best_msg)


def find_top_voids(P: np.ndarray, S: float, res: int = 5, top_k: int = 3) -> List[Tuple[float, float, float]]:
    G = max(res + 1, int(math.ceil(S * res)))
    occ = np.zeros((G, G), dtype=np.uint8)
    centers = (np.arange(G, dtype=np.float64) + 0.5) / res
    out_of_box = centers > S - 1e-9
    occ[out_of_box, :] = 1
    occ[:, out_of_box] = 1
    for i in range(len(P)):
        cx = float(P[i, 0])
        cy = float(P[i, 1])
        th = float(P[i, 2])
        c = math.cos(th)
        s = math.sin(th)
        hw = 0.5 * (abs(c) + abs(s))
        x0 = max(0, int(math.floor((cx - hw) * res)))
        x1 = min(G - 1, int(math.ceil((cx + hw) * res)))
        y0 = max(0, int(math.floor((cy - hw) * res)))
        y1 = min(G - 1, int(math.ceil((cy + hw) * res)))
        if x1 < x0 or y1 < y0:
            continue
        dx = ((np.arange(x0, x1 + 1, dtype=np.float64) + 0.5) / res - cx)[:, None]
        dy = ((np.arange(y0, y1 + 1, dtype=np.float64) + 0.5) / res - cy)[None, :]
        u = dx * c + dy * s
        v = -dx * s + dy * c
        mask = (np.abs(u) <= 0.5 + 1e-9) & (np.abs(v) <= 0.5 + 1e-9)
        occ[x0 : x1 + 1, y0 : y1 + 1] |= mask.astype(np.uint8)

    empty = (1 - occ).astype(np.int32)
    cs = np.zeros((G + 1, G + 1), dtype=np.int32)
    cs[1:, 1:] = empty.cumsum(axis=0).cumsum(axis=1)
    win = (cs[res:, res:] - cs[:-res, res:] - cs[res:, :-res] + cs[:-res, :-res]) / float(res * res)
    order = np.argsort(-win.ravel(), kind="stable")
    w_cols = win.shape[1]
    chosen: List[Tuple[float, float, float]] = []
    half_box = 0.5
    max_xy = max(0.5, S - 0.5)
    for flat_idx in order:
        if len(chosen) >= top_k:
            break
        ix = int(flat_idx // w_cols)
        iy = int(flat_idx % w_cols)
        frac = float(win[ix, iy])
        vx = min(max((ix + 0.5 * res) / res, half_box), max_xy)
        vy = min(max((iy + 0.5 * res) / res, half_box), max_xy)
        if any(math.hypot(vx - cx0, vy - cy0) < 1.5 for cx0, cy0, _ in chosen):
            continue
        chosen.append((vx, vy, frac))
    if len(chosen) < top_k:
        for flat_idx in order:
            if len(chosen) >= top_k:
                break
            ix = int(flat_idx // w_cols)
            iy = int(flat_idx % w_cols)
            frac = float(win[ix, iy])
            vx = min(max((ix + 0.5 * res) / res, half_box), max_xy)
            vy = min(max((iy + 0.5 * res) / res, half_box), max_xy)
            if any(math.hypot(vx - cx0, vy - cy0) < 0.7 for cx0, cy0, _ in chosen):
                continue
            chosen.append((vx, vy, frac))
    return chosen


def worker_insert1(args_tuple):
    n, R, cx, cy, free_area, nx_, ny_, L_ref, solutions_dir_s, opt_bin_s, cur_L, cpp_sec, hop_sec, seed, unweld = args_tuple
    solutions_dir = Path(solutions_dir_s)
    opt_bin = Path(opt_bin_s)
    tag = f"repack(R={R:.1f},a={free_area:.2f})"
    P_prev = to_origin(load_squares(solutions_dir, n - 1))
    L_prev = side(P_prev)
    if not opt_bin.exists() or L_prev >= cur_L - 0.002:
        return (n, tag, cur_L, cur_L, {"R": R, "free": round(free_area, 2), "skip": 1}, False, "skip")

    best_cand: Optional[np.ndarray] = None
    best_S = 1e18
    total_restarts = 0

    for t_idx, L_try in enumerate((cur_L - 0.002, cur_L + 0.004)):
        if L_try <= L_prev + 1e-5:
            continue
        sc = L_try / L_prev
        sq = P_prev.copy()
        sq[:, 0] *= sc
        sq[:, 1] *= sc
        rel = L_try / L_ref
        cx_t, cy_t, nx_t, ny_t = cx * rel, cy * rel, nx_ * rel, ny_ * rel
        mov = ((sq[:, 0] - cx_t) ** 2 + (sq[:, 1] - cy_t) ** 2) <= (R * R)
        arr_in = np.vstack([sq, [nx_t, ny_t, 0.0]])
        arr_in[:, 2] = np.mod(arr_in[:, 2], HALF_PI)
        movable = np.append(mov, True)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_f = td_p / "init.txt"
            out_f = td_p / "out.txt"
            with open(in_f, "w", encoding="utf-8") as fh:
                fh.write(f"{n}\n")
                for (x, y, a), m in zip(arr_in, movable):
                    fh.write(f"{x:.17g} {y:.17g} {a:.17g} {int(m)}\n")
            try:
                proc = subprocess.run(
                    [str(opt_bin), "repack", str(n), f"{L_try:.15f}", str(in_f), str(out_f), str(seed + t_idx * 97), f"{cpp_sec:.1f}"],
                    capture_output=True, text=True, timeout=cpp_sec * 3 + 60,
                )
                m_rs = re.search(r"restarts=(\d+)", proc.stdout or "")
                if m_rs:
                    total_restarts += int(m_rs.group(1))
            except Exception:
                continue

            if not out_f.exists():
                continue
            arr_out = _load_txt_state(out_f, n)
            if arr_out is None:
                continue
            Pf = _ensure_feasible_for_hop(arr_out)
            if Pf is None:
                continue
            try:
                Cf = Compactor(Pf, singles=np.arange(n))
                Pc, Sc, ov = Cf.compact(max_iter=250)
                if ov < 2e-9 and min_gap_strict(Pc) >= -1e-9 and Sc < best_S:
                    best_cand, best_S = Pc, float(Sc)
            except Exception:
                Sf = side(Pf)
                if Sf < best_S:
                    best_cand, best_S = Pf, float(Sf)
            if best_cand is not None:
                break

    if best_cand is None:
        return (n, tag, cur_L, cur_L, {"R": R, "free": round(free_area, 2), "restarts": total_restarts, "hit": 0}, False, "repack fail")

    s_init = float(best_S)
    cur_best_L = cur_L
    won = False
    msg = ""
    if best_S < cur_best_L - 1e-9:
        ok, newL, msg_s = polish_and_save(solutions_dir, n, best_cand, cur_best_L, "repack_insert", f"n-1 {tag}")
        if ok:
            won = True
            cur_best_L = newL
            best_S = newL
            msg = "repack_direct"
            best_cand = load_squares(solutions_dir, n)
        elif not msg:
            msg = msg_s

    st: Dict[str, object] = {"R": R, "free": round(free_area, 2), "restarts": total_restarts, "s_init": round(s_init, 6)}
    if best_S < cur_best_L + 0.015 and hop_sec > 0:
        H = AdaptiveHopper(best_cand, seed=seed + 31, unweld=unweld)
        if H.applicable():
            Q, S_hop = H.run(hop_sec)
            st.update(H.stats)
            if S_hop < best_S:
                best_S = float(S_hop)
            if S_hop < cur_best_L + 5e-4:
                ok, newL, msg_h = polish_and_save(solutions_dir, n, Q, cur_best_L, "repack_insert_hop", f"n-1 {tag}+hop")
                if ok:
                    won = True
                    cur_best_L = newL
                    best_S = newL
                    msg = "repack+hop"
                elif not won:
                    msg = msg_h
    return (n, tag, cur_L, best_S, st, won, msg)


def warm_numba_cache():
    P = np.array([[0.5 + (i % 4), 0.5 + (i // 4), 0.1 * (i % 3)] for i in range(10)], dtype=np.float64)
    P = to_origin(P)
    pairs = neighbour_pairs(P, 1.5)
    min_gap_over(P, pairs)
    min_gap_strict(P)
    corners(P)
    extent(P)
    side(P)
    _weld(P, pairs, 1e-3)
    H = AdaptiveHopper(P, seed=0, unweld="auto")
    if H.applicable():
        H.trial()


def rank_drop1_holes(solutions_dir: Path, n: int, k_holes: int) -> List[Tuple[int, float, float]]:
    P_big = load_squares(solutions_dir, n + 1)
    tilted = np.abs(fold(P_big[:, 2])) > 0.02
    fload = full_square_loads(P_big)
    candidates = []
    for i in range(len(P_big)):
        if tilted.any():
            d_t = float(np.hypot(P_big[tilted, 0] - P_big[i, 0], P_big[tilted, 1] - P_big[i, 1]).min())
        else:
            d_t = 0.0
        # Prefer squares near tilted region & high load
        near_penalty = 0.0 if d_t <= 2.2 else (d_t - 2.2)
        candidates.append((near_penalty, -float(fload[i]), d_t, i))
    candidates.sort()
    # Select spatially separated top candidates where possible
    chosen: List[Tuple[int, float, float]] = []
    for _, neg_load, d_t, idx in candidates:
        if len(chosen) >= k_holes:
            break
        if any(math.hypot(P_big[idx, 0] - P_big[c[0], 0], P_big[idx, 1] - P_big[c[0], 1]) < 1.2 for c in chosen):
            continue
        chosen.append((idx, d_t, -neg_load))
    for _, neg_load, d_t, idx in candidates:
        if len(chosen) >= k_holes:
            break
        if not any(c[0] == idx for c in chosen):
            chosen.append((idx, d_t, -neg_load))
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--mode", choices=["direct", "drop1", "cpp_escape", "insert1"], default="direct")
    ap.add_argument("--targets", type=str, required=True, help="comma-separated list of target n")
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--pool-dir", type=Path, default=ROOT / "build" / "mega" / "pool")
    ap.add_argument("--pool-only", action="store_true", help="direct mode uses only layouts from --pool-dir")
    ap.add_argument("--max-pool-delta", type=float, default=0.02, help="skip pool files with L > inc + delta in direct mode")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--cpp-sec", type=float, default=30.0)
    ap.add_argument("--seeds-per-n", type=int, default=2)
    ap.add_argument("--holes-per-n", type=int, default=3)
    ap.add_argument("--unweld", choices=["auto", "tilted", "stressed"], default="auto")
    ap.add_argument("--no-closures", action="store_true")
    args = ap.parse_args()

    targets = [int(v.strip()) for v in args.targets.split(",") if v.strip()]
    L_now = stored_L(args.solutions_dir)
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())

    print("[WARM] Compiling/loading Numba cache...", flush=True)
    warm_numba_cache()
    t0 = time.time()

    jobs = []
    if args.mode == "direct":
        for n in targets:
            starts = [] if args.pool_only else [("inc", load_squares(args.solutions_dir, n))]
            if (args.pool_only or args.seeds_per_n > 1) and args.pool_dir.is_dir():
                cands_pf = []
                for pf in args.pool_dir.glob(f"n_{n:04d}_*.txt"):
                    parts = pf.stem.split("_")
                    try:
                        Lp = float(parts[2])
                    except Exception:
                        Lp = 1e9
                    if Lp <= L_now[n] + args.max_pool_delta:
                        cands_pf.append((Lp, pf))
                cands_pf.sort(key=lambda t: (t[0], str(t[1])))
                lim = max(args.seeds_per_n, 4) if args.pool_only else 2
                for _, pf in cands_pf[:lim]:
                    arr = _load_txt_state(pf, n)
                    if arr is not None:
                        starts.append((pf.stem, arr))
            if not starts:
                continue
            n_seeds = min(args.seeds_per_n, len(starts)) if args.pool_only and len(starts) > 1 else args.seeds_per_n
            for s_idx in range(n_seeds):
                tag, arr = starts[s_idx % len(starts)]
                jobs.append((n, arr, tag, str(args.solutions_dir), str(args.pool_dir), L_now[n], args.seconds, 1000 + n * 37 + s_idx * 101, args.unweld))
        fn = worker_direct
    elif args.mode == "drop1":
        for n in targets:
            holes = rank_drop1_holes(args.solutions_dir, n, args.holes_per_n)
            for h_idx, (sq_idx, d_t, ld_val) in enumerate(holes):
                jobs.append((n, sq_idx, d_t, ld_val, str(args.solutions_dir), L_now[n], args.seconds, 2000 + n * 41 + h_idx * 107, args.unweld))
        fn = worker_drop1
    elif args.mode == "insert1":
        for n in targets:
            if n < 2:
                continue
            P_prev = to_origin(load_squares(args.solutions_dir, n - 1))
            L_prev = side(P_prev)
            if L_prev >= L_now[n] - 0.003:
                continue
            L_ref = L_now[n] - 0.002
            P_sc = P_prev.copy()
            P_sc[:, :2] *= (L_ref / L_prev)
            j_idx = 0
            for R, top_k in ((3.0, args.holes_per_n), (4.2, max(1, args.holes_per_n - 1))):
                for cx, cy, area, nx_, ny_ in find_disc_windows(P_sc, L_ref, R, top_k):
                    if area >= 1.5:
                        jobs.append((
                            n, R, float(cx), float(cy), float(area), float(nx_), float(ny_), float(L_ref),
                            str(args.solutions_dir), str(args.opt_bin), L_now[n], args.cpp_sec, args.seconds,
                            3000 + n * 43 + j_idx * 109, args.unweld,
                        ))
                        j_idx += 1
        fn = worker_insert1
    else:
        for n in targets:
            jobs.append((n, str(args.solutions_dir), str(args.opt_bin), L_now[n], args.cpp_sec, args.seconds, args.seeds_per_n, args.unweld))
        fn = worker_cpp_escape

    if not jobs:
        print(f"[END ] no jobs generated for mode={args.mode}", flush=True)
        return 0

    print(f"[RUN ] mode={args.mode} jobs={len(jobs)} workers={args.workers} seconds={args.seconds:.0f} unweld={args.unweld} score_before={score_before:.10f}", flush=True)

    wins = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            n, tag, old_L, new_L, st, ok, msg = fut.result()
            if ok and new_L < old_L - 1e-9:
                g = puzzle_score(n, old_L) - puzzle_score(n, new_L)
                wins.append((n, old_L, new_L, g, tag))
                print(f"[WIN ] n={n:4d} {old_L:.9f} -> {new_L:.9f} (+{g:.7f}) [{tag}] stats={st} ({done}/{len(jobs)})", flush=True)
            else:
                print(f"[DONE] n={n:4d} [{tag}] best={new_L:.9f} vs {old_L:.9f} stats={st} {msg[:40]} ({done}/{len(jobs)})", flush=True)

    clos = 0
    if wins and not args.no_closures:
        clos = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] propagated +{clos}", flush=True)

    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[END ] wins={len(wins)} clos=+{clos} total_gain={score_before - score_after:+.8f} score_after={score_after:.10f} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

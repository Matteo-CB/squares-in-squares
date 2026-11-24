#!/usr/bin/env python3
"""
family_step.py — Exact Two-Arm Shell-Stepping (n - 2m - 1 DOWN & n + 2m + 3 UP)
along constant family lines (k - 2m, where L = m + f and k = n - m^2),
plus priority-ranked multi-step walks repaired and polished with Wide-TR Contact-LP.

    python -E src/family_step.py --test
    python -E src/family_step.py --workers 12 --max-walks 2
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import DATA_EXT, NEVER, interpretations, layouts_from_bytes, raw_side, stored_L  # noqa: E402
from slp_polish import bbox_L, min_gap, near_pairs, repair_and_polish, shift_to_origin  # noqa: E402
from validator import baseline_L, canonicalize_squares, puzzle_score  # noqa: E402

HALF_PI = math.pi / 2.0


def apply_d4(sq: np.ndarray, L: float, op: int) -> np.ndarray:
    """Apply D4 symmetry op in 0..7 to (n, 3) array inside [0, L]^2."""
    x = sq[:, 0].copy()
    y = sq[:, 1].copy()
    a = np.mod(sq[:, 2], HALF_PI)
    if op & 4:
        x, y = y, x
        a = np.mod(HALF_PI - a, HALF_PI)
    for _ in range(op & 3):
        x, y = L - y, x
        a = np.mod(a + HALF_PI, HALF_PI)
    # Collapse angles very close to pi/2 to 0
    a = np.where(a > HALF_PI - 1e-6, 0.0, a)
    return np.column_stack([x, y, a])


def invert_d4(sq: np.ndarray, L: float, op: int) -> np.ndarray:
    """Inverse of apply_d4."""
    x = sq[:, 0].copy()
    y = sq[:, 1].copy()
    a = np.mod(sq[:, 2], HALF_PI)
    r = op & 3
    for _ in range((4 - r) % 4):
        x, y = y, L - x
        a = np.mod(a - HALF_PI, HALF_PI)
    if op & 4:
        x, y = y, x
        a = np.mod(HALF_PI - a, HALF_PI)
    a = np.where(a > HALF_PI - 1e-6, 0.0, a)
    return np.column_stack([x, y, a])


def _detect_arm(sq: np.ndarray, L: float, f: float, horizontal_wall: bool, wide: bool = False):
    """
    Detect a flush tilted arm along bottom wall (horizontal_wall=True, stacks along y, run along x)
    or along left wall (horizontal_wall=False, stacks along x, run along y).
    Returns dict with keys (c, b, tilt, pitch, W, stacks, run_idx_set) or None.
    """
    ang_mod = np.mod(sq[:, 2], HALF_PI)
    ang_eff = np.minimum(ang_mod, HALF_PI - ang_mod)
    tilted_idx = np.nonzero(ang_eff > 0.035)[0]
    if len(tilted_idx) < 4:
        return None

    # Primary coordinate: wall distance (y for bottom arm, x for left arm)
    # Run coordinate: x for bottom arm, y for left arm
    w_coord = sq[:, 1] if horizontal_wall else sq[:, 0]
    r_coord = sq[:, 0] if horizontal_wall else sq[:, 1]

    # Restrict candidates to half-box near that wall
    near_mask = w_coord[tilted_idx] < 0.55 * L
    cand_idx = tilted_idx[near_mask]
    if len(cand_idx) < 4:
        return None

    # Find dominant tilt clusters in ang_mod (within +-0.045 rad)
    cand_ang = ang_mod[cand_idx]
    best_arm = None
    best_score = -1

    # Cluster angles using 0.03 rad bins
    used_centers = []
    # Sort angles by local density
    order_a = np.argsort(cand_ang)
    sorted_a = cand_ang[order_a]
    for k in range(len(sorted_a)):
        a0 = float(sorted_a[k])
        if any(abs(a0 - uc) < 0.035 for uc in used_centers):
            continue
        in_clust = cand_idx[np.abs(cand_ang - a0) <= 0.045]
        if len(in_clust) < 4:
            continue
        a_med = float(np.median(ang_mod[in_clust]))
        used_centers.append(a_med)

        t_eff = min(a_med, HALF_PI - a_med)
        if t_eff < 0.035:
            continue
        pitch_expected = 1.0 / math.cos(t_eff)

        # Build adjacency along stack axis (unit vector with large component in w_coord)
        pts_w = w_coord[in_clust]
        pts_r = r_coord[in_clust]
        m_c = len(in_clust)
        adj = [[] for _ in range(m_c)]
        for i in range(m_c):
            for j in range(i + 1, m_c):
                dw = pts_w[j] - pts_w[i]
                dr = pts_r[j] - pts_r[i]
                d2 = dw * dw + dr * dr
                if 0.80 <= d2 <= 1.22:
                    dist = math.sqrt(d2)
                    if abs(dw) / dist > 0.65:
                        # Check alignment with one of the square's axes
                        ai = ang_mod[in_clust[i]]
                        u1x, u1y = math.cos(ai), math.sin(ai)
                        u2x, u2y = -u1y, u1x
                        dx, dy = (dr, dw) if horizontal_wall else (dw, dr)
                        dot1 = abs(dx * u1x + dy * u1y) / dist
                        dot2 = abs(dx * u2x + dy * u2y) / dist
                        if max(dot1, dot2) > 0.94:
                            adj[i].append(j)
                            adj[j].append(i)

        # Connected components -> stacks
        vis = [False] * m_c
        comps = []
        for i in range(m_c):
            if vis[i]:
                continue
            q = [i]
            vis[i] = True
            comp = []
            while q:
                u = q.pop()
                comp.append(int(in_clust[u]))
                for v in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        q.append(v)
            if len(comp) >= 2:
                comp.sort(key=lambda idx: w_coord[idx])
                comps.append(comp)
        if len(comps) < 2:
            continue

        # Try most common stack sizes
        size_counts = Counter(len(cmp) for cmp in comps)
        for c, _ in size_counts.most_common(3):
            if c < 2:
                continue
            W_expected = c * math.cos(t_eff) + math.sin(t_eff)
            # Also allow W near c - 1 + f (within tolerance)
            valid_stacks = []
            for cmp in comps:
                if len(cmp) != c:
                    continue
                arr_c = sq[cmp]
                h_w = 0.5 * (np.abs(np.cos(arr_c[:, 2])) + np.abs(np.sin(arr_c[:, 2])))
                w_min = float((w_coord[cmp] - h_w).min())
                w_max = float((w_coord[cmp] + h_w).max())
                span = w_max - w_min
                tol_span = 0.14 if not wide else 0.25
                if abs(span - W_expected) > tol_span:
                    continue
                # Must match flush strip width c - 1 + f (modulo integer border rows)
                if abs(span - (c - 1 + f)) > (0.14 if not wide else 0.28):
                    continue
                b = int(round(w_min))
                if b < 0 or b > 2:
                    continue
                if abs(w_min - b) > (0.18 if not wide else 0.28):
                    continue
                valid_stacks.append((float(r_coord[cmp].mean()), b, w_min, w_max, cmp))

            if len(valid_stacks) < 2:
                continue

            # Group by border count b and find longest contiguous run along r_coord
            for b_val in sorted(set(s[1] for s in valid_stacks)):
                st_b = sorted([s for s in valid_stacks if s[1] == b_val], key=lambda s: s[0])
                if len(st_b) < 2:
                    continue
                # Find longest run separated by pitch_expected
                best_run = []
                cur_run = [st_b[0]]
                for prev_s, cur_s in zip(st_b, st_b[1:]):
                    gap_r = cur_s[0] - prev_s[0]
                    # Also check base w_min alignment
                    dw_base = abs(cur_s[2] - prev_s[2])
                    if abs(gap_r - pitch_expected) <= (0.12 if not wide else 0.20) and dw_base <= 0.15:
                        cur_run.append(cur_s)
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = [cur_s]
                if len(cur_run) > len(best_run):
                    best_run = cur_run

                if len(best_run) >= 2:
                    score = len(best_run) * 100 - b_val * 10 + c
                    if score > best_score:
                        best_score = score
                        W_avg = float(np.mean([s[3] - s[2] for s in best_run]))
                        w_top_avg = float(np.mean([s[3] for s in best_run]))
                        run_stacks = [np.array(s[4], dtype=np.int64) for s in best_run]
                        best_arm = {
                            "c": c,
                            "b": b_val,
                            "t_eff": t_eff,
                            "ang_med": a_med,
                            "pitch": pitch_expected,
                            "W": W_avg,
                            "w_top": w_top_avg,
                            "stacks": run_stacks,
                            "centers_r": [s[0] for s in best_run],
                            "run_idx": set(int(ix) for st in run_stacks for ix in st),
                        }
    return best_arm


def read_two_arm(sq: np.ndarray, L: float | None = None, wide: bool = False) -> Optional[dict]:
    """
    Detect if (sq, L) has two flush orthogonal tilted arms in any of its 8 D4 orientations.
    Returns canonical description dict in the matched D4 frame, or None.
    """
    if L is None:
        L = bbox_L(sq)
    m = int(math.floor(L + 1e-12))
    f = L - m
    if f < 0.01 or f > 0.9999:
        return None

    best_desc = None
    best_rank = -1
    for op in range(8):
        s = apply_d4(sq, L, op)
        arm1 = _detect_arm(s, L, f, horizontal_wall=True, wide=wide)
        if arm1 is None:
            continue
        arm2 = _detect_arm(s, L, f, horizontal_wall=False, wide=wide)
        if arm2 is None:
            continue
        # Ensure arm1 and arm2 runs are disjoint
        if arm1["run_idx"] & arm2["run_idx"]:
            continue
        # Ensure corner/rest quadrant makes sense: arm1 starts beyond arm2's width
        if arm1["centers_r"][0] < arm2["w_top"] - 0.8 or arm2["centers_r"][0] < arm1["w_top"] - 0.8:
            continue

        # Verify upright rest grid exists in top-right quadrant
        ang_mod = np.mod(s[:, 2], HALF_PI)
        ang_eff = np.minimum(ang_mod, HALF_PI - ang_mod)
        up_mask = ang_eff <= (0.035 if not wide else 0.05)
        rest_mask = up_mask & (s[:, 0] > arm2["w_top"] - 0.25) & (s[:, 1] > arm1["w_top"] - 0.25)
        n_rest = int(rest_mask.sum())
        expected_min_rest = max(4, (m - arm1["c"]) * (m - arm2["c"]) // 2)
        if n_rest < expected_min_rest:
            continue

        rank = (min(len(arm1["stacks"]), len(arm2["stacks"])) * 1000
                + (len(arm1["stacks"]) + len(arm2["stacks"])) * 10
                - 50 * (arm1["b"] + arm2["b"])
                - (4 if op & 4 else 0))
        if rank > best_rank:
            best_rank = rank
            best_desc = {
                "op": op,
                "L": L,
                "m": m,
                "f": f,
                "n": len(sq),
                "sq_canon": s,
                "arm1": arm1,
                "arm2": arm2,
                "up_mask": up_mask,
            }
    return best_desc


def _select_cut_upright(s: np.ndarray, up_mask: np.ndarray, arm1: dict, arm2: dict,
                        x_target: float, y_target: float, for_up: bool):
    """Find the single upright column near x_target and single upright row near y_target."""
    m_rows_above = int(round(s[up_mask & (s[:, 1] > arm1["w_top"] - 0.25), 1].max() - arm1["w_top"] + 0.5)) if np.any(up_mask) else 0
    # Better: estimate expected counts directly from (m, c, b)
    c1, b1, w_top1 = arm1["c"], arm1["b"], arm1["w_top"]
    c2, b2, w_top2 = arm2["c"], arm2["b"], arm2["w_top"]
    # Rest grid rows above arm1: (m + 1 - c1 - b1) + b1 border rows = m + 1 - c1
    # Wait: if b1 > 0, check exact grid alignment
    up_idx = np.nonzero(up_mask)[0]
    rest_idx = up_idx[(s[up_idx, 0] > w_top2 - 0.25) & (s[up_idx, 1] > w_top1 - 0.25)]
    if len(rest_idx) < 4:
        return None

    # Snap to unit grid spacing in rest region
    x_rest = s[rest_idx, 0]
    y_rest = s[rest_idx, 1]
    # Find fractional phase mod 1 of rest grid
    x_phase = float(np.median(x_rest % 1.0))
    y_phase = float(np.median(y_rest % 1.0))

    # Candidate x_col closest to x_target (inside [w_top2 + 0.5, L - 1.5])
    L_val = float(s[:, 0].max() + 0.5)
    kx = round(x_target - x_phase)
    x_col = kx + x_phase
    ky = round(y_target - y_phase)
    y_row = ky + y_phase

    # Column squares: |x - x_col| < 0.35 and (y > w_top1 - 0.35 or y < b1 + 0.35)
    col_mask = up_mask & (np.abs(s[:, 0] - x_col) < 0.36) & ((s[:, 1] > w_top1 - 0.36) | (s[:, 1] < b1 + 0.36))
    row_mask = up_mask & (np.abs(s[:, 1] - y_row) < 0.36) & ((s[:, 0] > w_top2 - 0.36) | (s[:, 0] < b2 + 0.36))
    col_idx = set(int(i) for i in np.nonzero(col_mask)[0])
    row_idx = set(int(i) for i in np.nonzero(row_mask)[0])
    inter = col_idx & row_idx
    if len(inter) != 1:
        return None
    # Verify spacing inside col and row is roughly regular (no duplicates at same y or same x)
    if len(col_idx) < 2 or len(row_idx) < 2:
        return None
    ys_col = np.sort(s[list(col_idx), 1])
    xs_row = np.sort(s[list(row_idx), 0])
    if np.any(np.diff(ys_col) < 0.75) or np.any(np.diff(xs_row) < 0.75):
        return None
    return x_col, y_row, col_idx, row_idx


def build_step_down(desc: dict, idx1: int, idx2: int) -> Optional[np.ndarray]:
    """
    Exact Shell Step DOWN: removes 1 stack from Arm 1 (idx1), 1 stack from Arm 2 (idx2),
    1 upright column and 1 upright row -> n_tgt = n - (2*m + 1).
    """
    s = desc["sq_canon"]
    n, m = desc["n"], desc["m"]
    arm1, arm2 = desc["arm1"], desc["arm2"]
    stacks1, stacks2 = arm1["stacks"], arm2["stacks"]
    if not (0 <= idx1 < len(stacks1)) or not (0 <= idx2 < len(stacks2)):
        return None

    S1 = stacks1[idx1]
    S2 = stacks2[idx2]
    x_target = float(s[S1, 0].mean())
    y_target = float(s[S2, 1].mean())

    cut = _select_cut_upright(s, desc["up_mask"], arm1, arm2, x_target, y_target, for_up=False)
    if cut is None:
        return None
    x_col, y_row, col_idx, row_idx = cut

    remove = set(int(i) for i in S1) | set(int(i) for i in S2) | col_idx | row_idx
    if len(remove) != 2 * m + 1:
        return None

    after_arm1 = set(int(ix) for st in stacks1[idx1 + 1:] for ix in st)
    before_arm1 = set(int(ix) for st in stacks1[:idx1] for ix in st)
    after_arm2 = set(int(ix) for st in stacks2[idx2 + 1:] for ix in st)
    before_arm2 = set(int(ix) for st in stacks2[:idx2] for ix in st)

    out = []
    for i in range(n):
        if i in remove:
            continue
        x, y, a = float(s[i, 0]), float(s[i, 1]), float(s[i, 2])
        if i in after_arm1:
            dx = -1.0
        elif i in before_arm1 or i in after_arm2 or i in before_arm2:
            dx = 0.0
        else:
            dx = -1.0 if x > x_col else 0.0

        if i in after_arm2:
            dy = -1.0
        elif i in before_arm2 or i in after_arm1 or i in before_arm1:
            dy = 0.0
        else:
            dy = -1.0 if y > y_row else 0.0

        out.append([x + dx, y + dy, a])

    arr = np.asarray(out, dtype=np.float64)
    if len(arr) != n - (2 * m + 1):
        return None
    arr = invert_d4(arr, max(desc["L"] - 1.0, bbox_L(arr)), desc["op"])
    arr, _ = shift_to_origin(arr)
    return arr


def build_step_up(desc: dict, idx1: int, idx2: int) -> Optional[np.ndarray]:
    """
    Exact Shell Step UP: inserts 1 stack between stacks1[idx1] and stacks1[idx1+1],
    1 stack between stacks2[idx2] and stacks2[idx2+1], duplicates 1 upright column and
    1 upright row -> n_tgt = n + (2*m + 3).
    """
    s = desc["sq_canon"]
    n, m = desc["n"], desc["m"]
    arm1, arm2 = desc["arm1"], desc["arm2"]
    stacks1, stacks2 = arm1["stacks"], arm2["stacks"]
    if not (0 <= idx1 < len(stacks1) - 1) or not (0 <= idx2 < len(stacks2) - 1):
        return None

    S1a, S1b = stacks1[idx1], stacks1[idx1 + 1]
    S2a, S2b = stacks2[idx2], stacks2[idx2 + 1]
    x_target = 0.5 * (float(s[S1a, 0].mean()) + float(s[S1b, 0].mean()))
    y_target = 0.5 * (float(s[S2a, 1].mean()) + float(s[S2b, 1].mean()))

    cut = _select_cut_upright(s, desc["up_mask"], arm1, arm2, x_target, y_target, for_up=True)
    if cut is None:
        return None
    x_col, y_row, col_idx, row_idx = cut
    if arm1["c"] + arm2["c"] + len(col_idx) + len(row_idx) + 1 != 2 * m + 3:
        return None

    after_arm1 = set(int(ix) for st in stacks1[idx1 + 1:] for ix in st)
    before_arm1 = set(int(ix) for st in stacks1[:idx1 + 1] for ix in st)
    after_arm2 = set(int(ix) for st in stacks2[idx2 + 1:] for ix in st)
    before_arm2 = set(int(ix) for st in stacks2[:idx2 + 1] for ix in st)

    shifted = s.copy()
    for i in range(n):
        x, y = float(s[i, 0]), float(s[i, 1])
        if i in after_arm1:
            dx = 1.0
        elif i in before_arm1 or i in after_arm2 or i in before_arm2:
            dx = 0.0
        else:
            dx = 1.0 if x > x_col + 0.36 else 0.0

        if i in after_arm2:
            dy = 1.0
        elif i in before_arm2 or i in after_arm1 or i in before_arm1:
            dy = 0.0
        else:
            dy = 1.0 if y > y_row + 0.36 else 0.0

        shifted[i, 0] += dx
        shifted[i, 1] += dy

    extras = []
    # New Arm 1 stack: midpoint between S1a and shifted S1b (sorted along y)
    s1a_pts = shifted[sorted(S1a, key=lambda idx: shifted[idx, 1])]
    s1b_pts = shifted[sorted(S1b, key=lambda idx: shifted[idx, 1])]
    for pa, pb in zip(s1a_pts, s1b_pts):
        extras.append([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])])

    # New Arm 2 stack: midpoint between S2a and shifted S2b (sorted along x)
    s2a_pts = shifted[sorted(S2a, key=lambda idx: shifted[idx, 0])]
    s2b_pts = shifted[sorted(S2b, key=lambda idx: shifted[idx, 0])]
    for pa, pb in zip(s2a_pts, s2b_pts):
        extras.append([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])])

    # Duplicated upright column at x_col + 1.0 (using shifted y)
    for i in col_idx:
        extras.append([float(shifted[i, 0]) + 1.0, float(shifted[i, 1]), float(shifted[i, 2])])

    # Duplicated upright row at y_row + 1.0 (using shifted x)
    for i in row_idx:
        extras.append([float(shifted[i, 0]), float(shifted[i, 1]) + 1.0, float(shifted[i, 2])])

    # Corner intersection square at (x_col + 1.0, y_row + 1.0)
    inter_i = next(iter(col_idx & row_idx))
    extras.append([float(shifted[inter_i, 0]) + 1.0, float(shifted[inter_i, 1]) + 1.0, float(shifted[inter_i, 2])])

    arr = np.vstack([shifted, np.asarray(extras, dtype=np.float64)])
    if len(arr) != n + 2 * m + 3:
        return None
    arr = invert_d4(arr, max(desc["L"] + 1.0, bbox_L(arr)), desc["op"])
    arr, _ = shift_to_origin(arr)
    return arr


def _cut_indices(length: int, max_cuts: int = 3) -> List[int]:
    """Choose middle cut first, then offsets on either side."""
    if length <= 0:
        return []
    mid = length // 2
    order = [mid]
    for d in range(1, length):
        if mid - d >= 0:
            order.append(mid - d)
        if mid + d < length:
            order.append(mid + d)
    return order[:max_cuts]


def build_step_down_flex(desc: dict, idx1: int, idx2: int, target_n: Optional[int] = None) -> Optional[np.ndarray]:
    """
    Two-arm Shell Step DOWN without rigid 2m+1 length constraint; optionally trims
    1..4 outer-wall upright squares to hit an exact `target_n`. Validates min_gap > -0.045.
    """
    s = desc["sq_canon"]
    n, m = desc["n"], desc["m"]
    arm1, arm2 = desc["arm1"], desc["arm2"]
    stacks1, stacks2 = arm1["stacks"], arm2["stacks"]
    if not (0 <= idx1 < len(stacks1)) or not (0 <= idx2 < len(stacks2)):
        return None

    S1 = stacks1[idx1]
    S2 = stacks2[idx2]
    x_target = float(s[S1, 0].mean())
    y_target = float(s[S2, 1].mean())

    cut = _select_cut_upright(s, desc["up_mask"], arm1, arm2, x_target, y_target, for_up=False)
    if cut is None:
        return None
    x_col, y_row, col_idx, row_idx = cut

    remove = set(int(i) for i in S1) | set(int(i) for i in S2) | col_idx | row_idx
    if target_n is None and len(remove) < max(10, m):
        return None

    after_arm1 = set(int(ix) for st in stacks1[idx1 + 1:] for ix in st)
    before_arm1 = set(int(ix) for st in stacks1[:idx1] for ix in st)
    after_arm2 = set(int(ix) for st in stacks2[idx2 + 1:] for ix in st)
    before_arm2 = set(int(ix) for st in stacks2[:idx2] for ix in st)
    up_mask = desc["up_mask"]

    out = []
    out_up = []
    for i in range(n):
        if i in remove:
            continue
        x, y, a = float(s[i, 0]), float(s[i, 1]), float(s[i, 2])
        if i in after_arm1:
            dx = -1.0
        elif i in before_arm1 or i in after_arm2 or i in before_arm2:
            dx = 0.0
        else:
            dx = -1.0 if x > x_col else 0.0

        if i in after_arm2:
            dy = -1.0
        elif i in before_arm2 or i in after_arm1 or i in before_arm1:
            dy = 0.0
        else:
            dy = -1.0 if y > y_row else 0.0

        out.append([x + dx, y + dy, a])
        out_up.append(bool(up_mask[i]))

    arr = np.asarray(out, dtype=np.float64)
    if target_n is not None and len(arr) != target_n:
        extra = len(arr) - target_n
        if extra < 0 or extra > 4:
            return None
        cand_idx = [k for k, is_u in enumerate(out_up) if is_u]
        if len(cand_idx) < extra:
            return None
        # Drop upright squares closest to the outer top/right walls so L relaxes cleanly
        cand_idx.sort(key=lambda k: max(arr[k, 0], arr[k, 1]) + 0.01 * (arr[k, 0] + arr[k, 1]), reverse=True)
        arr = np.delete(arr, cand_idx[:extra], axis=0)

    if len(arr) < 10:
        return None
    arr = invert_d4(arr, max(desc["L"] - 1.0, bbox_L(arr)), desc["op"])
    arr, _ = shift_to_origin(arr)
    if min_gap(arr, near_pairs(arr, 0.35)) <= -0.045:
        return None
    return arr


def build_step_up_flex(desc: dict, idx1: int, idx2: int) -> Optional[np.ndarray]:
    """Two-arm Shell Step UP returning natural count without rigid 2m+3 check."""
    s = desc["sq_canon"]
    n, m = desc["n"], desc["m"]
    arm1, arm2 = desc["arm1"], desc["arm2"]
    stacks1, stacks2 = arm1["stacks"], arm2["stacks"]
    if not (0 <= idx1 < len(stacks1) - 1) or not (0 <= idx2 < len(stacks2) - 1):
        return None

    S1a, S1b = stacks1[idx1], stacks1[idx1 + 1]
    S2a, S2b = stacks2[idx2], stacks2[idx2 + 1]
    x_target = 0.5 * (float(s[S1a, 0].mean()) + float(s[S1b, 0].mean()))
    y_target = 0.5 * (float(s[S2a, 1].mean()) + float(s[S2b, 1].mean()))

    cut = _select_cut_upright(s, desc["up_mask"], arm1, arm2, x_target, y_target, for_up=True)
    if cut is None:
        return None
    x_col, y_row, col_idx, row_idx = cut

    after_arm1 = set(int(ix) for st in stacks1[idx1 + 1:] for ix in st)
    before_arm1 = set(int(ix) for st in stacks1[:idx1 + 1] for ix in st)
    after_arm2 = set(int(ix) for st in stacks2[idx2 + 1:] for ix in st)
    before_arm2 = set(int(ix) for st in stacks2[:idx2 + 1] for ix in st)

    shifted = s.copy()
    for i in range(n):
        x, y = float(s[i, 0]), float(s[i, 1])
        if i in after_arm1:
            dx = 1.0
        elif i in before_arm1 or i in after_arm2 or i in before_arm2:
            dx = 0.0
        else:
            dx = 1.0 if x > x_col + 0.36 else 0.0

        if i in after_arm2:
            dy = 1.0
        elif i in before_arm2 or i in after_arm1 or i in before_arm1:
            dy = 0.0
        else:
            dy = 1.0 if y > y_row + 0.36 else 0.0

        shifted[i, 0] += dx
        shifted[i, 1] += dy

    extras = []
    s1a_pts = shifted[sorted(S1a, key=lambda idx: shifted[idx, 1])]
    s1b_pts = shifted[sorted(S1b, key=lambda idx: shifted[idx, 1])]
    for pa, pb in zip(s1a_pts, s1b_pts):
        extras.append([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])])
    s2a_pts = shifted[sorted(S2a, key=lambda idx: shifted[idx, 0])]
    s2b_pts = shifted[sorted(S2b, key=lambda idx: shifted[idx, 0])]
    for pa, pb in zip(s2a_pts, s2b_pts):
        extras.append([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])])
    for i in col_idx:
        extras.append([float(shifted[i, 0]) + 1.0, float(shifted[i, 1]), float(shifted[i, 2])])
    for i in row_idx:
        extras.append([float(shifted[i, 0]), float(shifted[i, 1]) + 1.0, float(shifted[i, 2])])
    inter_i = next(iter(col_idx & row_idx))
    extras.append([float(shifted[inter_i, 0]) + 1.0, float(shifted[inter_i, 1]) + 1.0, float(shifted[inter_i, 2])])

    arr = np.vstack([shifted, np.asarray(extras, dtype=np.float64)])
    arr = invert_d4(arr, max(desc["L"] + 1.0, bbox_L(arr)), desc["op"])
    arr, _ = shift_to_origin(arr)
    if min_gap(arr, near_pairs(arr, 0.35)) <= -0.045:
        return None
    return arr


def load_public_alt_donors(L_now: Dict[int, float], max_slack: float = 0.03, top_only: bool = False) -> Dict[int, List[Tuple[float, np.ndarray, str]]]:
    """Collect distinct alternative layouts from public_watch (all or top-3 recent CSVs)."""
    alts: Dict[int, List[Tuple[float, np.ndarray, str]]] = defaultdict(list)
    seen_L: Dict[int, List[float]] = defaultdict(list)
    for n, L0 in L_now.items():
        seen_L[n].append(L0)

    if top_only:
        nb_root = ROOT / "data" / "raw" / "public_watch" / "notebook"
        slugs = [
            "avazaku__contact-lp-cusp-bounds",
            "jonathan1506__127-top-5-2-22-09191-fault-dp-fq-stretch",
            "areebbb__squares-in-squares-certified-union-window-peel",
            "asteriospanoras__squares-in-squares-live-frontier-atlas",
            "goodpjw2008__squares-in-squares-hopper-records-lb-22-09181",
            "goodpjw2008__squares-in-squares-hopper-records-lb-22-09191",
            "goodpjw2008__squares-in-squares-hopper-records-lb-22-09199",
            "sigmaborov__squares-in-squares-certified-contact-polish",
            "kmmmvs__squares-public-merge-daily-261124",
            "rishabhbafnaiiitd__squares-in-squares-jammed-lattice-geometry",
        ]
        paths = []
        for sdir in slugs:
            d = nb_root / sdir
            if d.is_dir():
                for p in sorted(d.glob("*.csv")):
                    if p.is_file() and 1_000_000 <= p.stat().st_size <= 80 * 1024 * 1024:
                        paths.append(p)
    else:
        roots = [
            ROOT / "data" / "raw" / "public_watch" / "notebook",
            ROOT / "data" / "raw" / "public_watch" / "dataset",
            ROOT / "data" / "raw" / "public_watch" / "github",
        ]
        paths = []
        for root in roots:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() not in NEVER and p.suffix.lower() in DATA_EXT and p.stat().st_size <= 80 * 1024 * 1024:
                    paths.append(p)

    for p in paths:
        try:
            layouts = layouts_from_bytes(p.name, p.read_bytes())
        except Exception:
            continue
        rel = str(p.relative_to(ROOT))
        for arr in layouts:
            n = len(arr)
            if not (80 <= n <= 1000) or not np.all(np.isfinite(arr)):
                continue
            for cand in interpretations(arr):
                Lr = raw_side(cand)
                if Lr > L_now[n] + max_slack or Lr < math.sqrt(n) - 1e-6:
                    continue
                if any(abs(Lr - prev) < 1e-5 for prev in seen_L[n]):
                    continue
                seen_L[n].append(Lr)
                alts[n].append((Lr, cand.copy(), rel))
                if len(alts[n]) > 4:
                    alts[n].sort(key=lambda t: t[0])
                    del alts[n][4:]
    return alts


def _squeeze_cpp(opt_bin: Path, n: int, L_bar: float, sq: np.ndarray, seconds: float = 15.0) -> Optional[np.ndarray]:
    if not opt_bin.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        f_in, f_out = Path(td) / "in.txt", Path(td) / "out.txt"
        write_state_file(f_in, sq)
        for mode in ("lkick",):
            try:
                subprocess.run(
                    [str(opt_bin), mode, str(n), f"{L_bar:.15f}", str(f_in), str(f_out), "1", f"{seconds:.1f}"],
                    capture_output=True, text=True, timeout=seconds * 3 + 60,
                )
            except subprocess.TimeoutExpired:
                continue
            if f_out.exists():
                lines = f_out.read_text(encoding="utf-8").strip().splitlines()
                if len(lines) == n + 1:
                    return np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)
    return None


def _try_save(solutions_dir: Path, n: int, sq: np.ndarray, method: str) -> Tuple[bool, float, str]:
    for scale in (0.0, 2e-9, 5e-9):
        ok, newL, msg = save_atomic_json(solutions_dir, n, sq, method=method, safety_scale=scale)
        if ok:
            return True, newL, msg
        if "Rejected" not in msg:
            break
    return False, 0.0, ""


def run_control(solutions_dir: Path) -> int:
    print("=== CONTROL TEST: TWO-ARM READER & 814 -> 757 ===", flush=True)
    readable = 0
    readable_wide = 0
    key_ns = [814, 695, 546, 594, 693, 964, 538, 737]
    key_info = {}
    for jf in sorted(solutions_dir.glob("n_*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        n = int(d["n"])
        sq = np.asarray(d["squares"], dtype=np.float64)
        L = float(d["L"])
        desc = read_two_arm(sq, L, wide=False)
        if desc is not None:
            readable += 1
        else:
            desc_w = read_two_arm(sq, L, wide=True)
            if desc_w is not None:
                readable_wide += 1
                desc = desc_w
        if n in key_ns:
            if desc is None:
                key_info[n] = "NOT_READABLE"
            else:
                a1, a2 = desc["arm1"], desc["arm2"]
                key_info[n] = (f"op={desc['op']} arm1(c={a1['c']},b={a1['b']},n={len(a1['stacks'])},t={math.degrees(a1['t_eff']):.2f}deg) "
                               f"arm2(c={a2['c']},b={a2['b']},n={len(a2['stacks'])},t={math.degrees(a2['t_eff']):.2f}deg)")
    print(f"Readable in solutions/: strict={readable}, wide_extra={readable_wide}, total={readable + readable_wide}/558", flush=True)
    for n in key_ns:
        print(f"  n={n:3d}: {key_info.get(n)}", flush=True)

    # Control 814 -> 757
    d814 = json.loads((solutions_dir / "n_0814.json").read_text(encoding="utf-8"))
    sq814 = np.asarray(d814["squares"], dtype=np.float64)
    desc = read_two_arm(sq814, float(d814["L"]), wide=True)
    if desc is None:
        print("CONTROL FAIL: n=814 not readable!", flush=True)
        return 1
    cand = build_step_down(desc, len(desc["arm1"]["stacks"]) // 2, len(desc["arm2"]["stacks"]) // 2)
    if cand is None:
        print("CONTROL FAIL: build_step_down(814) returned None!", flush=True)
        return 1
    g_raw = min_gap(cand, near_pairs(cand, 0.35))
    L_raw = bbox_L(cand)
    print(f"Step down 814 -> 757 raw: n={len(cand)} L_raw={L_raw:.9f} min_gap={g_raw:.3e}", flush=True)
    t0 = time.time()
    pol, L_pol, ok = repair_and_polish(cand, max_overlap=0.04, iters=100, rho_init=0.06, rho_max=0.15)
    d757 = json.loads((solutions_dir / "n_0757.json").read_text(encoding="utf-8"))
    print(f"Step down 814 -> 757 polished in {time.time()-t0:.1f}s: ok={ok} L={L_pol:.9f} (incumbent 757 L={d757['L']:.9f})", flush=True)
    return 0


def run_priority_pairs(solutions_dir: Path, workers: int, opt_bin: Optional[Path] = None, iters: int = 80) -> float:
    pairs = [
        (695, "down", 642), (546, "down", 499), (594, "down", 545),
        (538, "down", 491), (547, "down", 500), (795, "down", 738),
        (501, "down", 456), (502, "down", 462), (303, "down", 271),
        (632, "down", 585), (545, "down", 502),
    ]
    print("\n=== PRIORITY GAP & TRIMMED PAIRS ===", flush=True)
    L_now = stored_L(solutions_dir)
    save_lock = threading.Lock()
    gain = 0.0

    def run_pair(item):
        src_n, direction, tgt_n = item
        jf = solutions_dir / f"n_{src_n:04d}.json"
        if not jf.exists():
            return None
        d = json.loads(jf.read_text(encoding="utf-8"))
        desc = read_two_arm(np.asarray(d["squares"], dtype=np.float64), float(d["L"]), wide=True)
        if desc is None:
            return (src_n, direction, tgt_n, "donor unreadable", 0.0, 0.0, 0.0)
        with save_lock:
            inc = L_now[tgt_n]
        best_Lp = 1e18
        best_pol = None
        cuts = []
        for i1 in _cut_indices(len(desc["arm1"]["stacks"]) - (1 if direction == "up" else 0), 2):
            for i2 in _cut_indices(len(desc["arm2"]["stacks"]) - (1 if direction == "up" else 0), 2):
                cuts.append((i1, i2))
                if len(cuts) >= 2:
                    break
            if len(cuts) >= 2:
                break
        for i1, i2 in cuts:
            cand = build_step_up_flex(desc, i1, i2) if direction == "up" else build_step_down_flex(desc, i1, i2, target_n=tgt_n)
            if cand is None or len(cand) != tgt_n:
                continue
            pol, Lp, ok = repair_and_polish(cand, target_L=inc, max_overlap=0.04, iters=iters, rho_init=0.07, rho_max=0.15)
            if ok and Lp < best_Lp:
                best_Lp, best_pol = Lp, pol
            if ok and Lp < inc - 1e-8:
                break
        if best_pol is not None and opt_bin is not None and best_Lp < inc + 0.0015:
            cpp_out = _squeeze_cpp(opt_bin, tgt_n, min(best_Lp, inc), best_pol, seconds=10.0)
            if cpp_out is not None:
                pol2, Lp2, ok2 = repair_and_polish(cpp_out, target_L=inc, max_overlap=0.02, iters=30, rho_init=0.04, rho_max=0.12)
                if ok2 and Lp2 < best_Lp:
                    best_Lp, best_pol = Lp2, pol2
        with save_lock:
            cur_inc = L_now[tgt_n]
            if best_pol is not None and best_Lp < cur_inc - 1e-9:
                saved, newL, _ = _try_save(solutions_dir, tgt_n, best_pol, f"family_step_{direction}_from_{src_n}")
                if saved:
                    L_now[tgt_n] = min(cur_inc, newL)
                    g = puzzle_score(tgt_n, cur_inc) - puzzle_score(tgt_n, newL)
                    return (src_n, direction, tgt_n, "WIN", cur_inc, newL, g)
            return (src_n, direction, tgt_n, f"no win (incumbent {cur_inc:.9f}, best_try {best_Lp:.9f})", cur_inc, best_Lp, 0.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_pair, item) for item in pairs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            src_n, direction, tgt_n, status, old_L, new_L, g = res
            if status == "WIN":
                gain += g
                print(f"  [WIN ] {src_n} -> {tgt_n} ({direction}): L {old_L:.9f} -> {new_L:.9f} (+{g:.7f})", flush=True)
            else:
                print(f"  [ -- ] {src_n} -> {tgt_n} ({direction}): {status}", flush=True)
    if gain > 0:
        c = propagate_closures_on_dir(solutions_dir)
        print(f"  [CLOS] priority closures propagated: +{c}", flush=True)
    return gain


def run_sweep(solutions_dir: Path, lb_json: Path, opt_bin: Path, workers: int,
              max_walks: int = 2, include_public_alts: bool = True,
              top_public_only: bool = False,
              max_tasks: int = 120, iters: int = 80) -> float:
    lb_map = {int(d["n"]): float(d["L"]) for d in json.loads(lb_json.read_text(encoding="utf-8"))} if lb_json.exists() else {}
    L_now = stored_L(solutions_dir)
    save_lock = threading.Lock()

    donors = []  # (n, L, sq, tag)
    for n in range(100, 1001):
        jf = solutions_dir / f"n_{n:04d}.json"
        if jf.exists():
            d = json.loads(jf.read_text(encoding="utf-8"))
            donors.append((n, float(d["L"]), np.asarray(d["squares"], dtype=np.float64), "ours"))
    if include_public_alts or top_public_only:
        alts = load_public_alt_donors(L_now, top_only=top_public_only)
        n_alt = 0
        for n, lst in alts.items():
            for Lr, arr, rel in lst[:2]:
                donors.append((n, Lr, arr, f"alt:{rel}"))
                n_alt += 1
        print(f"[DONORS] {len(donors)} layouts total ({n_alt} distinct public alts, top_only={top_public_only})", flush=True)

    # Pre-build midpoint flex candidates during queuing to eliminate geometric misses
    tasks = []
    seen_cand = set()
    for n_src, L_src, sq_src, tag in donors:
        desc = read_two_arm(sq_src, L_src, wide=True)
        if desc is None:
            continue
        l1_tot = len(desc["arm1"]["stacks"])
        l2_tot = len(desc["arm2"]["stacks"])
        for direction in ("up", "down"):
            l1 = l1_tot - (1 if direction == "up" else 0)
            l2 = l2_tot - (1 if direction == "up" else 0)
            if l1 <= 0 or l2 <= 0:
                continue
            mid1, mid2 = l1 // 2, l2 // 2
            cand = build_step_up_flex(desc, mid1, mid2) if direction == "up" else build_step_down_flex(desc, mid1, mid2)
            if cand is None:
                continue
            tgt = len(cand)
            if not (100 <= tgt <= 1000):
                continue
            inc = L_now[tgt]
            Lr = bbox_L(cand)
            if Lr > inc + 0.035:
                continue
            key = (n_src, direction, tgt, round(Lr, 6))
            if key in seen_cand:
                continue
            seen_cand.add(key)
            # Rank by expected improvement vs incumbent + frontier gap priority
            gain_est = max(0.0, inc - (L_src + (1.0 if direction == "up" else -1.0))) / math.sqrt(tgt)
            gap_prio = max(0.0, inc - lb_map.get(tgt, inc)) / math.sqrt(tgt)
            prio = 2.0 * gain_est + gap_prio
            tasks.append((prio, n_src, direction, tgt, tag, desc, cand))

    tasks.sort(key=lambda t: t[0], reverse=True)
    if max_tasks > 0 and len(tasks) > max_tasks:
        tasks = tasks[:max_tasks]
    print(f"[SWEEP] {len(tasks)} pre-verified flex transitions queued across {workers} workers (iters={iters})", flush=True)

    def eval_task(task):
        prio, n_src, direction, tgt, tag, desc, mid_cand = task
        with save_lock:
            inc = L_now[tgt]
        l1 = len(desc["arm1"]["stacks"]) - (1 if direction == "up" else 0)
        l2 = len(desc["arm2"]["stacks"]) - (1 if direction == "up" else 0)
        cuts = []
        for i1 in _cut_indices(l1, 3):
            for i2 in _cut_indices(l2, 2):
                cuts.append((i1, i2))
                if len(cuts) >= 2:
                    break
            if len(cuts) >= 2:
                break

        best_cand_pol = None
        best_Lp = 1e18
        for idx_c, (i1, i2) in enumerate(cuts):
            if idx_c == 0:
                cand = mid_cand
            else:
                cand = build_step_up_flex(desc, i1, i2) if direction == "up" else build_step_down_flex(desc, i1, i2, target_n=tgt)
            if cand is None or len(cand) != tgt:
                continue
            Lr = bbox_L(cand)
            if Lr > inc + 0.035:
                continue
            pol, Lp, ok = repair_and_polish(cand, target_L=inc, max_overlap=0.04, iters=iters, rho_init=0.07, rho_max=0.15)
            if ok and Lp < best_Lp:
                best_Lp = Lp
                best_cand_pol = pol
            if ok and Lp < inc - 1e-8:
                break

        if best_cand_pol is None:
            return None

        if best_Lp < inc + 0.0015:
            cpp_out = _squeeze_cpp(opt_bin, tgt, min(best_Lp, inc), best_cand_pol, seconds=10.0)
            if cpp_out is not None:
                pol2, Lp2, ok2 = repair_and_polish(cpp_out, target_L=inc, max_overlap=0.02, iters=35, rho_init=0.04, rho_max=0.12)
                if ok2 and Lp2 < best_Lp:
                    best_Lp, best_cand_pol = Lp2, pol2

        with save_lock:
            cur_inc = L_now[tgt]
            if best_Lp < cur_inc - 1e-9:
                saved, newL, _ = _try_save(solutions_dir, tgt, best_cand_pol, f"family_step_{direction}_from_{n_src}")
                if saved:
                    L_now[tgt] = min(cur_inc, newL)
                    g = puzzle_score(tgt, cur_inc) - puzzle_score(tgt, newL)
                    return ("win", n_src, direction, tgt, cur_inc, newL, g, best_cand_pol, tag)
        if best_Lp < inc + 0.002:
            return ("near", n_src, direction, tgt, inc, best_Lp, 0.0, best_cand_pol, tag)
        return None

    total_gain = 0.0
    total_wins = 0
    wave_seeds = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kind, n_src, direction, tgt, inc, newL, g, pol_sq, tag = res
                if kind == "win":
                    total_gain += g
                    total_wins += 1
                    print(f"[WIN ] {n_src:4d} ({direction:4s}) -> n={tgt:4d}: L {inc:.9f} -> {newL:.9f} (+{g:.7f}) [{tag[:32]}] ({done}/{len(tasks)})", flush=True)
                    wave_seeds.append((tgt, newL, pol_sq, 1))
                elif max_walks > 1:
                    wave_seeds.append((tgt, newL, pol_sq, 1))
            if done % 10 == 0 or done == len(tasks):
                print(f"[PROG] {done}/{len(tasks)} done, wins={total_wins}, gain=+{total_gain:.7f}", flush=True)

    # Multi-step walks from new wins / near-misses
    visited = set()
    walk_q = wave_seeds
    for walk_depth in range(1, max_walks):
        if not walk_q:
            break
        next_tasks = []
        L_now = stored_L(solutions_dir)
        for n_src, L_src, sq_src, _ in walk_q:
            desc = read_two_arm(sq_src, L_src, wide=True)
            if desc is None:
                continue
            l1_tot = len(desc["arm1"]["stacks"])
            l2_tot = len(desc["arm2"]["stacks"])
            for direction in ("up", "down"):
                l1 = l1_tot - (1 if direction == "up" else 0)
                l2 = l2_tot - (1 if direction == "up" else 0)
                if l1 <= 0 or l2 <= 0:
                    continue
                cand = build_step_up_flex(desc, l1 // 2, l2 // 2) if direction == "up" else build_step_down_flex(desc, l1 // 2, l2 // 2)
                if cand is None:
                    continue
                tgt = len(cand)
                if not (100 <= tgt <= 1000) or (n_src, direction, tgt) in visited:
                    continue
                visited.add((n_src, direction, tgt))
                inc = L_now[tgt]
                if bbox_L(cand) > inc + 0.025:
                    continue
                prio = (inc - lb_map.get(tgt, inc)) / math.sqrt(tgt)
                next_tasks.append((prio, n_src, direction, tgt, f"walk{walk_depth}", desc, cand))
        walk_q = []
        if not next_tasks:
            break
        print(f"[WALK {walk_depth}] {len(next_tasks)} follow-up steps...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(eval_task, t) for t in next_tasks]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                kind, n_src, direction, tgt, inc, newL, g, pol_sq, tag = res
                if kind == "win":
                    total_gain += g
                    total_wins += 1
                    print(f"[WINw] {n_src:4d} ({direction:4s}) -> n={tgt:4d}: L {inc:.9f} -> {newL:.9f} (+{g:.7f})", flush=True)
                    walk_q.append((tgt, newL, pol_sq, walk_depth + 1))

    if total_wins > 0:
        c = propagate_closures_on_dir(solutions_dir)
        print(f"[CLOS] closures propagated: +{c}", flush=True)
    print(f"[DONE] family_step: {total_wins} direct wins, total gain +{total_gain:.7f}", flush=True)
    return total_gain


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261123.json")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-walks", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=120)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--test", action="store_true", help="run reader/control test + priority pairs only")
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--no-alts", action="store_true")
    ap.add_argument("--top-public", action="store_true", help="load top-3 recent public CSVs only")
    args = ap.parse_args()

    if not args.skip_control:
        rc = run_control(args.solutions_dir)
        if rc != 0:
            return rc
    if args.test:
        run_priority_pairs(args.solutions_dir, args.workers, opt_bin=args.opt_bin, iters=args.iters)
        return 0
    run_priority_pairs(args.solutions_dir, args.workers, opt_bin=args.opt_bin, iters=args.iters)
    run_sweep(args.solutions_dir, args.lb_json, args.opt_bin, args.workers,
              max_walks=args.max_walks,
              include_public_alts=(not args.no_alts and not args.top_public),
              top_public_only=args.top_public,
              max_tasks=args.max_tasks, iters=args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

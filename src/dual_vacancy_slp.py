#!/usr/bin/env python3
"""
dual_vacancy_slp.py — LP-dual stress-guided vacancy drop + homotopy kick + Wide-TR SLP.

Given a high-density donor packing for (n + 1) or (n + 2) squares (often in a different
and superior structural basin than incumbent n), solves a local HiGHS linear program via
`_build_constraints` to extract exact dual shadow prices (`ineqlin.marginals`) along the
load-bearing force chains. Removing high-dual-stress squares breaks the spanning constraint
network so `homotopy_kick` and Wide-TR Contact-LP (`repair_and_polish`) collapse the layout
into the donor's tighter container side.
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
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import load_squares, write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from slp_polish import _build_constraints, half_ext, near_pairs, pair_gaps, repair_and_polish, shift_to_origin  # noqa: E402
from validator import puzzle_score  # noqa: E402


def dual_stress_indices(sq: np.ndarray, k_top: int = 5, min_dist: float = 1.8) -> List[int]:
    """Return up to `k_top` spatially separated high-LP-dual-stress square indices (plus outer-wall anchors)."""
    n = len(sq)
    sq0, L = shift_to_origin(sq)
    rho, rho_t = 0.02, 0.01
    built, rhs, _ = _build_constraints(sq0, L, margin=0.0, contact=0.06, rho_t=rho_t)

    stress = np.zeros(n, dtype=np.float64)
    if built is not None and len(rhs) > 0:
        rows, cols, vals = built
        nv = 3 * n + 1
        A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), nv)).tocsc()
        c = np.zeros(nv, dtype=np.float64)
        c[-1] = 1.0
        bounds = [(-rho, rho), (-rho, rho), (-rho_t, rho_t)] * n + [(-rho, rho)]
        res = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs")
        if res.status == 0 and getattr(res, "ineqlin", None) is not None and res.ineqlin.marginals is not None:
            dual = np.abs(np.asarray(res.ineqlin.marginals, dtype=np.float64))
            mask = cols < 3 * n
            sq_idx = cols[mask] // 3
            weights = dual[rows[mask]] * np.abs(vals[mask])
            stress = np.bincount(sq_idx, weights=weights, minlength=n)

    # Always fold tight contact count & outer-wall contact as tiebreaker / fallback
    pairs = near_pairs(sq0, 0.02)
    touch = np.zeros(n, dtype=np.float64)
    if len(pairs):
        g = pair_gaps(sq0, pairs)
        tight = g < 1e-4
        if np.any(tight):
            np.add.at(touch, pairs[tight, 0], 1.0)
            np.add.at(touch, pairs[tight, 1], 1.0)
    h = half_ext(sq0[:, 2])
    on_wall = (
        (sq0[:, 0] - h < 1e-3)
        | (sq0[:, 0] + h > L - 1e-3)
        | (sq0[:, 1] - h < 1e-3)
        | (sq0[:, 1] + h > L - 1e-3)
    )
    wall_bonus = np.where(on_wall, 0.15, 0.0)
    total_score = stress * 100.0 + wall_bonus + touch * 1e-3

    # Spatially separated greedy top selection
    chosen: List[int] = []
    for idx in np.argsort(-total_score).tolist():
        if all(math.hypot(float(sq0[idx, 0] - sq0[p, 0]), float(sq0[idx, 1] - sq0[p, 1])) >= min_dist for p in chosen):
            chosen.append(int(idx))
            if len(chosen) >= max(1, k_top - 1):
                break
    # Also ensure at least one high-stress wall square is included
    wall_idxs = [int(i) for i in np.argsort(-total_score).tolist() if on_wall[i] and i not in chosen]
    if wall_idxs and len(chosen) < k_top:
        chosen.append(wall_idxs[0])
    while len(chosen) < min(k_top, n):
        rem = [int(i) for i in np.argsort(-total_score).tolist() if i not in chosen]
        if not rem:
            break
        chosen.append(rem[0])
    return chosen


def _run_cpp(opt_bin: Path, mode: str, n: int, L_bar: float, arr: np.ndarray, seed: int, seconds: float) -> Optional[np.ndarray]:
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
    ap.add_argument("--only", type=str, default=None, help="comma-separated target n list")
    ap.add_argument("--max-n", type=int, default=790)
    ap.add_argument("--min-gap", type=float, default=3.5e-4)
    ap.add_argument("--max-trials", type=int, default=36)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--k-top", type=int, default=3)
    ap.add_argument("--slp-iters", type=int, default=65)
    ap.add_argument("--cpp-sec", type=float, default=8.0)
    ap.add_argument("--verify-dual-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lb = _load_lb(args.lb_json) if args.lb_json.exists() else {}
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())

    jobs = []  # (tgt_n // 200, -gap, dk, tgt_n, donor_n)
    if args.only:
        only_ns = [int(x.strip()) for x in args.only.split(",") if x.strip()]
        cand_range = only_ns
    else:
        cand_range = list(range(100, args.max_n + 1))

    for n in cand_range:
        gap = puzzle_score(n, L_now[n]) - puzzle_score(n, lb.get(n, L_now[n]))
        if not args.only and gap < args.min_gap:
            continue
        for dk in (1, 2):
            dn = n + dk
            if dn > 1000 or not (args.solutions_dir / f"n_{dn:04d}.json").exists():
                continue
            gap_d = puzzle_score(dn, L_now[dn]) - puzzle_score(dn, lb.get(dn, L_now[dn]))
            dL = L_now[dn] - L_now[n]
            if args.only or (dL < 0.032 and gap_d < gap * 0.85):
                jobs.append((n // 250, -gap, dk, n, dn))

    jobs.sort()
    max_pairs = max(1, (args.max_trials + args.k_top - 1) // args.k_top)
    jobs = jobs[:max_pairs]
    print(f"[INIT] score_before={score_before:.10f}, selected_pairs={len(jobs)}", flush=True)

    # Expand jobs into individual drop trials
    trials = []
    for _, gap_neg, dk, tgt_n, dn in jobs:
        sq_big = load_squares(args.solutions_dir, dn)
        idxs = dual_stress_indices(sq_big, k_top=args.k_top)
        print(f"[DUAL] {dn:4d}->{tgt_n:4d} (dk={dk}, gap={-gap_neg:.6f}, dL={L_now[dn]-L_now[tgt_n]:+.5f}): drop_idxs={idxs}", flush=True)
        if args.verify_dual_only:
            continue
        use_idxs = idxs if dk == 1 else idxs[:2]
        for rank_i, idx in enumerate(use_idxs):
            trials.append((dk, tgt_n, dn, rank_i, idx, sq_big))
            if len(trials) >= args.max_trials:
                break
        if len(trials) >= args.max_trials:
            break

    if args.verify_dual_only:
        return 0

    save_lock = threading.Lock()
    L_cur = dict(L_now)

    def eval_trial(item):
        dk, tgt_n, dn, rank_i, idx1, sq_big = item
        with save_lock:
            inc = L_cur[tgt_n]

        sub = np.delete(sq_big, idx1, axis=0)
        if dk == 2:
            # Relax briefly after 1st removal, then drop 2nd highest-stress square
            pol1, _, ok1 = repair_and_polish(sub, target_L=inc + 0.01, max_overlap=0.02, iters=18, rho_init=0.05, rho_max=0.12, margin=2.5e-9)
            base2 = pol1 if ok1 else sub
            idxs2 = dual_stress_indices(base2, k_top=2)
            sub = np.delete(base2, idxs2[0], axis=0)

        best_pol, best_L = None, 1e9
        # Path A: direct Wide-TR SLP collapse
        polA, LpA, okA = repair_and_polish(sub, target_L=inc, max_overlap=0.03, iters=args.slp_iters, rho_init=0.08, rho_max=0.15, margin=2.5e-9)
        if okA and LpA < best_L:
            best_pol, best_L = polA, LpA

        # Path B: C++ homotopy_kick + Wide-TR SLP
        hk = _run_cpp(args.opt_bin, "homotopy_kick", tgt_n, inc, sub, 5000 + tgt_n * 13 + rank_i, args.cpp_sec)
        if hk is not None and len(hk) == tgt_n:
            polB, LpB, okB = repair_and_polish(hk, target_L=inc, max_overlap=0.03, iters=70, rho_init=0.06, rho_max=0.15, margin=2.5e-9)
            if okB and LpB < best_L:
                best_pol, best_L = polB, LpB

        if best_pol is None:
            return None

        # Follow up promising layouts with perturb_shrink + 40-iter polish
        if best_L < inc + 0.0008:
            ps = _run_cpp(args.opt_bin, "perturb_shrink", tgt_n, min(best_L, inc), best_pol, 7000 + tgt_n * 17 + rank_i, args.cpp_sec)
            if ps is not None and len(ps) == tgt_n:
                polC, LpC, okC = repair_and_polish(ps, target_L=inc, max_overlap=0.02, iters=40, rho_init=0.05, rho_max=0.14, margin=2.5e-9)
                if okC and LpC < best_L:
                    best_pol, best_L = polC, LpC

        with save_lock:
            cur_inc = L_cur[tgt_n]
            if best_L < cur_inc - 1e-9:
                for scale in (0.0, 2e-9, 5e-9):
                    saved, newL, msg = save_atomic_json(
                        args.solutions_dir, tgt_n, best_pol, method="dual_vacancy_slp",
                        safety_scale=scale, source=f"dual_vacancy {dn}->{tgt_n} drop#{rank_i}",
                    )
                    if saved and newL < cur_inc - 1e-9:
                        L_cur[tgt_n] = newL
                        g = puzzle_score(tgt_n, cur_inc) - puzzle_score(tgt_n, newL)
                        return ("win", tgt_n, dn, cur_inc, newL, g, rank_i)
                    if "Rejected" not in msg:
                        break
        return ("near", tgt_n, dn, inc, best_L, 0.0, rank_i) if best_L < inc + 0.001 else None

    wins = 0
    gain = 0.0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_trial, t) for t in trials]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kind, tgt_n, dn, oldL, newL, g, rk = res
                if kind == "win":
                    wins += 1
                    gain += g
                    print(f"[WIN ] {dn:4d}->{tgt_n:4d} drop#{rk}: {oldL:.9f} -> {newL:.9f} (+{g:.7f}) ({done}/{len(trials)})", flush=True)
                else:
                    print(f"[NEAR] {dn:4d}->{tgt_n:4d} drop#{rk}: {newL:.9f} vs {oldL:.9f} ({done}/{len(trials)})", flush=True)
            if done % 6 == 0 or done == len(trials):
                print(f"[PROG] {done}/{len(trials)} done, wins={wins}, gain=+{gain:.7f}, elapsed={time.time()-t0:.0f}s", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] wins={wins} gain=+{gain:.7f} score={score_after:.10f} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

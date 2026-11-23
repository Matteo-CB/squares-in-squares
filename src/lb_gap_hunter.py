#!/usr/bin/env python3
"""
lb_gap_hunter.py — Targeted Sprint 3 & 4 Frontier Hunter

Focuses 100% of compute on the exact puzzles where our current portfolio is behind
the Kaggle per-puzzle leaderboard (or has high excess), using:
  1. Simultaneous (x, y, a, L) Homotopy L-BFGS continuous shrink (`shrink`)
  2. Localized Seam/Corner Cluster Kicks + Homotopy L-BFGS (`lkick`)
  3. Large Neighborhood Search Corner/End-Cap Destroy & Repair (`lns_zone`)
  4. Collective Tilt Pit-Flip (`pit_flip`)
  5. Cross-Puzzle Drop-Squeeze (`n+1 -> n`) & Void-Insert (`n-1 -> n`)
  6. Cross-Shell Strip-Delete (`m+1 -> m`) & Add-an-L Seam Melt (`m-1 -> m`)

Every improvement is strictly certified via validator.py (eps = 1e-9, Shapely, mpmath.iv)
and propagated immediately via Add-an-L and Downward Removal closures.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from analytical_generators import propagate_closures_on_dir
from goal_campaign import (
    build_add_L_candidate,
    load_all_L,
    load_squares,
    run_super_opt_job,
    score_total,
)
from merger import save_atomic_json
from validator import baseline_L, canonicalize_squares, compute_bounding_square, puzzle_score


def load_lb_map(lb_path: Path) -> Dict[int, float]:
    data = json.loads(lb_path.read_text(encoding="utf-8"))
    return {int(x["n"]): float(x["L"]) for x in data}


def ranked_lb_gaps(L_map: Dict[int, Tuple[float, str]], lb_map: Dict[int, float]) -> List[Tuple[float, float, int]]:
    out = []
    for n in range(1, 1001):
        Lo = L_map[n][0]
        Ll = lb_map.get(n, Lo)  # puzzles absent from the LB file count as no gap
        dsc = (Lo - Ll) / math.sqrt(n)
        if dsc > 1e-7:
            out.append((dsc, Lo - Ll, n))
    out.sort(reverse=True)
    return out


def try_strip_delete_candidates(
    solutions_dir: Path,
    L_map: Dict[int, Tuple[float, str]],
    lb_map: Dict[int, float],
    opt_bin: Path,
    workers: int = 2,
    time_sec: float = 5.0,
    seed: int = 1001,
) -> int:
    """
    For every donor layout in shell m+1 (side m+1+f), try cutting 1-unit outer L-strips
    from each of the 4 corners (TR, TL, BR, BL) to produce a shell-m layout of side ~m+f!
    If the cut layout has n_cut squares and m+f is near or below L_map[n_cut], run
    `shrink` / `lkick` to certify a brand-new shell-m win!
    """
    candidates: List[Tuple[float, int, np.ndarray, str]] = []
    seen_targets = set()

    for n_big in range(40, 1001):
        L_big = L_map[n_big][0]
        if L_big >= baseline_L(n_big) - 1e-4:
            continue
        m_big = int(math.floor(L_big))
        if m_big < 6:
            continue
        f_big = L_big - m_big
        L_cut_target = (m_big - 1) + f_big

        arr = canonicalize_squares(load_squares(solutions_dir, n_big), safety_scale=0.0)
        c = np.abs(np.cos(arr[:, 2]))
        s = np.abs(np.sin(arr[:, 2]))
        he = 0.5 * (c + s)

        # 4 outer L-strip cuts (remove squares whose bounding box overlaps outer 1.0-unit strip)
        masks = [
            ("TR", (arr[:, 0] + he <= L_cut_target + 0.08) & (arr[:, 1] + he <= L_cut_target + 0.08)),
            ("TL", (arr[:, 0] - he >= 1.0 - 0.08) & (arr[:, 1] + he <= L_cut_target + 0.08)),
            ("BR", (arr[:, 0] + he <= L_cut_target + 0.08) & (arr[:, 1] - he >= 1.0 - 0.08)),
            ("BL", (arr[:, 0] - he >= 1.0 - 0.08) & (arr[:, 1] - he >= 1.0 - 0.08)),
        ]
        for tag, mask in masks:
            sub = arr[mask]
            n_sub = len(sub)
            if not (10 <= n_sub < n_big):
                continue
            cur_L = L_map[n_sub][0]
            # Keep if L_cut_target is strictly better or within 0.015 of current best!
            margin = cur_L - L_cut_target
            if margin > -0.015:
                key = (n_sub, round(L_cut_target, 5))
                if key in seen_targets:
                    continue
                seen_targets.add(key)
                # Immediate free check if already strictly inside!
                L_sub, _, _, _, _ = compute_bounding_square(sub)
                if L_sub < cur_L - 1e-7:
                    ok, new_L, _ = save_atomic_json(
                        solutions_dir, n_sub, sub,
                        method=f"strip_cut_{tag}_from_{n_big}", safety_scale=2e-9
                    )
                    if ok:
                        print(f"  [FREE STRIP-CUT WIN] n={n_sub} from {n_big} ({tag}): {cur_L:.8f} -> {new_L:.8f}", flush=True)
                        L_map[n_sub] = (new_L, f"strip_cut_{tag}")
                        continue
                prio = (margin + 0.02) / math.sqrt(n_sub)
                candidates.append((prio, n_sub, sub, f"cut_{tag}_{n_big}"))

    candidates.sort(key=lambda x: x[0], reverse=True)
    # Deduplicate by target n_sub, keep top 2 per n_sub, max 50 total
    picked = []
    per_n: Dict[int, int] = {}
    for prio, n_sub, sub, tag in candidates:
        if per_n.get(n_sub, 0) >= 2:
            continue
        per_n[n_sub] = per_n.get(n_sub, 0) + 1
        picked.append((n_sub, sub, tag))
        if len(picked) >= 45:
            break

    print(f"\n=== WAVE: strip_delete ({len(picked)} shell-down candidates from {len(candidates)} found) ===", flush=True)
    wins = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                run_super_opt_job, "lkick", n_sub, L_map[n_sub][0], sub,
                opt_bin, solutions_dir, seed + idx * 19, time_sec
            )
            for idx, (n_sub, sub, tag) in enumerate(picked)
        ]
        for fut in concurrent.futures.as_completed(futs):
            n, mode, old_L, new_L, ok = fut.result()
            if ok and new_L < old_L - 1e-9:
                wins += 1
                dsc = puzzle_score(n, old_L) - puzzle_score(n, new_L)
                print(f"  [WIN] n={n:4d} (strip_delete): L {old_L:.8f} -> {new_L:.8f} (dScore={dsc:+.6f})", flush=True)
    if wins > 0:
        casc = propagate_closures_on_dir(solutions_dir)
        print(f"  [CLOSURES] Cascaded {casc} additional wins!", flush=True)
    return wins


def main() -> int:
    parser = argparse.ArgumentParser(description="Targeted LB-Gap Frontier Hunter")
    parser.add_argument("--opt-bin", type=Path, required=True)
    parser.add_argument("--solutions-dir", type=Path, required=True)
    parser.add_argument("--lb-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--phase", type=str, default="all",
                        help="Comma-separated: shrink,strip_cut,lkick,lns,drop,insert,pit")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--time-per-job", type=float, default=8.0)
    args = parser.parse_args()

    lb_map = load_lb_map(args.lb_json)
    L_map = load_all_L(args.solutions_dir)
    sc0 = score_total(L_map)
    print(f"[HUNTER START] Certified Score = {sc0:.8f}", flush=True)

    phases = [p.strip() for p in args.phase.split(",") if p.strip()]
    if phases == ["all"]:
        phases = ["shrink", "strip_cut", "lkick", "lns", "drop", "insert", "pit"]

    for p_idx, ph in enumerate(phases):
        L_map = load_all_L(args.solutions_dir)
        gaps = ranked_lb_gaps(L_map, lb_map)

        if ph == "strip_cut":
            try_strip_delete_candidates(
                args.solutions_dir, L_map, lb_map, args.opt_bin,
                workers=args.workers, time_sec=args.time_per_job, seed=args.seed + p_idx * 997
            )
        else:
            targets = [n for _, _, n in gaps[:args.top_k]]
            jobs = []
            if ph == "shrink":
                # Run fast continuous shrink on TOP 120 LB-gap puzzles!
                targets = [n for _, _, n in gaps[:min(120, max(args.top_k, 100))]]
                for n in targets:
                    jobs.append(("shrink", n, L_map[n][0], load_squares(args.solutions_dir, n), args.seed + n, 4.0))
            elif ph == "lkick":
                for n in targets:
                    jobs.append(("lkick", n, L_map[n][0], load_squares(args.solutions_dir, n), args.seed + n * 13 + p_idx, args.time_per_job))
            elif ph == "lns":
                for n in targets:
                    jobs.append(("lns_zone", n, L_map[n][0], load_squares(args.solutions_dir, n), args.seed + n * 29 + p_idx, args.time_per_job))
            elif ph == "pit":
                for n in targets:
                    jobs.append(("pit_flip", n, L_map[n][0], load_squares(args.solutions_dir, n), args.seed + n * 43 + p_idx, args.time_per_job))
            elif ph == "drop":
                for n in targets:
                    if n + 1 <= 1000:
                        jobs.append(("drop_squeeze", n, L_map[n][0], load_squares(args.solutions_dir, n + 1), args.seed + n * 53 + p_idx, args.time_per_job))
            elif ph == "insert":
                for n in targets:
                    if n - 1 >= 4:
                        jobs.append(("insert_relax", n, L_map[n][0], load_squares(args.solutions_dir, n - 1), args.seed + n * 61 + p_idx, args.time_per_job))

            print(f"\n=== PHASE: {ph} ({len(jobs)} top LB-gap puzzles, workers={args.workers}) ===", flush=True)
            wins = 0
            dscore_tot = 0.0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(run_super_opt_job, m, n, Lb, arr, args.opt_bin, args.solutions_dir, sd, ts)
                    for (m, n, Lb, arr, sd, ts) in jobs
                ]
                for fut in concurrent.futures.as_completed(futs):
                    n, mode, old_L, new_L, ok = fut.result()
                    if ok and new_L < old_L - 1e-9:
                        wins += 1
                        dsc = puzzle_score(n, old_L) - puzzle_score(n, new_L)
                        dscore_tot += dsc
                        print(
                            f"  [WIN] n={n:4d} ({mode:<12}): L {old_L:.8f} -> {new_L:.8f} "
                            f"(dL={old_L - new_L:+.6f}, dScore={dsc:+.6f})",
                            flush=True,
                        )
            print(f"=== PHASE DONE: {ph} | Wins={wins}/{len(jobs)}, Direct dScore={dscore_tot:+.6f} ===", flush=True)
            if wins > 0:
                casc = propagate_closures_on_dir(args.solutions_dir)
                print(f"  [CLOSURES] Cascaded {casc} additional wins!", flush=True)

        L_now = load_all_L(args.solutions_dir)
        sc_now = score_total(L_now)
        print(f"[SCORE AFTER {ph.upper()}] {sc_now:.8f} (Total Hunter Gain = {sc0 - sc_now:+.8f})", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

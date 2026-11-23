#!/usr/bin/env python3
"""
goal_campaign.py — Sprint 3 & 4 Deep Optimization Campaign for Kaggle "Squares in Squares"

Systematically identifies and attacks the highest-potential puzzles across n = 1..1000
using our O(n) spatial-hashed C++ L-BFGS / lkick / pit_flip / drop_squeeze / insert_relax
engine + Add-an-L seam relaxation + certified closures.

Every single improvement is strictly certified via validator.py (float64 round-trip,
SAT, mpmath interval arithmetic, Shapely float64, virtual side 1 + 1e-9) before saving.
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
from typing import Dict, List, Optional, Tuple

import numpy as np

from analytical_generators import propagate_closures_on_dir
from merger import make_grid_solution, save_atomic_json
from validator import baseline_L, canonicalize_squares, compute_bounding_square, puzzle_score


def load_all_L(solutions_dir: Path) -> Dict[int, Tuple[float, str]]:
    out: Dict[int, Tuple[float, str]] = {}
    for n in range(1, 1001):
        bl = baseline_L(n)
        jf = solutions_dir / f"n_{n:04d}.json"
        if jf.exists():
            d = json.loads(jf.read_text(encoding="utf-8"))
            out[n] = (float(d["L"]), str(d.get("method", "unknown")))
        else:
            out[n] = (bl, "grid")
    return out


def load_squares(solutions_dir: Path, n: int) -> np.ndarray:
    jf = solutions_dir / f"n_{n:04d}.json"
    if jf.exists():
        d = json.loads(jf.read_text(encoding="utf-8"))
        return np.asarray(d["squares"], dtype=np.float64)
    return np.asarray(make_grid_solution(n), dtype=np.float64)


def write_state_file(path: Path, arr: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(arr)}\n")
        for x, y, a in arr:
            f.write(f"{x:.17g} {y:.17g} {a:.17g}\n")


def run_super_opt_job(
    mode: str,
    n: int,
    L_bar: float,
    init_arr: np.ndarray,
    opt_bin: Path,
    solutions_dir: Path,
    seed: int,
    time_sec: float,
) -> Tuple[int, str, float, float, bool]:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_f = td_p / "init.txt"
        out_f = td_p / "out.txt"
        write_state_file(init_f, init_arr)

        cmd = [
            str(opt_bin), mode, str(n), f"{L_bar:.12f}",
            str(init_f), str(out_f), str(seed), f"{time_sec:.2f}"
        ]
        subprocess.run(cmd, capture_output=True, text=True)

        if not out_f.exists():
            return n, mode, L_bar, L_bar, False

        lines = out_f.read_text(encoding="utf-8").strip().splitlines()
        coords = np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)

        # Already optimized against TARGET_SIDE = 1 + 2.5e-9; certify with safety_scale=0 first,
        # fallback to 2e-9 if needed.
        ok, new_L, msg = save_atomic_json(
            solutions_dir,
            n=n,
            squares=coords,
            method=f"super_{mode}",
            author="Matteo Biyikli & Ajwad Daiki",
            safety_scale=0.0,
        )
        if not ok and "Rejected" in msg:
            ok, new_L, msg = save_atomic_json(
                solutions_dir,
                n=n,
                squares=coords,
                method=f"super_{mode}",
                author="Matteo Biyikli & Ajwad Daiki",
                safety_scale=2e-9,
            )
        return n, mode, L_bar, new_L, ok


def build_add_L_candidate(sq_base: np.ndarray) -> Tuple[int, np.ndarray]:
    arr = canonicalize_squares(sq_base, safety_scale=0.0)
    L_exact, _, _, _, _ = compute_bounding_square(arr)
    fl = int(math.floor(L_exact + 1e-12))
    gap = 3e-9
    L_wall = L_exact + gap
    extra = []
    for j in range(fl + 1):
        extra.append([L_wall + 0.5, j * (1.0 + gap) + 0.5, 0.0])
    for i in range(fl):
        extra.append([i * (1.0 + gap) + 0.5, L_wall + 0.5, 0.0])
    comb = np.vstack([arr, np.asarray(extra, dtype=np.float64)])
    return len(comb), comb


def score_total(L_map: Dict[int, Tuple[float, str]]) -> float:
    return sum(puzzle_score(n, L_map[n][0]) for n in range(1, 1001))


def select_plateau_targets(L_map: Dict[int, Tuple[float, str]], limit: int = 80) -> List[Tuple[float, int]]:
    """
    Signal 2: Puzzles where L[n] is almost equal to L[n+1] (flat plateau -> unused void from n+1).
    Ranked by potential score gain 1/sqrt(n).
    """
    cands = []
    for n in range(5, 1000):
        # Skip perfect squares and proven-tight k^2-1, k^2-2
        k = int(math.isqrt(n))
        if k * k == n:
            continue
        k1 = k + 1
        if n >= k1 * k1 - 2:
            continue
        Ln = L_map[n][0]
        Ln1 = L_map[n + 1][0]
        if abs(Ln1 - Ln) < 2e-4 and Ln < baseline_L(n) - 1e-4:
            # Priority: smaller n has higher dScore/dL, and longer plateaus have bigger voids!
            prio = 1.0 / math.sqrt(n)
            if n + 2 <= 1000 and abs(L_map[n + 2][0] - Ln) < 2e-4:
                prio *= 1.5
            cands.append((prio, n))
    cands.sort(reverse=True)
    return cands[:limit]


def select_spike_targets(L_map: Dict[int, Tuple[float, str]], limit: int = 60) -> List[Tuple[float, int]]:
    """
    Signal 1: Puzzles with largest upward jump L[n] - L[n-1] weighted by 1/sqrt(n).
    Prime candidates for insert_relax from n-1 and lkick/pit_flip!
    """
    cands = []
    for n in range(11, 1001):
        k = int(math.isqrt(n))
        if k * k == n:
            continue
        Ln = L_map[n][0]
        Ln_prev = L_map[n - 1][0]
        jump = Ln - Ln_prev
        if jump > 0.008:
            prio = jump / math.sqrt(n)
            cands.append((prio, n))
    cands.sort(reverse=True)
    return cands[:limit]


def select_addL_melt_targets(L_map: Dict[int, Tuple[float, str]], limit: int = 50) -> List[Tuple[float, int, int]]:
    """
    Signal 3: Pairs (n_base -> n_target) where Add-an-L lands within +0.025 of L[n_target],
    so relaxing the new border seam can break below L[n_target]!
    """
    cands = []
    for n in range(5, 950):
        Ln = L_map[n][0]
        fl = int(math.floor(Ln + 1e-12))
        n_tgt = n + 2 * fl + 1
        if n_tgt > 1000:
            continue
        gap = (Ln + 1.0) - L_map[n_tgt][0]
        if -1e-6 <= gap <= 0.025:
            prio = (0.03 - gap) / math.sqrt(n_tgt)
            cands.append((prio, n, n_tgt))
    cands.sort(reverse=True)
    return cands[:limit]


def select_high_excess_targets(L_map: Dict[int, Tuple[float, str]], limit: int = 80) -> List[Tuple[float, int]]:
    """
    Signal 4: Puzzles with largest remaining excess score(n) across medium & large shells (n >= 40).
    """
    cands = []
    for n in range(40, 1001):
        k = int(math.isqrt(n))
        if k * k == n:
            continue
        Ln = L_map[n][0]
        # Excess area per sqrt(n)
        excess = (Ln * Ln - n) / math.sqrt(n)
        # Focus on fractional sides f in [0.55, 0.96] where two-arm end-caps hold the biggest gaps
        frac = Ln - math.floor(Ln)
        if 0.45 <= frac <= 0.97:
            cands.append((excess / math.sqrt(n), n))
    cands.sort(reverse=True)
    return cands[:limit]


def run_wave(
    wave_name: str,
    jobs: List[Tuple[str, int, float, np.ndarray, int, float]],
    opt_bin: Path,
    solutions_dir: Path,
    workers: int,
) -> Tuple[int, float]:
    print(f"\n=== WAVE: {wave_name} ({len(jobs)} jobs, workers={workers}) ===", flush=True)
    wins = 0
    total_dscore = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(run_super_opt_job, mode, n, L_bar, arr, opt_bin, solutions_dir, seed, tsec)
            for (mode, n, L_bar, arr, seed, tsec) in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            n, mode, old_L, new_L, ok = fut.result()
            if ok and new_L < old_L - 1e-9:
                wins += 1
                dsc = puzzle_score(n, old_L) - puzzle_score(n, new_L)
                total_dscore += dsc
                print(
                    f"  [WIN] n={n:4d} ({mode:<12}): L {old_L:.8f} -> {new_L:.8f} "
                    f"(dL={old_L - new_L:+.6f}, dScore={dsc:+.6f})",
                    flush=True,
                )
    print(f"=== WAVE DONE: {wave_name} | Wins={wins}/{len(jobs)}, Direct dScore={total_dscore:+.6f} ===", flush=True)
    if wins > 0:
        casc = propagate_closures_on_dir(solutions_dir)
        print(f"  [CLOSURES] Cascaded {casc} additional puzzle improvements!", flush=True)
    return wins, total_dscore


def main() -> int:
    parser = argparse.ArgumentParser(description="Sprint 3+4 Deep Optimization Campaign")
    parser.add_argument("--opt-bin", type=Path, required=True)
    parser.add_argument("--solutions-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--waves", type=str, default="plateau,spike,addL,lkick")
    parser.add_argument("--time-per-job", type=float, default=6.0)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    L_map = load_all_L(args.solutions_dir)
    sc_start = score_total(L_map)
    print(f"[CAMPAIGN START] Certified Score = {sc_start:.8f}", flush=True)

    waves = [w.strip() for w in args.waves.split(",") if w.strip()]

    for w_idx, w in enumerate(waves):
        L_map = load_all_L(args.solutions_dir)
        jobs = []
        if w == "plateau":
            targets = select_plateau_targets(L_map, limit=args.limit)
            print(f"[PLATEAU] Found {len(targets)} flat-plateau targets (top: {[t[1] for t in targets[:15]]})", flush=True)
            for prio, n in targets:
                arr_big = load_squares(args.solutions_dir, n + 1)
                jobs.append(("drop_squeeze", n, L_map[n][0], arr_big, args.seed + n * 17 + w_idx, args.time_per_job))
        elif w == "spike":
            targets = select_spike_targets(L_map, limit=args.limit)
            print(f"[SPIKE] Found {len(targets)} jump-spike targets (top: {[t[1] for t in targets[:15]]})", flush=True)
            for prio, n in targets:
                arr_sm = load_squares(args.solutions_dir, n - 1)
                jobs.append(("insert_relax", n, L_map[n][0], arr_sm, args.seed + n * 23 + w_idx, args.time_per_job))
        elif w == "addL":
            targets = select_addL_melt_targets(L_map, limit=args.limit)
            print(f"[ADD-L MELT] Found {len(targets)} Add-an-L melt targets (top: {[(t[1], t[2]) for t in targets[:12]]})", flush=True)
            for prio, n_base, n_tgt in targets:
                n_built, comb = build_add_L_candidate(load_squares(args.solutions_dir, n_base))
                if n_built == n_tgt:
                    jobs.append(("lkick", n_tgt, L_map[n_tgt][0], comb, args.seed + n_tgt * 29 + w_idx, args.time_per_job))
        elif w == "lkick":
            targets = select_high_excess_targets(L_map, limit=args.limit)
            print(f"[LKICK] Found {len(targets)} high-excess targets (top: {[t[1] for t in targets[:15]]})", flush=True)
            for prio, n in targets:
                arr = load_squares(args.solutions_dir, n)
                jobs.append(("lkick", n, L_map[n][0], arr, args.seed + n * 37 + w_idx, args.time_per_job))
        elif w == "pit_flip":
            targets = select_high_excess_targets(L_map, limit=args.limit)
            print(f"[PIT_FLIP] Found {len(targets)} pit-flip targets", flush=True)
            for prio, n in targets:
                arr = load_squares(args.solutions_dir, n)
                jobs.append(("pit_flip", n, L_map[n][0], arr, args.seed + n * 41 + w_idx, args.time_per_job))
        elif w == "quench_all":
            # Fast quench sweep on all puzzles that weren't just quenched
            for n in range(5, 1001):
                k = int(math.isqrt(n))
                if k * k == n:
                    continue
                if L_map[n][0] < baseline_L(n) - 1e-6:
                    arr = load_squares(args.solutions_dir, n)
                    jobs.append(("quench", n, L_map[n][0], arr, args.seed + n, min(2.0, args.time_per_job)))
            jobs = jobs[:args.limit]

        if jobs:
            run_wave(w, jobs, args.opt_bin, args.solutions_dir, args.workers)
            L_after = load_all_L(args.solutions_dir)
            sc_now = score_total(L_after)
            print(f"[AFTER {w.upper()}] Certified Score = {sc_now:.8f} (Cumulative Gain = {sc_start - sc_now:+.8f})", flush=True)

    L_final = load_all_L(args.solutions_dir)
    sc_final = score_total(L_final)
    print(f"\n[CAMPAIGN END] Score: {sc_start:.8f} -> {sc_final:.8f} (Total Gain = {sc_start - sc_final:+.8f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

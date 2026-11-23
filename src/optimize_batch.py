#!/usr/bin/env python3
"""
optimize_batch.py — Stage 2 (C++ SA + BB Quench) + Stage 3 (SLSQP Polish) + Closures

Targets high-ROI puzzles (especially n = 11, 17, 18, 19, 20, 26..30, 37..42, 50..56, etc.)
in parallel, polishes every improvement with SLSQP active-SAT constraints, certifies
strictly via validator.py (1e-9 safety margin + Shapely + mpmath), and propagates all
gains across n = 1..1000 via Add-an-L and Downward Removal closures.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from analytical_generators import propagate_closures_on_dir
from merger import save_atomic_json
from polish_slsqp import polish_packing_slsqp
from validator import baseline_L, puzzle_score


def load_incumbent(solutions_dir: Path, n: int) -> Tuple[float, Optional[np.ndarray]]:
    jf = solutions_dir / f"n_{n:04d}.json"
    if jf.exists():
        d = json.loads(jf.read_text(encoding="utf-8"))
        return float(d["L"]), np.asarray(d["squares"], dtype=np.float64)
    return baseline_L(n), None


def optimize_one_puzzle(
    n: int,
    sa_bin: Path,
    solutions_dir: Path,
    time_sec: float,
    restarts: int,
    seed: int,
    do_polish: bool = True,
) -> Tuple[int, float, float, str]:
    old_L, init_sq = load_incumbent(solutions_dir, n)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_file = td_path / f"out_{n}.txt"
        cmd = [str(sa_bin), str(n), f"{old_L:.12f}", str(out_file), str(seed), str(restarts), f"{time_sec:.2f}"]
        if init_sq is not None:
            init_file = td_path / f"init_{n}.txt"
            with open(init_file, "w", encoding="utf-8") as f:
                for x, y, a in init_sq:
                    f.write(f"{x:.17g} {y:.17g} {a:.17g}\n")
            cmd.append(str(init_file))

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if not out_file.exists():
            # Even if SA didn't improve, try SLSQP polish on existing analytical solution if small enough
            if do_polish and init_sq is not None and n <= 55:
                pol_sq, pol_L = polish_packing_slsqp(init_sq, rounds=3, maxiter=80)
                if pol_L < old_L - 1e-7:
                    ok, final_L, msg = save_atomic_json(
                        solutions_dir, n, pol_sq, method="slsqp_polish", safety_scale=0.0
                    )
                    if ok:
                        return n, old_L, final_L, "slsqp_polish"
            return n, old_L, old_L, "no_change"

        lines = out_file.read_text(encoding="utf-8").strip().splitlines()
        coords = np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)
        method = "sa_bb_quench"

        if do_polish and n <= 60:
            pol_sq, pol_L = polish_packing_slsqp(coords, rounds=4, maxiter=100)
            ok, final_L, msg = save_atomic_json(
                solutions_dir, n, pol_sq, method="sa_bb_quench+slsqp", safety_scale=0.0
            )
            if ok:
                return n, old_L, final_L, "sa_bb_quench+slsqp"

        ok, final_L, msg = save_atomic_json(
            solutions_dir, n, coords, method=method, safety_scale=2e-9
        )
        if ok:
            return n, old_L, final_L, method
        return n, old_L, old_L, f"rejected:{msg}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Stage 2+3 High-ROI Batch Optimizer")
    parser.add_argument("--sa-bin", type=Path, required=True)
    parser.add_argument("--solutions-dir", type=Path, required=True)
    parser.add_argument("--puzzles", type=str, required=True, help="Comma-separated n values")
    parser.add_argument("--time-sec", type=float, default=12.0)
    parser.add_argument("--restarts", type=int, default=120)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ns = [int(x.strip()) for x in args.puzzles.split(",") if x.strip()]
    print(f"[BATCH] Optimizing {len(ns)} puzzles with {args.workers} workers ({args.time_sec}s each): {ns}")

    improved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                optimize_one_puzzle,
                n, args.sa_bin, args.solutions_dir, args.time_sec, args.restarts, args.seed + n * 31
            ): n
            for n in ns
        }
        for fut in concurrent.futures.as_completed(futs):
            n, old_L, new_L, status = fut.result()
            delta_L = old_L - new_L
            delta_sc = puzzle_score(n, old_L) - puzzle_score(n, new_L)
            if delta_L > 1e-8:
                improved += 1
                print(
                    f"  [WIN] n={n:3d}: L {old_L:.8f} -> {new_L:.8f} "
                    f"(dL={delta_L:+.6f}, dScore={delta_sc:+.6f}, {status})",
                    flush=True,
                )
            else:
                print(f"  [---] n={n:3d}: L={old_L:.8f} ({status})", flush=True)

    print(f"\n[BATCH DONE] Directly improved {improved}/{len(ns)} puzzles. Propagating closures...")
    cascaded = propagate_closures_on_dir(args.solutions_dir)
    print(f"[CLOSURES] Cascaded {cascaded} additional improvements across n=1..1000!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

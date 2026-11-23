#!/usr/bin/env python3
"""
run_skeleton_joiner.py — Runs C++ Modular Tilted-Skeleton Crossover & End-Cap Transplant,
followed by Hard-Box L-BFGS Squeeze & Strict Certification.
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
from goal_campaign import load_all_L, load_squares, run_super_opt_job, score_total
from merger import save_atomic_json
from validator import baseline_L, puzzle_score


def dump_donors(solutions_dir: Path, out_file: Path) -> None:
    with open(out_file, "w", encoding="utf-8") as f:
        for n in range(1, 1001):
            jf = solutions_dir / f"n_{n:04d}.json"
            if not jf.exists():
                continue
            d = json.loads(jf.read_text(encoding="utf-8"))
            L = float(d["L"])
            sq = d["squares"]
            f.write(f"DONOR {n} {L:.17g}\n")
            for x, y, a in sq:
                f.write(f"{x:.17g} {y:.17g} {a:.17g}\n")


def load_candidates(cand_file: Path) -> List[Tuple[float, int, float, str, np.ndarray]]:
    out = []
    with open(cand_file, "r", encoding="utf-8") as f:
        lines = iter(f)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("CAND "):
                parts = line.split()
                n = int(parts[1])
                L_est = float(parts[2])
                margin = float(parts[3])
                tag = parts[4]
                coords = []
                for _ in range(n):
                    x, y, a = map(float, next(lines).split())
                    coords.append((x, y, a))
                out.append((margin, n, L_est, tag, np.asarray(coords, dtype=np.float64)))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--joiner-bin", type=Path, required=True)
    parser.add_argument("--opt-bin", type=Path, required=True)
    parser.add_argument("--solutions-dir", type=Path, required=True)
    parser.add_argument("--slack", type=float, default=0.008)
    parser.add_argument("--max-quench", type=int, default=80)
    parser.add_argument("--time-sec", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    L_map = load_all_L(args.solutions_dir)
    sc0 = score_total(L_map)
    print(f"[SKELETON START] Certified Score = {sc0:.8f}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        donors_f = td_p / "donors.txt"
        cands_f = td_p / "cands.txt"

        dump_donors(args.solutions_dir, donors_f)
        proc = subprocess.run(
            [str(args.joiner_bin), str(donors_f), str(cands_f), str(args.slack)],
            capture_output=True, text=True
        )
        print(proc.stdout, flush=True)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return 1

        cands = load_candidates(cands_f)
        print(f"[LOADED] {len(cands)} modular crossover candidates (top 10 margins: "
              f"{[(c[1], round(c[0], 5), c[3]) for c in cands[:10]]})", flush=True)

        # Pass 1: Direct free certification check on candidates with margin > 0
        direct_wins = 0
        to_quench = []
        for margin, n, L_est, tag, coords in cands:
            cur_L = L_map[n][0]
            if margin > 1e-6:
                ok, new_L, msg = save_atomic_json(
                    args.solutions_dir, n, coords,
                    method=f"skeleton_{tag}", author="Matteo Biyikli & Ajwad Daiki", safety_scale=2e-9
                )
                if ok:
                    direct_wins += 1
                    dsc = puzzle_score(n, cur_L) - puzzle_score(n, new_L)
                    print(f"  [DIRECT WIN] n={n:4d} ({tag}): {cur_L:.8f} -> {new_L:.8f} (dScore={dsc:+.6f})", flush=True)
                    L_map[n] = (new_L, f"skeleton_{tag}")
                    # Also queue it for tightening squeeze!
                    to_quench.append((n, new_L, coords, tag))
                    continue
            to_quench.append((n, cur_L, coords, tag))

        to_quench = to_quench[:args.max_quench]
        print(f"\n[QUENCHING] Running hard-box L-BFGS + lkick on top {len(to_quench)} candidates...", flush=True)
        quench_wins = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    run_super_opt_job, "lkick", n, L_bar, coords,
                    args.opt_bin, args.solutions_dir, 9000 + idx * 31, args.time_sec
                )
                for idx, (n, L_bar, coords, tag) in enumerate(to_quench)
            ]
            for fut in concurrent.futures.as_completed(futs):
                n, mode, old_L, new_L, ok = fut.result()
                if ok and new_L < old_L - 1e-9:
                    quench_wins += 1
                    dsc = puzzle_score(n, old_L) - puzzle_score(n, new_L)
                    print(f"  [SKELETON+QUENCH WIN] n={n:4d}: {old_L:.8f} -> {new_L:.8f} (dScore={dsc:+.6f})", flush=True)

        if direct_wins + quench_wins > 0:
            casc = propagate_closures_on_dir(args.solutions_dir)
            print(f"  [CLOSURES] Cascaded {casc} additional wins!", flush=True)

    L_final = load_all_L(args.solutions_dir)
    sc1 = score_total(L_final)
    print(f"\n[SKELETON END] Score: {sc0:.8f} -> {sc1:.8f} (Total Gain = {sc0 - sc1:+.8f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

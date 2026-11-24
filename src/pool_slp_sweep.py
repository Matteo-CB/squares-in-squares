#!/usr/bin/env python3
"""
pool_slp_sweep.py — High-gap pool polishing with Wide-TR Contact-LP (SLP) and C++ squeeze.

Scans candidate packings accumulated in `build/mega/pool` (written by campaign heuristics),
filters for high-frontier-gap puzzles (`gap_score > min_gap`) near current records, prioritizes
smallest/fastest puzzles first, and runs `slp_polish.repair_and_polish` followed by C++
perturbation shrink and automatic closure propagation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from slp_polish import min_gap, near_pairs, repair_and_polish  # noqa: E402
from validator import puzzle_score  # noqa: E402


def _run_cpp(opt_bin: Path, n: int, L_bar: float, arr: np.ndarray, seed: int, seconds: float) -> Optional[np.ndarray]:
    if not opt_bin.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        inf, outf = Path(td) / "init.txt", Path(td) / "out.txt"
        write_state_file(inf, arr)
        try:
            subprocess.run(
                [str(opt_bin), "perturb_shrink", str(n), f"{L_bar:.15f}", str(inf), str(outf), str(seed), f"{seconds:.2f}"],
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
    ap.add_argument("--pool-dir", type=Path, default=ROOT / "build" / "mega" / "pool")
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261124.json")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-gap", type=float, default=5.0e-5)
    ap.add_argument("--max-dL", type=float, default=0.012)
    ap.add_argument("--max-seeds", type=int, default=45)
    ap.add_argument("--max-per-n", type=int, default=3)
    ap.add_argument("--iters", type=int, default=75)
    ap.add_argument("--cpp-sec", type=float, default=10.0)
    args = ap.parse_args()

    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lb = _load_lb(args.lb_json) if args.lb_json.exists() else {}
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())

    raw_cands = []
    if args.pool_dir.is_dir():
        for f in sorted(args.pool_dir.glob("n_*.txt")):
            parts = f.stem.split("_")
            if len(parts) < 3:
                continue
            try:
                n = int(parts[1])
                Lv = float(parts[2])
            except ValueError:
                continue
            if not (10 <= n <= 1000):
                continue
            gap = puzzle_score(n, L_now[n]) - puzzle_score(n, lb.get(n, L_now[n]))
            dL = Lv - L_now[n]
            if gap > args.min_gap and dL < args.max_dL:
                raw_cands.append((n // 250, -gap, dL, n, Lv, f))

    raw_cands.sort()
    selected = []
    per_n: Dict[int, int] = {}
    for _, neg_gap, dL, n, Lv, f in raw_cands:
        if per_n.get(n, 0) >= args.max_per_n:
            continue
        per_n[n] = per_n.get(n, 0) + 1
        selected.append((n, Lv, -neg_gap, dL, f))
        if len(selected) >= args.max_seeds:
            break

    print(f"[INIT] score_before={score_before:.10f}, pool_eligible={len(raw_cands)}, selected={len(selected)}", flush=True)
    if not selected:
        return 0

    save_lock = threading.Lock()
    L_cur = dict(L_now)

    def eval_pool(item):
        n, Lv, gap, dL, f = item
        with save_lock:
            inc = L_cur[n]
        try:
            lines = f.read_text(encoding="utf-8").strip().splitlines()
            arr = np.asarray([list(map(float, ln.split())) for ln in lines[1 : n + 1]], dtype=np.float64)
            if len(arr) != n:
                return None
        except Exception:
            return None

        if min_gap(arr, near_pairs(arr, 0.10)) < -0.04:
            return None

        pol, Lp, ok = repair_and_polish(
            arr, target_L=inc, max_overlap=0.04, iters=args.iters,
            rho_init=0.07, rho_max=0.15, margin=2.5e-9,
        )
        if not ok:
            return None
        if Lp < inc + 0.0025:
            out = _run_cpp(args.opt_bin, n, min(Lp, inc), pol, 8000 + hash(f.name) % 10000, args.cpp_sec)
            if out is not None:
                pol2, Lp2, ok2 = repair_and_polish(
                    out, target_L=inc, max_overlap=0.02, iters=45,
                    rho_init=0.05, rho_max=0.14, margin=2.5e-9,
                )
                if ok2 and Lp2 < Lp:
                    pol, Lp = pol2, Lp2

        with save_lock:
            cur_inc = L_cur[n]
            if Lp < cur_inc - 1e-9:
                for scale in (0.0, 2e-9, 5e-9):
                    saved, newL, msg = save_atomic_json(
                        args.solutions_dir, n, pol, method="pool_slp_sweep",
                        safety_scale=scale, source=f"pool:{f.name}",
                    )
                    if saved and newL < cur_inc - 1e-9:
                        L_cur[n] = newL
                        g = puzzle_score(n, cur_inc) - puzzle_score(n, newL)
                        return ("win", n, cur_inc, newL, g, f.name)
                    if "Rejected" not in msg:
                        break
        return ("near", n, inc, Lp, 0.0, f.name) if Lp < inc + 0.001 else None

    wins = 0
    gain = 0.0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_pool, it) for it in selected]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kind, n, oldL, newL, g, fname = res
                if kind == "win":
                    wins += 1
                    gain += g
                    print(f"[WIN ] n={n:4d} {oldL:.9f} -> {newL:.9f} (+{g:.7f}) [{fname}] ({done}/{len(selected)})", flush=True)
                else:
                    print(f"[NEAR] n={n:4d} {newL:.9f} vs {oldL:.9f} [{fname}] ({done}/{len(selected)})", flush=True)
            if done % 10 == 0 or done == len(selected):
                print(f"[PROG] {done}/{len(selected)} done, wins={wins}, gain=+{gain:.7f}, elapsed={time.time()-t0:.0f}s", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] wins={wins} gain=+{gain:.7f} score={score_after:.10f} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
hybrid_slp_search.py — Wide-TR Contact-LP repair & polish over campaign pool and seed basins.

    python -E src/hybrid_slp_search.py --workers 6 --iters 80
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
from slp_polish import bbox_L, min_gap, near_pairs, repair_and_polish, shift_to_origin  # noqa: E402
from validator import puzzle_score  # noqa: E402


def _load_state_txt(path: Path) -> Optional[Tuple[int, np.ndarray]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if not lines:
            return None
        n = int(lines[0].strip())
        if len(lines) < n + 1:
            return None
        arr = np.asarray([list(map(float, ln.split()[:3])) for ln in lines[1 : n + 1]], dtype=np.float64)
        if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        return n, arr
    except Exception:
        return None


def _squeeze_cpp(opt_bin: Path, n: int, L_bar: float, sq: np.ndarray, seconds: float = 15.0) -> Optional[np.ndarray]:
    if not opt_bin.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        f_in, f_out = Path(td) / "in.txt", Path(td) / "out.txt"
        write_state_file(f_in, sq)
        for mode in ("repair", "lkick"):
            try:
                subprocess.run(
                    [str(opt_bin), mode, str(n), f"{L_bar:.15f}", str(f_in), str(f_out), "1", f"{seconds:.1f}"],
                    capture_output=True, text=True, timeout=seconds * 3 + 60,
                )
            except subprocess.TimeoutExpired:
                continue
            if f_out.exists():
                parsed = _load_state_txt(f_out)
                if parsed is not None and parsed[0] == n:
                    return parsed[1]
    return None


def _try_save(solutions_dir: Path, n: int, sq: np.ndarray, method: str, source: str) -> Tuple[bool, float, str]:
    for scale in (0.0, 2e-9, 5e-9):
        ok, newL, msg = save_atomic_json(solutions_dir, n, sq, method=method, safety_scale=scale, source=source)
        if ok:
            return True, newL, msg
        if "Rejected" not in msg:
            break
    return False, 0.0, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--pool-dir", type=Path, default=ROOT / "build" / "mega" / "pool")
    ap.add_argument("--seeds-dir", type=Path, default=ROOT / "build" / "mega" / "compose_seeds")
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261123.json")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--pool-slack", type=float, default=0.12)
    ap.add_argument("--seed-slack", type=float, default=0.015)
    args = ap.parse_args()

    t0 = time.time()
    lb_map: Dict[int, float] = (
        {int(d["n"]): float(d["L"]) for d in json.loads(args.lb_json.read_text(encoding="utf-8"))}
        if args.lb_json.exists() else {}
    )
    L_now = stored_L(args.solutions_dir)
    save_lock = threading.Lock()

    tasks = []
    seen_sig = set()
    for folder, slack, tag in ((args.pool_dir, args.pool_slack, "pool"), (args.seeds_dir, args.seed_slack, "seed")):
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.txt")):
            parsed = _load_state_txt(f)
            if parsed is None:
                continue
            n, arr = parsed
            if not (1 <= n <= 1000):
                continue
            arr, L_seed = shift_to_origin(arr)
            inc = L_now[n]
            if L_seed > inc + slack or L_seed < math.sqrt(n) - 1e-6:
                continue
            sig = (n, round(L_seed, 7))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            gap = (inc - lb_map.get(n, inc)) / math.sqrt(n)
            tasks.append((gap, -(L_seed - inc), n, L_seed, arr, f"{tag}:{f.name}"))

    tasks.sort(key=lambda t: (t[0], t[1]), reverse=True)
    print(f"[POOL-SLP] {len(tasks)} candidate basins queued across {args.workers} workers (iters={args.iters})", flush=True)
    if not tasks:
        return 0

    def run_one(task):
        gap, _, n, L_seed, arr, tag = task
        with save_lock:
            inc = L_now[n]
        g0 = min_gap(arr, near_pairs(arr, 0.35))
        if g0 < -0.04:
            return None
        pol, Lp, ok = repair_and_polish(arr, target_L=inc, max_overlap=0.035,
                                        iters=args.iters, rho_init=0.06, rho_max=0.15, margin=2.5e-9)
        if not ok:
            return None
        if Lp < inc + 0.003:
            cpp_out = _squeeze_cpp(args.opt_bin, n, min(Lp, inc), pol, seconds=15.0)
            if cpp_out is not None:
                pol2, Lp2, ok2 = repair_and_polish(cpp_out, target_L=inc, max_overlap=0.02,
                                                  iters=35, rho_init=0.04, rho_max=0.12, margin=2.5e-9)
                if ok2 and Lp2 < Lp:
                    pol, Lp = pol2, Lp2
        with save_lock:
            cur_inc = L_now[n]
            if Lp < cur_inc - 1e-9:
                saved, newL, _ = _try_save(args.solutions_dir, n, pol, "hybrid_slp_pool", tag)
                if saved:
                    L_now[n] = min(cur_inc, newL)
                    g = puzzle_score(n, cur_inc) - puzzle_score(n, newL)
                    return ("win", n, cur_inc, newL, g, tag)
        if Lp < inc + 0.001:
            return ("near", n, inc, Lp, 0.0, tag)
        return None

    wins, total_gain, done = 0, 0.0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is None:
                continue
            kind, n, old_L, new_L, g, tag = res
            if kind == "win":
                wins += 1
                total_gain += g
                print(f"[WIN ] n={n:4d} L {old_L:.9f} -> {new_L:.9f} (+{g:.7f}) [{tag}] ({done}/{len(tasks)})", flush=True)
            elif done % 20 == 0 or new_L < old_L + 0.0005:
                print(f"[NEAR] n={n:4d} L={new_L:.9f} vs {old_L:.9f} [{tag}] ({done}/{len(tasks)})", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] closures propagated: +{c}", flush=True)
    print(f"[DONE] pool SLP: {wins} wins, total gain +{total_gain:.7f} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

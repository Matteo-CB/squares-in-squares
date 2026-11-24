#!/usr/bin/env python3
"""
multi_donor_fault_dp.py — Cross-team multi-donor fault-line DP + Wide-TR SLP polish.

Combines normalized packings from our `solutions/` library, distinct alternative layouts
across top public competition submissions/datasets, and fresh `build/mega/pool` states,
builds the unified corner-gadget DP table (`window_compose.build_table`), and optimizes
both direct winning fault chains and near-bar chains (`F <= f_n + slack`) using
vectorized Wide-TR Contact-LP (`slp_polish.repair_and_polish`) plus C++ squeeze.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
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
from fault_dp import SEAMS, build_chain, chains, kind_of, pair_table, shifted  # noqa: E402
from goal_campaign import load_squares, write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from slp_polish import min_gap, near_pairs, repair_and_polish  # noqa: E402
from validator import puzzle_score  # noqa: E402
from window_compose import INF, WMAX, build_table, normalized, run_repair  # noqa: E402

PUBLIC_CSV_CANDIDATES = [
    ROOT / "build" / "harvest_1710" / "kmmmvs" / "submission.csv",
    ROOT / "build" / "harvest_1625" / "kernels" / "mizeroluckygall__squares-in-squares-best-packing-per-n-lb-22-09" / "submission.csv",
    ROOT / "build" / "harvest_1625" / "datasets" / "evgendvorkin__squares-in-squares-dataset-v1" / "submission.csv",
    ROOT / "build" / "harvest_1625" / "kernels" / "malyshevdanil__squares-in-squares-living-atlas-of-tight-packings" / "submission_merged.csv",
    ROOT / "build" / "harvest_1625" / "datasets" / "alexchilton__squares-in-squares-starter-kit" / "best_current.csv",
    ROOT / "build" / "harvest_1625" / "datasets" / "rosswade__growing-packings-code-and-data" / "growing_improvements.csv",
]


def _layout_sig(sq: np.ndarray) -> Tuple[int, float, int]:
    ang = np.mod(sq[:, 2], math.pi / 2)
    ang = np.minimum(ang, math.pi / 2 - ang)
    nt = int((ang > 0.03).sum())
    med = round(float(np.median(ang[ang > 0.03])), 3) if nt > 0 else 0.0
    return (len(sq), med, nt)


def _discover_public_csvs() -> List[Path]:
    found: List[Path] = []
    seen = set()
    for p in PUBLIC_CSV_CANDIDATES:
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            found.append(p)
    pw_dir = ROOT / "build" / "public_watch"
    if pw_dir.is_dir():
        for p in sorted(pw_dir.rglob("*.csv")):
            name_l = p.name.lower()
            if p.stat().st_size > 10_000_000 and ("submission" in name_l or "baseline" in name_l or "best" in name_l):
                if p.resolve() not in seen:
                    seen.add(p.resolve())
                    found.append(p)
    return found[:12]


def _load_extra_donors(
    L_now: Dict[int, float],
    existing_sigs: Dict[int, List[Tuple[int, float, int]]],
    pool_dir: Optional[Path],
    max_public: int = 500,
    max_pool: int = 200,
) -> Dict[int, Tuple[np.ndarray, float]]:
    """Load structurally distinct alternative donors from public CSVs and mega pool."""
    extras: List[Tuple[float, int, np.ndarray, str]] = []  # (rel_delta, n, sq, tag)

    for csv_path in _discover_public_csvs():
        groups: Dict[int, List[Tuple[float, float, float]]] = {}
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.reader(fh)
                hdr = [c.strip().lower() for c in (next(reader, None) or [])]
                if not ("n" in hdr and "x" in hdr and "y" in hdr and ("angle" in hdr or "deg" in hdr)):
                    continue
                in_i, ix, iy = hdr.index("n"), hdr.index("x"), hdr.index("y")
                ia = hdr.index("angle") if "angle" in hdr else hdr.index("deg")
                deg_mode = "deg" in hdr[ia] and "angle" not in hdr
                for row in reader:
                    if len(row) <= max(in_i, ix, iy, ia):
                        continue
                    try:
                        nv = int(float(row[in_i]))
                        a = float(row[ia])
                        if deg_mode:
                            a = math.radians(a)
                        groups.setdefault(nv, []).append((float(row[ix]), float(row[iy]), a))
                    except ValueError:
                        continue
        except Exception:
            continue

        for nv, pts in groups.items():
            if len(pts) != nv or not (2 <= nv <= 1000):
                continue
            arr = np.asarray(pts, dtype=np.float64)
            sq_n, L_c = normalized(arr)
            if L_c > L_now[nv] + 0.025:
                continue
            sig = _layout_sig(sq_n)
            known = existing_sigs.setdefault(nv, [])
            if any(abs(sig[1] - ks[1]) < 0.015 and abs(sig[2] - ks[2]) <= 4 for ks in known):
                continue
            # Also skip if negative min_gap is wildly invalid
            if min_gap(sq_n, near_pairs(sq_n, 0.05)) < -1e-4:
                continue
            known.append(sig)
            extras.append((L_c - L_now[nv], nv, sq_n, csv_path.parent.name))

    extras.sort(key=lambda t: (t[0], -t[1]))
    out: Dict[int, Tuple[np.ndarray, float]] = {}
    next_id = 1001
    for _, nv, sq_n, _ in extras[:max_public]:
        _, L_c = normalized(sq_n)
        out[next_id] = (sq_n, L_c)
        next_id += 1

    if pool_dir and pool_dir.is_dir():
        pool_items: List[Tuple[float, int, np.ndarray]] = []
        for f in sorted(pool_dir.glob("n_*.txt")):
            parts = f.stem.split("_")
            if len(parts) < 3:
                continue
            try:
                nv = int(parts[1])
                Lv = float(parts[2])
            except ValueError:
                continue
            if not (10 <= nv <= 1000) or Lv > L_now[nv] + 0.02:
                continue
            try:
                lines = f.read_text(encoding="utf-8").strip().splitlines()
                arr = np.asarray([list(map(float, ln.split())) for ln in lines[1 : nv + 1]], dtype=np.float64)
                if len(arr) != nv:
                    continue
                sq_n, L_c = normalized(arr)
                if L_c > L_now[nv] + 0.02:
                    continue
                if min_gap(sq_n, near_pairs(sq_n, 0.05)) < -0.005:
                    continue
                sig = _layout_sig(sq_n)
                known = existing_sigs.setdefault(nv, [])
                if any(abs(sig[1] - ks[1]) < 0.015 and abs(sig[2] - ks[2]) <= 4 for ks in known):
                    continue
                known.append(sig)
                pool_items.append((L_c - L_now[nv], nv, sq_n))
            except Exception:
                continue
        pool_items.sort(key=lambda t: t[0])
        for _, nv, sq_n in pool_items[:max_pool]:
            _, L_c = normalized(sq_n)
            out[next_id] = (sq_n, L_c)
            next_id += 1
    return out


def _run_cpp_perturb(opt_bin: Path, n: int, L_bar: float, arr: np.ndarray, seed: int, seconds: float) -> Optional[np.ndarray]:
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
    ap.add_argument("--slack", type=float, default=0.0045)
    ap.add_argument("--max-near-bar", type=int, default=45)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--cpp-sec", type=float, default=12.0)
    args = ap.parse_args()

    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lb = _load_lb(args.lb_json) if args.lb_json.exists() else {}
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())

    lib: Dict[int, Tuple[np.ndarray, float]] = {}
    sigs: Dict[int, List[Tuple[int, float, int]]] = {}
    for n in range(1, 1001):
        if (args.solutions_dir / f"n_{n:04d}.json").exists():
            sq_n, L_c = normalized(load_squares(args.solutions_dir, n))
            lib[n] = (sq_n, L_c)
            sigs.setdefault(n, []).append(_layout_sig(sq_n))

    extras = _load_extra_donors(L_now, sigs, args.pool_dir)
    lib.update(extras)
    print(f"[DONOR] {len(lib)} total donors ({len(extras)} distinct cross-team/pool), score_before={score_before:.10f}", flush=True)

    TF, TD, TS = build_table(lib, args.workers)
    TK = {k: TF[k, 0] for k in (0, 2, 3, 4)}
    base, PT = {}, {}
    for k2, k3, s2 in ((0, 0, "col"), (0, 0, "row"), (3, 0, "col"), (3, 0, "row"),
                       (2, 0, "tR"), (4, 0, "tR"), (0, 3, "tT"), (3, 3, "tT")):
        if (k2, k3) not in base:
            base[(k2, k3)] = pair_table(TK[k2], TK[k3])
        PT[(k2, k3, s2)] = shifted(*base[(k2, k3)], s2)
    print(f"[TABLE] built in {time.time()-t0:.1f}s ({np.isfinite(TK[0]).sum()} gadgets)", flush=True)

    direct_tasks = []
    near_bar_tasks = []

    for n in range(100, 1001):
        K = int(math.floor(L_now[n] + 1e-12))
        D = n - K * K
        if D < 1 or D > 2 * K or K > WMAX:
            continue
        f_n = L_now[n] - K
        found_ch = chains(K, D, f_n + args.slack, TK, PT, 24)
        near_cnt = 0
        for ch in found_ch:
            for ranks in ([0] * len(ch[1]), [1] + [0] * (len(ch[1]) - 1), [0] * (len(ch[1]) - 1) + [1]):
                donors_used = [int(TD[k, r, w, h, e]) for (w, h, e, k), r in zip(ch[1], ranks)]
                if any(d <= 0 or d not in lib for d in donors_used):
                    continue
                b = build_chain(lib, K, D, ch, ranks, TD, TS)
                if b is None:
                    continue
                arr, L, coll = b
                has_ext = any(d > 1000 for d in donors_used)
                gap_score = puzzle_score(n, L_now[n]) - puzzle_score(n, lb.get(n, L_now[n]))
                if L < L_now[n] - 1e-7 and coll > -0.045:
                    direct_tasks.append((L - L_now[n], n, arr, L, coll, f"d={donors_used}"))
                    break
                elif gap_score > 6e-5 and L <= L_now[n] + args.slack and coll > -0.03 and near_cnt < 2:
                    near_bar_tasks.append((n // 250, -gap_score, L - L_now[n], n, arr, L, coll, f"d={donors_used}"))
                    near_cnt += 1
                    break

    direct_tasks.sort(key=lambda t: t[0])
    near_bar_tasks.sort(key=lambda t: (t[0], t[1], t[2]))
    near_bar_tasks = near_bar_tasks[: args.max_near_bar]
    print(f"[QUEUE] direct_or_repair={len(direct_tasks)}, near_bar={len(near_bar_tasks)}", flush=True)

    save_lock = threading.Lock()
    L_cur = dict(L_now)

    def try_save_locked(n: int, arr: np.ndarray, method: str, src: str) -> Tuple[bool, float]:
        with save_lock:
            cur = L_cur[n]
            for scale in (2e-9, 5e-9):
                ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method=method, safety_scale=scale, source=src)
                if ok and newL < cur - 1e-9:
                    L_cur[n] = newL
                    return True, newL
                if "Rejected" not in msg:
                    break
        return False, L_cur[n]

    def process_direct(item):
        _, n, arr, L, coll, tag = item
        with save_lock:
            inc = L_cur[n]
        if coll >= -1e-12:
            saved, newL = try_save_locked(n, arr, "multi_fault_dp", f"multi_donor {tag}")
            if saved:
                return ("win", n, inc, newL, tag, "direct")
        pol, Lp, ok = repair_and_polish(arr, target_L=inc, max_overlap=0.045, iters=args.iters, rho_init=0.06, rho_max=0.15, margin=2.5e-9)
        if ok and Lp < inc - 1e-9:
            saved, newL = try_save_locked(n, pol, "multi_fault_dp_slp", f"multi_donor_slp {tag}")
            if saved:
                return ("win", n, inc, newL, tag, "slp")
        out = run_repair(args.opt_bin, n, inc, arr, 20.0)
        if out is not None and len(out) == n:
            saved, newL = try_save_locked(n, out, "multi_fault_dp_rep", f"multi_donor_rep {tag}")
            if saved:
                return ("win", n, inc, newL, tag, "cpp_rep")
        return None

    def process_near(item):
        _, _, _, n, arr, L, coll, tag = item
        with save_lock:
            inc = L_cur[n]
        pol, Lp, ok = repair_and_polish(arr, target_L=inc, max_overlap=0.035, iters=args.iters, rho_init=0.06, rho_max=0.15, margin=2.5e-9)
        if not ok:
            return None
        if Lp < inc + 0.0025:
            out = _run_cpp_perturb(args.opt_bin, n, min(Lp, inc), pol, 3000 + n, args.cpp_sec)
            if out is not None:
                pol2, Lp2, ok2 = repair_and_polish(out, target_L=inc, max_overlap=0.025, iters=40, rho_init=0.05, rho_max=0.14, margin=2.5e-9)
                if ok2 and Lp2 < Lp:
                    pol, Lp = pol2, Lp2
        if Lp < inc - 1e-9:
            saved, newL = try_save_locked(n, pol, "multi_fault_dp_slp", f"near_bar {tag}")
            if saved:
                return ("win", n, inc, newL, tag, "near_bar")
        return ("near", n, inc, Lp, tag, "miss") if Lp < inc + 0.0015 else None

    wins = 0
    gain = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(process_direct, direct_tasks):
            if res is not None:
                _, n, oldL, newL, tag, how = res
                g = puzzle_score(n, oldL) - puzzle_score(n, newL)
                gain += g
                wins += 1
                print(f"[WIN ] n={n:4d} {oldL:.9f} -> {newL:.9f} (+{g:.7f}) [{how}] {tag}", flush=True)
        for i, res in enumerate(ex.map(process_near, near_bar_tasks), 1):
            if res is None:
                continue
            kind, n, oldL, newL, tag, how = res
            if kind == "win":
                g = puzzle_score(n, oldL) - puzzle_score(n, newL)
                gain += g
                wins += 1
                print(f"[WIN ] n={n:4d} {oldL:.9f} -> {newL:.9f} (+{g:.7f}) [{how}] {tag} ({i}/{len(near_bar_tasks)})", flush=True)
            else:
                print(f"[NEAR] n={n:4d} {newL:.9f} vs {oldL:.9f} {tag} ({i}/{len(near_bar_tasks)})", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] wins={wins} gain=+{gain:.7f} score={score_after:.10f} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

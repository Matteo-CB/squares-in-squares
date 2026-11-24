#!/usr/bin/env python3
"""
cross_slice.py — Universal zero-overlap Cross-Slice transitions (DOWN & UP) + Wide-TR SLP polish.

Instead of relying on rigid arm/stack detection, removes (or duplicates) an axis-aligned
cross strip |x - x_c| < w/2 union |y - y_c| < w/2 from any donor packing, shifts the
remaining quadrants rigidly, verifies near-feasibility, and polishes with Wide-TR Contact-LP.

    python -E src/cross_slice.py --workers 6 --iters 85 --top-targets 30 --top-public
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
from family_step import load_public_alt_donors  # noqa: E402
from goal_campaign import write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import stored_L  # noqa: E402
from slp_polish import bbox_L, min_gap, near_pairs, repair_and_polish, shift_to_origin  # noqa: E402
from validator import puzzle_score  # noqa: E402


def _diverse_select(cands: List[Tuple[float, float, np.ndarray, float, float]], max_cuts: int) -> List[Tuple[np.ndarray, float, float, float, float]]:
    """Select up to `max_cuts` spatially separated cuts sorted by descending gap then ascending L."""
    cands.sort(key=lambda t: (-min(t[0], 1e-6), t[1]))
    chosen = []
    out = []
    for g, Lc, arr, xc, yc in cands:
        if any(abs(xc - px) + abs(yc - py) < 3.0 for px, py in chosen):
            continue
        chosen.append((xc, yc))
        out.append((arr, g, Lc, xc, yc))
        if len(out) >= max_cuts:
            break
    return out


def find_cross_cuts_down(sq: np.ndarray, L: float, tgt_n: int, max_cuts: int = 3) -> List[Tuple[np.ndarray, float, float, float, float]]:
    """Find up to `max_cuts` diverse cross-slice DOWN candidates hitting `tgt_n` with min_gap > -0.025."""
    n = len(sq)
    need = n - tgt_n
    if need < 5 or L < 4.0:
        return []
    xs = np.linspace(1.5, L - 1.5, 50)
    ys = np.linspace(1.5, L - 1.5, 50)
    exact_cands = []
    trim_cands = []

    for w in (1.0, 1.04, 0.96):
        hw = 0.5 * w
        mx = np.abs(sq[:, 0][None, :] - xs[:, None]) < hw   # (Kx, n)
        my = np.abs(sq[:, 1][None, :] - ys[:, None]) < hw   # (Ky, n)
        sx = mx.sum(axis=1)[:, None]
        sy = my.sum(axis=1)[None, :]
        inter = mx.astype(np.int16) @ my.astype(np.int16).T
        rem_cnt = sx + sy - inter

        for allow_trim in (0, 1, 2):
            hit_ix, hit_iy = np.nonzero(rem_cnt == need - allow_trim)
            if len(hit_ix) == 0:
                continue
            # Subsample evenly if many grid hits
            if len(hit_ix) > 36:
                idx_sub = np.linspace(0, len(hit_ix) - 1, 36, dtype=int)
                hit_ix, hit_iy = hit_ix[idx_sub], hit_iy[idx_sub]
            for ix, iy in zip(hit_ix, hit_iy):
                xc, yc = float(xs[ix]), float(ys[iy])
                rem_mask = mx[ix] | my[iy]
                arr = sq[~rem_mask].copy()
                arr[arr[:, 0] > xc, 0] -= w
                arr[arr[:, 1] > yc, 1] -= w
                if allow_trim > 0:
                    # Drop outer-wall squares closest to x=L or y=L
                    order = np.argsort(-(np.maximum(arr[:, 0], arr[:, 1]) + 0.01 * (arr[:, 0] + arr[:, 1])))
                    arr = np.delete(arr, order[:allow_trim], axis=0)
                if len(arr) != tgt_n:
                    continue
                arr, Lc = shift_to_origin(arr)
                g = min_gap(arr, near_pairs(arr, 0.35))
                if g > -0.025:
                    target_list = exact_cands if allow_trim == 0 else trim_cands
                    target_list.append((g, Lc, arr, xc, yc))
        if exact_cands:
            break

    pool = exact_cands if exact_cands else trim_cands
    return _diverse_select(pool, max_cuts)


def find_cross_cuts_up(sq: np.ndarray, L: float, tgt_n: int, max_cuts: int = 2) -> List[Tuple[np.ndarray, float, float, float, float]]:
    """Find up to `max_cuts` diverse cross-slice UP candidates hitting `tgt_n` with min_gap > -0.025."""
    n = len(sq)
    need_add = tgt_n - n
    if need_add < 5 or L < 4.0:
        return []
    xs = np.linspace(1.5, L - 1.5, 40)
    ys = np.linspace(1.5, L - 1.5, 40)
    w = 1.0
    hw = 0.5
    mx = np.abs(sq[:, 0][None, :] - xs[:, None]) < hw
    my = np.abs(sq[:, 1][None, :] - ys[:, None]) < hw
    sx = mx.sum(axis=1)[:, None]
    sy = my.sum(axis=1)[None, :]
    inter = mx.astype(np.int16) @ my.astype(np.int16).T
    add_cnt = sx + sy + inter

    hit_ix, hit_iy = np.nonzero(add_cnt == need_add)
    if len(hit_ix) == 0:
        return []
    if len(hit_ix) > 36:
        idx_sub = np.linspace(0, len(hit_ix) - 1, 36, dtype=int)
        hit_ix, hit_iy = hit_ix[idx_sub], hit_iy[idx_sub]

    cands = []
    for ix, iy in zip(hit_ix, hit_iy):
        xc, yc = float(xs[ix]), float(ys[iy])
        in_x = mx[ix]
        in_y = my[iy]
        in_xy = in_x & in_y
        base = sq.copy()
        base[base[:, 0] > xc + hw, 0] += w
        base[base[:, 1] > yc + hw, 1] += w

        extras = []
        if np.any(in_x):
            ex_x = base[in_x].copy()
            ex_x[:, 0] += w
            extras.append(ex_x)
        if np.any(in_y):
            ex_y = base[in_y].copy()
            ex_y[:, 1] += w
            extras.append(ex_y)
        if np.any(in_xy):
            ex_xy = base[in_xy].copy()
            ex_xy[:, 0] += w
            ex_xy[:, 1] += w
            extras.append(ex_xy)
        arr = np.vstack([base] + extras) if extras else base
        if len(arr) != tgt_n:
            continue
        arr, Lc = shift_to_origin(arr)
        g = min_gap(arr, near_pairs(arr, 0.35))
        if g > -0.025:
            cands.append((g, Lc, arr, xc, yc))
    return _diverse_select(cands, max_cuts)


def _squeeze_lkick(opt_bin: Path, n: int, L_bar: float, sq: np.ndarray, seconds: float = 10.0) -> Optional[np.ndarray]:
    if not opt_bin.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        f_in, f_out = Path(td) / "in.txt", Path(td) / "out.txt"
        write_state_file(f_in, sq)
        try:
            subprocess.run(
                [str(opt_bin), "lkick", str(n), f"{L_bar:.15f}", str(f_in), str(f_out), "1", f"{seconds:.1f}"],
                capture_output=True, text=True, timeout=seconds * 3 + 45,
            )
        except subprocess.TimeoutExpired:
            return None
        if f_out.exists():
            lines = f_out.read_text(encoding="utf-8").strip().splitlines()
            if len(lines) == n + 1:
                return np.asarray([list(map(float, ln.split()[:3])) for ln in lines[1:]], dtype=np.float64)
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
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261123.json")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=85)
    ap.add_argument("--top-targets", type=int, default=30)
    ap.add_argument("--max-target", type=int, default=1000)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--min-gap-score", type=float, default=0.0)
    ap.add_argument("--max-per-target", type=int, default=6)
    ap.add_argument("--donor-ns", type=str, default="", help="comma-separated donor n list")
    ap.add_argument("--donor-max-gap", type=float, default=1.0, help="only use donors with frontier gap <= val")
    ap.add_argument("--cascade", action="store_true", help="run follow-up step from newly won targets")
    ap.add_argument("--top-public", action="store_true")
    ap.add_argument("--save-near-dir", type=Path, default=None, help="save non-winning near-miss layouts")
    ap.add_argument("--near-margin", type=float, default=0.015, help="side margin above incumbent for --save-near-dir")
    args = ap.parse_args()

    t0 = time.time()
    lb_map: Dict[int, float] = (
        {int(d["n"]): float(d["L"]) for d in json.loads(args.lb_json.read_text(encoding="utf-8"))}
        if args.lb_json.exists() else {}
    )
    L_now = stored_L(args.solutions_dir)
    save_lock = threading.Lock()
    donor_filter = {int(x) for x in args.donor_ns.split(",") if x.strip()} if args.donor_ns.strip() else None

    donors = []  # (n, L, sq, tag)
    for jf in sorted(args.solutions_dir.glob("n_*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        n = int(d["n"])
        if n < 100:
            continue
        if donor_filter is not None and n not in donor_filter:
            continue
        gap_n = (float(d["L"]) - lb_map.get(n, float(d["L"]))) / math.sqrt(n)
        if gap_n > args.donor_max_gap:
            continue
        sq, Ls = shift_to_origin(np.asarray(d["squares"], dtype=np.float64))
        donors.append((n, float(d["L"]), sq, "ours"))
    if args.top_public:
        alts = load_public_alt_donors(L_now, top_only=True)
        n_alt = 0
        for n, lst in alts.items():
            if donor_filter is not None and n not in donor_filter:
                continue
            for Lr, arr, rel in lst[:2]:
                gap_n = (Lr - lb_map.get(n, Lr)) / math.sqrt(n)
                if gap_n > args.donor_max_gap:
                    continue
                sq, _ = shift_to_origin(arr)
                donors.append((n, Lr, sq, f"alt:{Path(rel).parent.name[:24]}"))
                n_alt += 1
        print(f"[DONORS] {len(donors)} layouts loaded ({n_alt} public alts)", flush=True)

    # Select targets
    target_gaps = []
    for n in range(100, min(1000, args.max_target) + 1):
        if n not in lb_map:
            continue
        gap = (L_now[n] - lb_map[n]) / math.sqrt(n)
        if gap > max(1e-6, args.min_gap_score):
            target_gaps.append((gap, n))
    target_gaps.sort(reverse=True)
    gap_lookup = dict((n, g) for g, n in target_gaps)
    if donor_filter is not None:
        # In fresh-donor propagation mode, check every nearby gapped target around donor_ns
        selected_targets = sorted({n for n, g in gap_lookup.items() if g > 1e-5})
    else:
        selected_targets = [n for _, n in target_gaps[:args.top_targets]]
        selected_targets.sort(key=lambda n: (n // 150, -gap_lookup[n]))

    print(f"[PRESCREEN] scanning cross-slice cuts for {len(selected_targets)} targets from {len(donors)} donors...", flush=True)
    tasks = []
    for tgt in selected_targets:
        inc = L_now[tgt]
        m_tgt = int(inc)
        per_tgt = []
        cand_donors = []
        for src, L_src, sq_src, tag in donors:
            if src == tgt:
                continue
            direction = "down" if src > tgt else "up"
            diff_n = abs(src - tgt)
            if diff_n < max(5, int(1.4 * m_tgt)) or diff_n > int(2.6 * m_tgt) + 8:
                continue
            L_est = L_src + (-1.0 if direction == "down" else 1.0)
            if inc - 0.12 <= L_est <= inc + 0.035:
                cand_donors.append((abs(L_est - inc), L_est, direction, src, L_src, sq_src, tag))
        cand_donors.sort(key=lambda t: (t[1], t[0]))

        for _, L_est, direction, src, L_src, sq_src, tag in cand_donors[:40]:
            cuts = (
                find_cross_cuts_down(sq_src, L_src, tgt, max_cuts=2)
                if direction == "down"
                else find_cross_cuts_up(sq_src, L_src, tgt, max_cuts=2)
            )
            for arr, g0, Lc, xc, yc in cuts:
                if Lc <= inc + 0.035:
                    per_tgt.append((Lc, -g0, tgt, src, direction, arr, tag, xc, yc))
        per_tgt.sort(key=lambda t: (t[0], t[1]))
        kept = []
        for item in per_tgt:
            if len(kept) >= args.max_per_target:
                break
            kept.append(item)
            tasks.append(item)

    tasks.sort(key=lambda t: (t[2] // 150, -gap_lookup.get(t[2], 0.0), t[0]))
    if args.max_tasks > 0 and len(tasks) > args.max_tasks:
        tasks = tasks[:args.max_tasks]
    print(f"[QUEUE] {len(tasks)} zero/near-zero cross-slice tasks across {len(selected_targets)} targets (screened in {time.time()-t0:.1f}s)", flush=True)
    if not tasks:
        return 0

    def eval_cut(item):
        L_raw, _, tgt, src, direction, arr, tag, xc, yc = item
        with save_lock:
            inc = L_now[tgt]
        if L_raw > inc + 0.04:
            return None
        pol, Lp, ok = repair_and_polish(
            arr, target_L=inc, max_overlap=0.03, iters=args.iters,
            rho_init=0.07, rho_max=0.15, margin=2.5e-9,
        )
        if not ok:
            return None
        if Lp < inc + 0.002:
            cpp_out = _squeeze_lkick(args.opt_bin, tgt, min(Lp, inc), pol, seconds=10.0)
            if cpp_out is not None:
                pol2, Lp2, ok2 = repair_and_polish(
                    cpp_out, target_L=inc, max_overlap=0.02, iters=35,
                    rho_init=0.04, rho_max=0.12, margin=2.5e-9,
                )
                if ok2 and Lp2 < Lp:
                    pol, Lp = pol2, Lp2
        with save_lock:
            cur_inc = L_now[tgt]
            if Lp < cur_inc - 1e-9:
                method = f"cross_slice_{direction}_from_{src}"
                source = f"{tag} cross({xc:.2f},{yc:.2f})"
                saved, newL, _ = _try_save(args.solutions_dir, tgt, pol, method, source)
                if saved:
                    L_now[tgt] = min(cur_inc, newL)
                    g = puzzle_score(tgt, cur_inc) - puzzle_score(tgt, newL)
                    return ("win", tgt, src, direction, cur_inc, newL, g, tag, pol)
            if args.save_near_dir is not None and Lp < cur_inc + args.near_margin:
                args.save_near_dir.mkdir(parents=True, exist_ok=True)
                out_p = args.save_near_dir / f"n_{tgt:04d}_from{src}_{direction}.txt"
                if not out_p.exists():
                    write_state_file(out_p, pol)
        return ("near", tgt, src, direction, inc, Lp, 0.0, tag, None) if Lp < inc + 0.001 else None

    wins, total_gain, done = 0, 0.0, 0
    won_items = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_cut, item) for item in tasks]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kind, tgt, src, direction, old_L, new_L, g, tag, pol_sq = res
                if kind == "win":
                    wins += 1
                    total_gain += g
                    won_items.append((tgt, new_L, pol_sq))
                    print(f"[WIN ] {src:4d} -> {tgt:4d} ({direction:4s}): L {old_L:.9f} -> {new_L:.9f} (+{g:.7f}) [{tag}] ({done}/{len(tasks)})", flush=True)
                elif new_L < old_L + 0.0004:
                    print(f"[NEAR] {src:4d} -> {tgt:4d} ({direction:4s}): L={new_L:.9f} vs {old_L:.9f} [{tag}] ({done}/{len(tasks)})", flush=True)
            if done % 10 == 0 or done == len(tasks):
                print(f"[PROG] {done}/{len(tasks)} done, wins={wins}, gain=+{total_gain:.7f}, elapsed={time.time()-t0:.0f}s", flush=True)

    if args.cascade and won_items:
        cas_tasks = []
        for n_src, L_src, sq_src in won_items:
            m_src = int(L_src)
            for tgt, inc in L_now.items():
                if not (100 <= tgt <= args.max_target) or tgt == n_src:
                    continue
                if abs(n_src - tgt) < max(5, int(1.4 * m_src)) or abs(n_src - tgt) > int(2.6 * m_src) + 8:
                    continue
                direction = "down" if n_src > tgt else "up"
                if L_src + (-1.0 if direction == "down" else 1.0) > inc + 0.025:
                    continue
                cuts = find_cross_cuts_down(sq_src, L_src, tgt, max_cuts=1) if direction == "down" else find_cross_cuts_up(sq_src, L_src, tgt, max_cuts=1)
                for arr, g0, Lc, xc, yc in cuts:
                    if Lc <= inc + 0.025:
                        cas_tasks.append((Lc, -g0, tgt, n_src, direction, arr, "cascade", xc, yc))
        if cas_tasks:
            print(f"[CASC] {len(cas_tasks)} follow-up steps from {len(won_items)} new wins...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(eval_cut, cas_tasks):
                    if res is not None and res[0] == "win":
                        _, tgt, src, direction, old_L, new_L, g, tag, _ = res
                        wins += 1
                        total_gain += g
                        print(f"[WINc] {src:4d} -> {tgt:4d} ({direction:4s}): L {old_L:.9f} -> {new_L:.9f} (+{g:.7f})", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] closures propagated: +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] cross_slice: {wins} wins, gain +{total_gain:.7f}, score={score_after:.10f} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

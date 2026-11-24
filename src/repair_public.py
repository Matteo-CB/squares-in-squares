#!/usr/bin/env python3
"""
repair_public.py — Recover public layouts that beat ours but fail strict validation

public_watch.py only accepts public layouts that pass strict validation as they are
(or with a 2e-9 / 5e-9 dilation). Many public candidates beat our stored side by more
than that but overlap slightly (float rounding, unpolished outputs, contacts written
with too few digits). This tool rescans every downloaded public file (no network),
keeps per puzzle the best raw candidates that beat our side by > 1e-7, and for those
that strict validation rejects runs super_optimizer mode "repair": the layout is
re-settled at fixed sides between its raw side and ours (tightest first), the first
strictly valid state is then squeezed. Results go through merger.save_atomic_json
(strict, monotone) with the original source recorded plus the repair.

    python src/repair_public.py --workers 12 --time 30
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import write_state_file  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import DATA_EXT, NEVER, interpretations, layouts_from_bytes, raw_side, stored_L  # noqa: E402
from slp_polish import min_gap, near_pairs, repair_and_polish, shift_to_origin  # noqa: E402
from validator import puzzle_score  # noqa: E402

PUBLIC_DIRS = ["data/raw/public_watch/notebook", "data/raw/public_watch/dataset", "data/raw/public_watch/github",
               "data/raw/discussions"]


def public_roots() -> list[Path]:
    roots = [ROOT / d for d in PUBLIC_DIRS]
    # older per-notebook downloads (fetch_public_notebooks.py) live directly in data/raw
    for p in (ROOT / "data" / "raw").iterdir():
        if p.is_dir() and "__" in p.name:
            roots.append(p)
    return [r for r in roots if r.exists()]


def scan(L_now: dict, keep: int) -> dict:
    best: dict[int, list] = {}
    n_files = 0
    for root in public_roots():
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in NEVER or p.suffix.lower() not in DATA_EXT:
                continue
            n_files += 1
            try:
                layouts = layouts_from_bytes(p.name, p.read_bytes())
            except (MemoryError, OSError):
                continue
            rel = str(p.relative_to(ROOT))
            for arr in layouts:
                n = len(arr)
                if not (1 <= n <= 1000) or not np.all(np.isfinite(arr)):
                    continue
                for cand in interpretations(arr):
                    Lr = raw_side(cand)
                    if Lr < L_now[n] - 1e-7 and Lr >= math.sqrt(n) - 1e-7:
                        lst = best.setdefault(n, [])
                        if any(abs(Lr - q[0]) < 1e-12 for q in lst):
                            continue
                        if len(lst) < keep or Lr < lst[-1][0]:
                            lst.append((Lr, cand.copy(), rel))
                            lst.sort(key=lambda t: t[0])
                            del lst[keep:]
    print(f"[SCAN] {n_files} fichiers, {len(best)} puzzles avec un candidat brut meilleur", flush=True)
    return best


def repair_one(opt: Path, n: int, L_bar: float, arr: np.ndarray, seconds: float):
    with tempfile.TemporaryDirectory() as td:
        f_in, f_out = Path(td) / "in.txt", Path(td) / "out.txt"
        write_state_file(f_in, arr)
        try:
            subprocess.run([str(opt), "repair", str(n), f"{L_bar:.15f}", str(f_in), str(f_out), "1", f"{seconds:.1f}"],
                           capture_output=True, text=True, timeout=seconds * 3 + 120)
        except subprocess.TimeoutExpired:
            return None
        if not f_out.exists():
            return None
        lines = f_out.read_text(encoding="utf-8").strip().splitlines()
        return np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="Repair near-feasible public layouts that beat ours")
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time", type=float, default=30.0, help="seconds per repair attempt")
    ap.add_argument("--keep", type=int, default=3, help="raw candidates kept per puzzle")
    ap.add_argument("--slp", action="store_true", help="try Wide-TR SLP elastic repair before/after C++ repair")
    ap.add_argument("--slp-only", action="store_true", help="only run Wide-TR SLP repair (skip C++ super_optimizer)")
    args = ap.parse_args()
    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    best = scan(L_now, args.keep)

    def _try_save(n: int, arr: np.ndarray, how: str, src: str):
        for scale in (0.0, 2e-9, 5e-9):
            ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method="public_repair",
                                             safety_scale=scale, source=src)
            if ok:
                return True, newL
            if "Rejected" not in msg:
                break
        return False, L_now[n]

    def work(n):
        old = L_now[n]
        for Lr, arr, rel in best[n]:
            src = f"Kaggle public data {rel}"
            for scale in (0.0, 2e-9, 5e-9):           # as is, first
                ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method="public_watch",
                                                 safety_scale=scale, source=src)
                if ok:
                    return n, old, newL, "as is", rel
                if "Rejected" not in msg:
                    break
            if args.slp or args.slp_only:
                arr_s, _ = shift_to_origin(arr)
                g_raw = min_gap(arr_s, near_pairs(arr_s, 0.35))
                if g_raw > -0.025 and Lr < old - 1e-6:
                    slp_sq, slp_L, slp_ok = repair_and_polish(arr_s, target_L=old, max_overlap=0.025, iters=100)
                    if slp_ok and slp_L < old - 1e-9:
                        saved, newL = _try_save(n, slp_sq, "slp_repaired", f"{src} (repaired via Wide-TR SLP)")
                        if saved:
                            return n, old, newL, "slp_repaired", rel
            if args.slp_only:
                continue
            out = repair_one(args.opt_bin, n, old, arr, args.time)
            if out is None or len(out) != n:
                continue
            if args.slp:
                out_slp, L_slp, ok_slp = repair_and_polish(out, target_L=old, max_overlap=0.025, iters=60)
                if ok_slp and L_slp < old - 1e-9:
                    saved, newL = _try_save(n, out_slp, "repaired+slp", f"{src} (overlaps removed, then SLP)")
                    if saved:
                        return n, old, newL, "repaired+slp", rel
            saved, newL = _try_save(n, out, "repaired", f"{src} (overlaps removed by local relaxation, then squeezed)")
            if saved:
                return n, old, newL, "repaired", rel
        return n, old, old, "-", ""

    gain, wins = 0.0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, old, newL, how, rel in ex.map(work, sorted(best)):
            if newL < old - 1e-9:
                g = puzzle_score(n, old) - puzzle_score(n, newL)
                gain += g
                wins += 1
                print(f"[WIN ] n={n:4d} L {old:.9f} -> {newL:.9f} (+{g:.7f}) {how} <- {rel}", flush=True)
            else:
                Lr = best[n][0][0]
                print(f"[ -- ] n={n:4d} brut {Lr:.9f} vs {old:.9f}: non reparable", flush=True)
    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] fermetures: +{c}", flush=True)
    print(f"[DONE] {wins} puzzles ameliores, gain direct +{gain:.7f} en {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

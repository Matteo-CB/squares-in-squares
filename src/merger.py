#!/usr/bin/env python3
"""
merger.py — Monotone Solution Merger for Kaggle "Squares in Squares" (n = 1..1000)

Implements Rule 3 ("Strict Improvement Only") of the Team Protocol:
  - Starts from the exact baseline grid (or an existing incumbent CSV/ZIP).
  - Scans all atomic JSON files `n_XXXX.json` in the solutions directory.
  - Validates every candidate via `validator.py` (float64 round-trip, SAT,
    mpmath interval arithmetic, Shapely float64, canonical [0, pi/2) angles,
    and strict 1e-9 safety margin on rotated solutions).
  - Accepts a candidate for puzzle n ONLY if L_new < L_current - 1e-9.
  - Writes a clean, Kaggle-ready CSV (500,500 rows, id=0..500499) and runs
    full end-to-end validation on the resulting CSV.
  - Optionally outputs a per-lot summary JSON/report for updating the Team Tracker.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from validator import (
    baseline_L,
    canonicalize_squares,
    compute_bounding_square,
    puzzle_score,
    validate_csv_file,
    validate_puzzle,
)

IMPROVEMENT_TOL = 1e-9
TEAM_AUTHOR = "Matteo Biyikli & Ajwad Daiki"

# One lock per puzzle: save_atomic_json is called from worker threads, and the
# read-incumbent / compare / write sequence must not interleave for the same n.
_N_LOCKS: Dict[int, threading.Lock] = {}
_N_LOCKS_GUARD = threading.Lock()


def _lock_for(n: int) -> threading.Lock:
    with _N_LOCKS_GUARD:
        lock = _N_LOCKS.get(n)
        if lock is None:
            lock = _N_LOCKS[n] = threading.Lock()
        return lock


def make_grid_solution(n: int) -> List[Tuple[float, float, float]]:
    k = int(baseline_L(n))
    squares: List[Tuple[float, float, float]] = []
    for idx in range(n):
        r, c = divmod(idx, k)
        squares.append((c + 0.5, r + 0.5, 0.0))
    return squares


def load_incumbent_csv(
    path: Path, virtual_side_eps: float = 1e-9
) -> Dict[int, Tuple[float, List[Tuple[float, float, float]]]]:
    """Load an existing CSV or ZIP submission into {n: (L, squares)}.

    Every puzzle is canonicalized (angles folded into [0, pi/2), min corner at 0)
    and validated with the SAME strict settings as the final CSV check, so an
    external incumbent can never make the final validation fail.
    """
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path, "r")
        csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
        stream = zf.open(csv_names[0], "r")
        lines = (line.decode("utf-8") for line in stream)
    else:
        zf = None
        stream = open(path, "r", encoding="utf-8", newline="")
        lines = stream

    raw: Dict[int, List[Tuple[int, float, float, float]]] = {}
    try:
        reader = csv.reader(lines)
        header = next(reader, None)
        if header != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError(f"Unexpected header in {path}: {header}")
        for row in reader:
            n_val = int(row[1])
            sq_id = int(row[2])
            raw.setdefault(n_val, []).append((sq_id, float(row[3]), float(row[4]), float(row[5])))
    finally:
        stream.close()
        if zf is not None:
            zf.close()

    out: Dict[int, Tuple[float, List[Tuple[float, float, float]]]] = {}
    for n, items in raw.items():
        if len(items) != n:
            continue
        items.sort(key=lambda t: t[0])
        arr = canonicalize_squares([(x, y, a) for _, x, y, a in items], safety_scale=0.0)
        sq = [(float(x), float(y), float(a)) for x, y, a in arr]
        res = validate_puzzle(
            n, sq, check_canonical_angle=True, virtual_side_eps=virtual_side_eps,
            use_shapely_crosscheck=True, round_trip_float64=True,
        )
        if res.valid:
            out[n] = (res.L, sq)
        else:
            print(f"[INCUMBENT] n={n} skipped: {res.reason}", file=sys.stderr)
    return out


def save_atomic_json(
    solutions_dir: Path,
    n: int,
    squares: np.ndarray,
    method: str,
    author: str = TEAM_AUTHOR,
    safety_scale: float = 2e-9,
    force_overwrite: bool = False,
    source: Optional[str] = None,
) -> Tuple[bool, float, str]:
    """
    Validate and atomically save a solution to `n_XXXX.json` if it strictly
    improves over the existing JSON (or baseline grid) by > 1e-9.
    """
    solutions_dir.mkdir(parents=True, exist_ok=True)
    target = solutions_dir / f"n_{n:04d}.json"

    arr = canonicalize_squares(squares, safety_scale=safety_scale)
    res = validate_puzzle(
        n=n,
        squares=arr,
        check_canonical_angle=True,
        virtual_side_eps=1e-9,
        use_shapely_crosscheck=True,
        round_trip_float64=True,
    )
    if not res.valid:
        return False, baseline_L(n), f"Rejected by validator: {res.reason}"

    with _lock_for(n), _ProcessLock(target):
        return _write_if_better(target, n, arr, res, method, author, force_overwrite, source)


class _ProcessLock:
    """Cross-process lock on one puzzle file (several campaigns / watches may run at
    once): exclusive creation of `n_XXXX.json.lock`; a lock older than 120 s is stale."""

    def __init__(self, target: Path, timeout: float = 120.0):
        self.path = target.with_name(target.name + ".lock")
        self.timeout = timeout
        self.fd = None

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > 120.0:
                        self.path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.time() - t0 > self.timeout:
                    raise TimeoutError(f"lock {self.path.name} busy")
                time.sleep(0.05)

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def read_json_retry(path: Path, tries: int = 40):
    """Windows: a file being replaced by another process can raise PermissionError."""
    for i in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    return json.loads(path.read_text(encoding="utf-8"))


def _replace_retry(src: Path, dst: Path, tries: int = 60) -> None:
    """Windows: os.replace fails while another process holds the target open."""
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    src.replace(dst)


def _write_if_better(target, n, arr, res, method, author, force_overwrite, source=None):
    incumbent_L = baseline_L(n)
    if target.exists() and not force_overwrite:
        try:
            old = read_json_retry(target)
            incumbent_L = min(incumbent_L, float(old["L"]))
        except Exception as e:
            # Never silently overwrite a file we cannot read: it may hold a better solution.
            return False, incumbent_L, f"Unreadable incumbent {target.name} ({e}); not overwritten"

    if res.L >= incumbent_L - IMPROVEMENT_TOL:
        return False, incumbent_L, f"No strict improvement: {res.L:.10f} >= {incumbent_L:.10f}"

    payload = {
        "n": n,
        "L": float(repr(float(res.L))),
        "score": float(repr(float(res.score))),
        "method": method,
        "author": author,
        **({"source": source} if source else {}),
        "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verified_zero_overlap": True,
        "min_sat_gap": float(f"{res.min_sat_gap:.3e}") if math.isfinite(res.min_sat_gap) else None,
        "squares": [
            [float(repr(float(x))), float(repr(float(y))), float(repr(float(a)))]
            for x, y, a in arr
        ],
    }

    tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _replace_retry(tmp, target)
    return True, res.L, "saved"


def merge_solutions(
    solutions_dir: Path,
    output_dir: Path,
    baseline_csv: Optional[Path] = None,
    virtual_side_eps: float = 1e-9,
    summary_path: Optional[Path] = None,
) -> Tuple[Path, float, dict]:
    """
    Merge all validated `n_XXXX.json` files with baseline/incumbent and emit
    a verified Kaggle submission CSV.
    """
    best: Dict[int, Tuple[float, List[Tuple[float, float, float]], str]] = {}
    for n in range(1, 1001):
        best[n] = (baseline_L(n), make_grid_solution(n), "baseline_grid")

    if baseline_csv is not None and baseline_csv.exists():
        inc = load_incumbent_csv(baseline_csv, virtual_side_eps=virtual_side_eps)
        for n, (L_inc, sq_inc) in inc.items():
            if L_inc < best[n][0] - IMPROVEMENT_TOL:
                best[n] = (L_inc, sq_inc, f"incumbent:{baseline_csv.name}")

    accepted_json = 0
    rejected_json = 0
    if solutions_dir.exists():
        for jf in sorted(solutions_dir.glob("n_*.json")):
            try:
                data = read_json_retry(jf)
                n = int(data["n"])
                if not (1 <= n <= 1000):
                    continue
                sq_raw = data["squares"]
                method = str(data.get("method", jf.stem))
            except Exception as e:
                print(f"[WARN] Failed to parse {jf.name}: {e}", file=sys.stderr)
                rejected_json += 1
                continue

            res = validate_puzzle(
                n=n,
                squares=sq_raw,
                check_canonical_angle=True,
                virtual_side_eps=virtual_side_eps,
                use_shapely_crosscheck=True,
                round_trip_float64=True,
            )
            if not res.valid:
                print(f"[REJECT] {jf.name}: {res.reason}", file=sys.stderr)
                rejected_json += 1
                continue

            if res.L < best[n][0] - IMPROVEMENT_TOL:
                sq_clean = [
                    (float(repr(float(x))), float(repr(float(y))), float(repr(float(a))))
                    for x, y, a in sq_raw
                ]
                best[n] = (res.L, sq_clean, method)
                accepted_json += 1

    # Compute total score & per-lot statistics
    baseline_total = sum(puzzle_score(n, baseline_L(n)) for n in range(1, 1001))
    total_score = sum(puzzle_score(n, best[n][0]) for n in range(1, 1001))
    improved_n = [n for n in range(1, 1001) if best[n][0] < baseline_L(n) - IMPROVEMENT_TOL]

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / f"submission_{ts}_{total_score:.6f}.csv"
    # Written under a temporary name and only renamed once fully validated, so a
    # file carrying a score in its name is always a certified one.
    tmp_csv = output_dir / f".{out_csv.name}.partial"

    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "n", "square_id", "x", "y", "angle"])
        row_id = 0
        for n in range(1, 1001):
            _, sq_list, _ = best[n]
            for sq_id, (x, y, a) in enumerate(sq_list):
                writer.writerow([row_id, n, sq_id, repr(float(x)), repr(float(y)), repr(float(a))])
                row_id += 1
    assert row_id == 500_500, f"Unexpected row count: {row_id}"

    # Final independent verification via validator.py on the written CSV
    print(f"\n[MERGER] Verifying generated submission: {out_csv.name}")
    csv_ok, verified_score, _ = validate_csv_file(
        tmp_csv,
        check_canonical_angle=True,
        virtual_side_eps=virtual_side_eps,
        verbose=True,
    )
    if not csv_ok:
        tmp_csv.unlink(missing_ok=True)
        raise RuntimeError(f"Generated CSV {out_csv.name} failed strict validation (not written)")
    tmp_csv.replace(out_csv)

    # Build per-lot breakdown
    lots = []
    for lot_idx in range(10):
        n_lo = lot_idx * 100 + 1
        n_hi = (lot_idx + 1) * 100
        bl_lot = sum(puzzle_score(n, baseline_L(n)) for n in range(n_lo, n_hi + 1))
        cur_lot = sum(puzzle_score(n, best[n][0]) for n in range(n_lo, n_hi + 1))
        imp_lot = sum(1 for n in range(n_lo, n_hi + 1) if best[n][0] < baseline_L(n) - IMPROVEMENT_TOL)
        lots.append({
            "lot": f"Lot {lot_idx + 1:02d}",
            "range": f"n={n_lo}..{n_hi}",
            "baseline_score": round(bl_lot, 6),
            "current_score": round(cur_lot, 6),
            "gain": round(bl_lot - cur_lot, 6),
            "improved_count": imp_lot,
        })

    top15_ns = [2, 5, 10, 6, 17, 11, 18, 26, 3, 12, 27, 37, 19, 38, 7]
    top15 = []
    for n in top15_ns:
        bl = baseline_L(n)
        cur_L, _, meth = best[n]
        top15.append({
            "n": n,
            "L0": bl,
            "L": round(cur_L, 10),
            "baseline_score": round(puzzle_score(n, bl), 6),
            "score": round(puzzle_score(n, cur_L), 6),
            "gain": round(puzzle_score(n, bl) - puzzle_score(n, cur_L), 6),
            "method": meth,
        })

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "submission_file": out_csv.name,
        # Local strict validation only; the Kaggle score is known only after a real submission.
        "verified_local_strict": True,
        "baseline_score": round(baseline_total, 6),
        "global_score": round(verified_score, 6),
        "total_gain": round(baseline_total - verified_score, 6),
        "improved_puzzles": len(improved_n),
        "accepted_json": accepted_json,
        "rejected_json": rejected_json,
        "lots": lots,
        "top15_roi": top15,
    }

    if summary_path is not None:
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return out_csv, verified_score, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Monotone Merger for Kaggle Squares in Squares")
    parser.add_argument(
        "--solutions-dir", type=Path, required=True,
        help="Directory containing n_XXXX.json atomic solutions"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory where merged submission CSV will be written"
    )
    parser.add_argument(
        "--incumbent", type=Path, default=None,
        help="Optional incumbent submission CSV or ZIP"
    )
    parser.add_argument(
        "--eps", type=float, default=1e-9,
        help="Strict virtual-side safety margin for rotated solutions (default: 1e-9)"
    )
    parser.add_argument(
        "--summary", type=Path, default=None,
        help="Optional path to write JSON merge summary"
    )
    args = parser.parse_args()

    out_csv, score, summary = merge_solutions(
        solutions_dir=args.solutions_dir,
        output_dir=args.output_dir,
        baseline_csv=args.incumbent,
        virtual_side_eps=args.eps,
        summary_path=args.summary,
    )
    print(f"\n[DONE] Merged submission: {out_csv} | Certified Score: {score:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

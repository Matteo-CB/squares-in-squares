#!/usr/bin/env python3
"""
import_references.py — Reference / public-submission import with strict certification

Sources supported (each one optional):
  1. Erich Friedman & David Ellsworth catalog (github.com/evand/square-packing),
     JSON files with angles in degrees            -> --evand-dir
  2. Any public submission CSV (.csv or .csv.gz) in Kaggle format
     (e.g. GeiserX/squares-in-squares, public Kaggle notebook outputs)
                                                   -> --csv PATH --source "..." [--method NAME]
     (--geiserx-csv-gz is kept as an alias)

Every imported layout is canonicalized, given the team's strict 2e-9 safety
expansion (5e-9 fallback), certified with validator.py and saved monotonically
(L_new < L_old - 1e-9) into solutions/n_XXXX.json. The origin of every
imported layout is recorded in the JSON "source" field (attribution).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from analytical_generators import propagate_closures_on_dir
from merger import TEAM_AUTHOR, read_json_retry, save_atomic_json
from validator import baseline_L, puzzle_score

EVAND_SOURCE = "evand/square-packing (Erich Friedman & David Ellsworth catalog)"
GEISERX_SOURCE = "GeiserX/squares-in-squares (Sergio Fernandez Rubio, CC BY 4.0)"


def _save_with_fallback(solutions_dir: Path, n: int, arr: np.ndarray, method: str,
                        source: Optional[str]) -> Tuple[bool, str]:
    """Keep the exact coordinates when they pass strict validation; otherwise apply
    the smallest safety dilation (2e-9, then 5e-9) that makes them pass."""
    msg = ""
    for scale in (0.0, 2e-9, 5e-9):
        ok, _, msg = save_atomic_json(solutions_dir, n=n, squares=arr, method=method,
                                      author=TEAM_AUTHOR, safety_scale=scale, source=source)
        if ok or "Rejected" not in msg:
            return ok, msg
    return False, msg


def import_evand_dir(evand_p_dir: Path, solutions_dir: Path) -> Tuple[int, int]:
    saved = 0
    rejected = 0
    files = sorted(evand_p_dir.glob("*.json"))
    print(f"[EVAND] Scanning {len(files)} reference files in {evand_p_dir}...", flush=True)
    for jf in files:
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            n = int(d["n"])
            if not (1 <= n <= 1000):
                continue
            sq_raw = d["squares"]
            if len(sq_raw) != n:
                continue
            # evand/square-packing stores angles in DEGREES -> convert to radians
            arr = np.asarray(sq_raw, dtype=np.float64)
            arr[:, 2] = np.deg2rad(arr[:, 2])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            rejected += 1
            print(f"  [SKIP {jf.name}] {e}", file=sys.stderr, flush=True)
            continue
        ok, msg = _save_with_fallback(solutions_dir, n, arr, f"catalog_{jf.stem}", EVAND_SOURCE)
        if ok:
            saved += 1
        elif "Rejected" in msg:
            rejected += 1
    print(f"[EVAND DONE] Improved/Saved: {saved}, Rejected: {rejected}", flush=True)
    return saved, rejected


def read_submission_csv(path: Path) -> Dict[int, List[Tuple[int, float, float, float]]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    by_n: Dict[int, List[Tuple[int, float, float, float]]] = {}
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError(f"Unexpected header in {path}: {header}")
        for row in reader:
            n_val = int(row[1])
            by_n.setdefault(n_val, []).append((int(row[2]), float(row[3]), float(row[4]), float(row[5])))
    return by_n


def raw_side(arr: np.ndarray) -> float:
    """Bounding-square side of the raw layout (no validation, float64)."""
    c, s = np.abs(np.cos(arr[:, 2])), np.abs(np.sin(arr[:, 2]))
    h = 0.5 * (c + s)
    return float(max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(),
                     (arr[:, 1] + h).max() - (arr[:, 1] - h).min()))


def current_best_L(solutions_dir: Path, n: int) -> float:
    jf = solutions_dir / f"n_{n:04d}.json"
    best = float(baseline_L(n))
    if jf.exists():
        try:
            best = min(best, float(read_json_retry(jf)["L"]))
        except (OSError, ValueError, KeyError):
            pass
    return best


def import_submission_csv(csv_path: Path, solutions_dir: Path, method: str,
                          source: str) -> Tuple[int, int]:
    print(f"[CSV] Loading {csv_path} (source: {source})...", flush=True)
    by_n = read_submission_csv(csv_path)
    saved = 0
    rejected = 0
    skipped = 0
    for n in range(1, 1001):
        items = by_n.get(n)
        if not items or len(items) != n:
            continue
        items.sort(key=lambda t: t[0])
        arr = np.asarray([(x, y, a) for _, x, y, a in items], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            rejected += 1
            continue
        # Cheap pre-filter: strict validation is only worth running when the raw
        # side already beats the stored solution (dilation can only increase L).
        # 1e-7: skip undilated twins of our own (2e-9 dilated) solutions
        if raw_side(arr) >= current_best_L(solutions_dir, n) - 1e-7:
            skipped += 1
            continue
        ok, msg = _save_with_fallback(solutions_dir, n, arr, method, source)
        if ok:
            saved += 1
        elif "Rejected" in msg:
            rejected += 1
            print(f"  [REJECT n={n}] {msg}", file=sys.stderr, flush=True)
    print(f"[CSV DONE] Improved/Saved: {saved}, Rejected: {rejected}, "
          f"Not better (skipped): {skipped}", flush=True)
    return saved, rejected


def compute_dir_score(solutions_dir: Path) -> Tuple[float, int]:
    total = 0.0
    imp = 0
    for n in range(1, 1001):
        bl = baseline_L(n)
        jf = solutions_dir / f"n_{n:04d}.json"
        if jf.exists():
            L = float(json.loads(jf.read_text(encoding="utf-8"))["L"])
            if L < bl - 1e-9:
                imp += 1
        else:
            L = bl
        total += puzzle_score(n, L)
    return total, imp


def main() -> int:
    parser = argparse.ArgumentParser(description="Import and strictly certify reference / public packings")
    parser.add_argument("--evand-dir", type=Path, default=None)
    parser.add_argument("--csv", "--geiserx-csv-gz", dest="csv", type=Path, default=None,
                        help="Kaggle-format submission (.csv or .csv.gz)")
    parser.add_argument("--source", type=str, default=None,
                        help="Attribution stored in each JSON (default: GeiserX for .csv.gz)")
    parser.add_argument("--method", type=str, default=None, help="Method label stored in each JSON")
    parser.add_argument("--solutions-dir", type=Path, required=True)
    parser.add_argument("--no-closures", action="store_true")
    args = parser.parse_args()
    if args.evand_dir is None and args.csv is None:
        parser.error("give at least one of --evand-dir / --csv")

    sc0, imp0 = compute_dir_score(args.solutions_dir)
    print(f"[START] Score = {sc0:.6f} ({imp0}/1000 improved)", flush=True)

    if args.evand_dir is not None:
        import_evand_dir(args.evand_dir, args.solutions_dir)
        sc1, imp1 = compute_dir_score(args.solutions_dir)
        print(f"[AFTER EVAND] Score = {sc1:.6f} ({imp1}/1000 improved)", flush=True)

    if args.csv is not None:
        is_geiserx = args.csv.name.endswith(".gz") and args.source is None
        source = GEISERX_SOURCE if is_geiserx else (args.source or args.csv.name)
        method = args.method or ("geiserx_import" if is_geiserx else f"import_{args.csv.stem}")
        import_submission_csv(args.csv, args.solutions_dir, method, source)
        sc2, imp2 = compute_dir_score(args.solutions_dir)
        print(f"[AFTER CSV] Score = {sc2:.6f} ({imp2}/1000 improved)", flush=True)

    if not args.no_closures:
        casc = propagate_closures_on_dir(args.solutions_dir)
        sc3, imp3 = compute_dir_score(args.solutions_dir)
        print(f"[AFTER CLOSURES (+{casc})] Score = {sc3:.6f} ({imp3}/1000 improved)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

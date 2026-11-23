#!/usr/bin/env python3
"""
csv_to_solutions.py — Rebuild atomic solutions/n_XXXX.json from a certified submission CSV

Used to restore the per-puzzle JSON store from a merged submission (for example
when only the CSV was synchronised). Coordinates are kept as-is (no safety
dilation) whenever they pass the strict team validation; otherwise the standard
2e-9 dilation is applied. Only puzzles that beat the baseline grid are written.

    python src/csv_to_solutions.py submissions/submission_X.csv --solutions-dir solutions \
        [--methods-from "G:/Mon Drive/.../04_Submissions_Et_Solutions_Par_N"]

--methods-from: optional folder of older n_XXXX.json files; when an older file has
the same L (within 1e-9) its "method" label is reused, otherwise the method is
"restored_from_<csv stem>".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from import_references import read_submission_csv
from merger import TEAM_AUTHOR, save_atomic_json
from validator import baseline_L


def old_method(folder: Path | None, n: int, L: float) -> str | None:
    if folder is None:
        return None
    f = folder / f"n_{n:04d}.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        if abs(float(d["L"]) - L) <= 1e-9:
            return str(d.get("method")) or None
    except (OSError, ValueError, KeyError):
        return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--solutions-dir", type=Path, required=True)
    ap.add_argument("--methods-from", type=Path, default=None)
    args = ap.parse_args()

    by_n = read_submission_csv(args.csv)
    written = kept = dilated = failed = 0
    for n in range(1, 1001):
        items = by_n.get(n)
        if not items or len(items) != n:
            print(f"[MISSING] n={n}", file=sys.stderr)
            continue
        items.sort(key=lambda t: t[0])
        arr = np.asarray([(x, y, a) for _, x, y, a in items], dtype=np.float64)
        c, s =np.abs(np.cos(arr[:, 2])), np.abs(np.sin(arr[:, 2]))
        h = 0.5 * (c + s)
        corners_L = max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(),
                        (arr[:, 1] + h).max() - (arr[:, 1] - h).min())
        if corners_L >= baseline_L(n) - 1e-9:
            continue  # grid-equivalent: nothing to store
        method = old_method(args.methods_from, n, corners_L) or f"restored_from_{args.csv.stem}"
        ok, L, msg = save_atomic_json(args.solutions_dir, n, arr, method, TEAM_AUTHOR, safety_scale=0.0)
        if not ok and "Rejected" in msg:
            ok, L, msg = save_atomic_json(args.solutions_dir, n, arr, method, TEAM_AUTHOR, safety_scale=2e-9)
            dilated += ok
        if ok:
            written += 1
        elif "No strict improvement" in msg:
            kept += 1
        else:
            failed += 1
            print(f"[FAIL] n={n}: {msg}", file=sys.stderr)
    print(f"[DONE] written={written} (dilated 2e-9: {dilated}) kept_existing={kept} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

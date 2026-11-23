#!/usr/bin/env python3
"""
import_raw_outputs.py — Import every submission-format CSV already downloaded under data/raw/

Folder layout produced by fetch_public_notebooks.py: data/raw/<owner>__<slug>/...csv
Each puzzle goes through import_references.import_submission_csv (pre-filter on L,
strict validation, strict-improvement-only save, attribution in "source").

    python src/import_raw_outputs.py --solutions-dir solutions [--raw-dir data/raw]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analytical_generators import propagate_closures_on_dir
from fetch_public_notebooks import find_submission_csvs
from import_references import compute_dir_score, import_submission_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--no-closures", action="store_true")
    args = ap.parse_args()

    sc0, imp0 = compute_dir_score(args.solutions_dir)
    print(f"[START] Score = {sc0:.6f} ({imp0}/1000 improved)", flush=True)
    for folder in sorted(p for p in args.raw_dir.iterdir() if p.is_dir()):
        slug = folder.name.replace("__", "/", 1)
        for csv_path in find_submission_csvs(folder):
            import_submission_csv(csv_path, args.solutions_dir,
                                  method=f"kaggle_public:{slug}",
                                  source=f"Kaggle public notebook {slug} ({csv_path.name})")
            sc, imp = compute_dir_score(args.solutions_dir)
            print(f"[AFTER {slug}/{csv_path.name}] Score = {sc:.6f} ({imp}/1000 improved)", flush=True)
    if not args.no_closures:
        casc = propagate_closures_on_dir(args.solutions_dir)
        sc, imp = compute_dir_score(args.solutions_dir)
        print(f"[AFTER CLOSURES (+{casc})] Score = {sc:.6f} ({imp}/1000 improved)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

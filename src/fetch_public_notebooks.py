#!/usr/bin/env python3
"""
fetch_public_notebooks.py — Pull public Kaggle notebook outputs and import them per puzzle

Public notebooks are shared with all participants (allowed by the competition
rules: "share code ... made available to all Participants"). Their output CSVs
are downloaded with the official Kaggle CLI, then imported puzzle by puzzle
through import_references.import_submission_csv, i.e. strict validation and
strict-improvement-only saving into solutions/. The notebook slug is stored in
each JSON "source" field.

Prerequisites: `pip install kaggle` and an API token in %USERPROFILE%/.kaggle/kaggle.json
(created by the account owner on kaggle.com > Settings > API).

    python src/fetch_public_notebooks.py --solutions-dir solutions \
        asteriospanoras/squares-in-squares-live-frontier-atlas \
        goodpjw2008/squares-in-squares-hopper-records-lb-22-09255
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

from import_references import compute_dir_score, import_submission_csv

RAW_DIR = Path("data/raw")


def download_output(slug: str) -> Path:
    dest = RAW_DIR / slug.replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise SystemExit("kaggle CLI not found: pip install kaggle (and add kaggle.json)")
    proc = subprocess.run([kaggle, "kernels", "output", slug, "-p", str(dest)],
                          capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle kernels output {slug} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return dest


def find_submission_csvs(folder: Path) -> list[Path]:
    out = []
    for p in sorted(folder.rglob("*.csv")) + sorted(folder.rglob("*.csv.gz")):
        try:
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8") as f:
                if f.readline().strip() == "id,n,square_id,x,y,angle":
                    out.append(p)
        except (OSError, UnicodeDecodeError):
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Download public notebook outputs and import them strictly")
    ap.add_argument("slugs", nargs="+", help="owner/notebook-slug")
    ap.add_argument("--solutions-dir", type=Path, required=True)
    args = ap.parse_args()

    sc0, imp0 = compute_dir_score(args.solutions_dir)
    print(f"[START] Score = {sc0:.6f} ({imp0}/1000 improved)")
    for slug in args.slugs:
        try:
            folder = download_output(slug)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"[SKIP] {slug}: {e}", file=sys.stderr)
            continue
        csvs = find_submission_csvs(folder)
        if not csvs:
            print(f"[SKIP] {slug}: no submission-format CSV in output", file=sys.stderr)
            continue
        for csv_path in csvs:
            import_submission_csv(csv_path, args.solutions_dir,
                                  method=f"kaggle_public:{slug}",
                                  source=f"Kaggle public notebook {slug} ({csv_path.name})")
        sc, imp = compute_dir_score(args.solutions_dir)
        print(f"[AFTER {slug}] Score = {sc:.6f} ({imp}/1000 improved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

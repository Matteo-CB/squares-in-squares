#!/usr/bin/env python3
"""Print detailed lot-by-lot and Top-15 ROI report from merger summary JSON."""
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"Submission : {summary['submission_file']}")
print(f"Verified   : {summary.get('verified_local_strict', summary.get('verified_kaggle'))} (local strict validation)")
print(f"Baseline   : {summary['baseline_score']:.6f}")
print(f"Global     : {summary['global_score']:.6f}")
print(f"Total Gain : {summary['total_gain']:+.6f} ({100.0 * summary['total_gain'] / summary['baseline_score']:.2f}%)")
print(f"Improved   : {summary['improved_puzzles']}/1000 puzzles")
print("\n=== Per-Lot Breakdown ===")
print(f"{'Lot':<8} {'Range':<12} {'Baseline':>10} {'Current':>10} {'Gain':>10} {'Improved':>10}")
for lot in summary["lots"]:
    print(
        f"{lot['lot']:<8} {lot['range']:<12} {lot['baseline_score']:>10.6f} "
        f"{lot['current_score']:>10.6f} {lot['gain']:>+10.6f} {lot['improved_count']:>7d}/100"
    )
print("\n=== Top 15 ROI ===")
print(f"{'n':>4} {'L0':>5} {'L_best':>12} {'Score0':>10} {'Score':>10} {'Gain':>10}  Method")
for row in summary["top15_roi"]:
    print(
        f"{row['n']:>4d} {row['L0']:>5.1f} {row['L']:>12.8f} "
        f"{row['baseline_score']:>10.6f} {row['score']:>10.6f} {row['gain']:>+10.6f}  {row['method']}"
    )

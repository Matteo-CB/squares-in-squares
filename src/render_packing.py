#!/usr/bin/env python3
"""
render_packing.py — Draw one or several solutions/n_XXXX.json side by side (PNG)

Axis-aligned squares are grey, tilted squares are coloured by angle, so the
tilted strips and their end-caps stand out.

    python src/render_packing.py 901 914 930 --solutions-dir solutions -o build/render.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


def corners(x: float, y: float, a: float):
    c, s = math.cos(a), math.sin(a)
    return [(x + 0.5 * (dx * c - dy * s), y + 0.5 * (dx * s + dy * c))
            for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("ns", nargs="+", type=int)
    ap.add_argument("--solutions-dir", type=Path, default=Path("solutions"))
    ap.add_argument("-o", "--output", type=Path, default=Path("build/render.png"))
    ap.add_argument("--size", type=float, default=7.0, help="inches per panel")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, len(args.ns), figsize=(args.size * len(args.ns), args.size), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for ax, n in zip(axes[0], args.ns):
        d = json.loads((args.solutions_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
        tilted = 0
        for x, y, a in d["squares"]:
            a_mod = a % (math.pi / 2)
            is_tilted = 1e-6 < a_mod < math.pi / 2 - 1e-6
            tilted += is_tilted
            color = cmap(a_mod / (math.pi / 2)) if is_tilted else "#d0d0d0"
            ax.add_patch(Polygon(corners(x, y, a), closed=True, fc=color, ec="black", lw=0.3))
        L = d["L"]
        ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color="red", lw=0.8)
        ax.set_xlim(-0.5, L + 0.5)
        ax.set_ylim(-0.5, L + 0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        k = math.isqrt(n)
        ax.set_title(f"n={n}  k={k} j={n - k * k}  L={L:.6f}\n{tilted} inclines | {d['method'][:40]}", fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=110)
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

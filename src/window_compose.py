#!/usr/bin/env python3
"""
window_compose.py — Rectangle-window composition over the whole solution library

Idea (published by a competitor in his research notes, CC BY 4.0, Sergio Fernandez
Rubio "GeiserX", avenue "forensics"): every packing is a library of dense corners.
For a donor packing, one of its 8 symmetries, and integers w, h, e, let F(w, h, e) be
the smallest F such that the (w + F) x (h + F) box at the donor's corner holds
w*h + e whole squares. For n = m^2 + k, put a window (wA, hA, eA) in the top-left
corner and a window (m - wA, m - hA, k - eA) in the bottom-right corner of a square
of side m + max(FA, FB), and fill the two remaining rectangles with upright grids:
the count is exactly n. The two windows can only meet in the central F x F cell; a
composition without collision is a valid packing, one with a small collision is
handed to super_optimizer mode "repair" (relaxation at fixed sides, then squeeze).
Single windows (wA = m or hA = m, the rest grid) and whole-donor sub-squares are
special cases, so this generalises the deep strip cut.

    python src/window_compose.py --workers 12              # build table, compose, certify
    python src/window_compose.py --only 491,545 --dry-run  # inspect candidates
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

WMAX = 32          # window sizes 1..WMAX (m <= 31 for n <= 1000)
EMAX = 64          # extra squares e = 1..EMAX (k <= 2m <= 62)
FCAP = 1.0         # only F < 1 is useful (the target fraction f is < 1)
TOPK = 3           # best donors kept per (w, h, e)
NKIND = 5          # crop kinds, see donor_table
INF = np.inf


# ----------------------------------------------------------------------------- geometry
def half_ext(a: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def sym_apply(sq: np.ndarray, L: float, s: int) -> np.ndarray:
    """One of the 8 symmetries of the square [0, L]^2 (s bit 0: mirror x, bit 1:
    mirror y, bit 2: swap axes), applied to centres and angles."""
    x, y, a = sq[:, 0].copy(), sq[:, 1].copy(), sq[:, 2].copy()
    if s & 4:
        x, y = y, x
        a = math.pi / 2 - a
    if s & 1:
        x = L - x
        a = -a
    if s & 2:
        y = L - y
        a = -a
    return np.stack([x, y, a], axis=1)


def normalized(sq: np.ndarray) -> tuple[np.ndarray, float]:
    sq = sq.copy()
    h = half_ext(sq[:, 2])
    sq[:, 0] -= (sq[:, 0] - h).min()
    sq[:, 1] -= (sq[:, 1] - h).min()
    L = float(max((sq[:, 0] + h).max(), (sq[:, 1] + h).max()))
    return sq, L


def sat_overlap(A: np.ndarray, B: np.ndarray) -> float:
    """Most negative separating-axis gap between any square of A and any of B (0 if none)."""
    worst = 0.0
    for x, y, a in A:
        near = (np.abs(B[:, 0] - x) < 1.5) & (np.abs(B[:, 1] - y) < 1.5)
        if not near.any():
            continue
        ci, si = math.cos(a), math.sin(a)
        X, Y, T = B[near, 0], B[near, 1], B[near, 2]
        cj, sj = np.cos(T), np.sin(T)
        dx, dy = X - x, Y - y
        dot_c = ci * cj + si * sj
        dot_s = -si * cj + ci * sj
        ext = 0.5 * (1.0 + np.abs(dot_c) + np.abs(dot_s))
        g = np.abs(dx * ci + dy * si) - ext
        g = np.maximum(g, np.abs(-dx * si + dy * ci) - ext)
        g = np.maximum(g, np.abs(dx * cj + dy * sj) - ext)
        g = np.maximum(g, np.abs(-dx * sj + dy * cj) - ext)
        worst = min(worst, float(g.min()))
    return worst


# ----------------------------------------------------------------------------- table
def donor_table(job):
    """F(w, h, e) of one donor, minimum over its 8 symmetries, for NKIND kinds of crop
    (bounding-box tests; a square excluded by its kind cannot be counted):
      0 any    every square inside the (w+F) x (h+F) corner box counts
      1 far    stays out of the far cell [w, w+F] x [h, h+F] (window_compose pairs)
      2 R      no square beyond x = w reaches below y = 1 (lower-right tip free)
      3 T      no square beyond y = h reaches left of x = 1 (upper-left tip free)
      4 RT     both tips free (fault_dp chains: touching gadgets need R on the left
               one or T on the right one)
    Returns arrays (NKIND, WMAX+1, WMAX+1, EMAX+1) of F and of the symmetry index."""
    n, sq = job
    sq, L = normalized(sq)
    F = np.full((NKIND, WMAX + 1, WMAX + 1, EMAX + 1), INF)
    S = np.zeros((NKIND, WMAX + 1, WMAX + 1, EMAX + 1), dtype=np.int8)
    he = half_ext(sq[:, 2])
    lim = min(WMAX, int(math.floor(L + 1e-9)))
    H = np.arange(1, lim + 1)
    E = np.arange(1, EMAX + 1)
    for s in range(8):
        t = sym_apply(sq, L, s)
        xm, ym = t[:, 0] + he, t[:, 1] + he
        xlo, ylo = t[:, 0] - he, t[:, 1] - he
        for w in range(1, lim + 1):
            ax = xm - w
            sel = ax < FCAP
            if sel.sum() <= w:
                continue
            axs, yms = ax[sel], ym[sel]
            ay = yms[None, :] - H[:, None]
            Fany = np.maximum(axs[None, :], ay)
            r_bad = ((axs > 0.0) & (ylo[sel] < 1.0))[None, :]
            t_bad = (ay > 0.0) & (xlo[sel] < 1.0)[None, :]
            kinds = ((0, Fany),
                     (1, np.where((axs[None, :] <= 0.0) | (ay <= 0.0), Fany, INF)),
                     (2, np.where(r_bad, INF, Fany)),
                     (3, np.where(t_bad, INF, Fany)),
                     (4, np.where(r_bad | t_bad, INF, Fany)))
            for kind, Fm in kinds:
                Fm = np.sort(Fm, axis=1)
                idx = w * H[:, None] + E[None, :] - 1                  # (nh, EMAX)
                ok = idx < Fm.shape[1]
                vals = np.take_along_axis(Fm, np.minimum(idx, Fm.shape[1] - 1), axis=1)
                vals = np.where(ok & (vals < FCAP), vals, INF)
                cur = F[kind, w, 1:lim + 1, 1:]
                better = vals < cur
                if better.any():
                    F[kind, w, 1:lim + 1, 1:] = np.where(better, vals, cur)
                    S[kind, w, 1:lim + 1, 1:] = np.where(better, s, S[kind, w, 1:lim + 1, 1:])
    return n, F, S


def build_table(lib: dict, workers: int):
    """Per kind (any / clean) and key (w, h, e): the TOPK best (F, donor, symmetry),
    sorted by F."""
    shape = (NKIND, TOPK, WMAX + 1, WMAX + 1, EMAX + 1)
    TF = np.full(shape, INF)
    TD = np.zeros(shape, dtype=np.int16)
    TS = np.zeros(shape, dtype=np.int8)
    jobs = [(n, sq) for n, (sq, _) in lib.items() if n >= 2]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for n, F, S in ex.map(donor_table, jobs, chunksize=4):
            D = np.full(F.shape, n, dtype=np.int16)
            for k in range(TOPK):                     # bubble insertion into the sorted top-K
                better = F < TF[:, k]
                if not better.any():
                    break
                oF, oD, oS = TF[:, k].copy(), TD[:, k].copy(), TS[:, k].copy()
                TF[:, k] = np.where(better, F, oF)
                TD[:, k] = np.where(better, D, oD)
                TS[:, k] = np.where(better, S, oS)
                F = np.where(better, oF, F)
                D = np.where(better, oD, D)
                S = np.where(better, oS, S)
    return TF, TD, TS


# ----------------------------------------------------------------------------- compose
def window_squares(lib: dict, d: int, s: int, w: int, h: int, e: int, kind: int) -> tuple[np.ndarray, float]:
    sq, L = lib[d]
    t = sym_apply(sq, L, s)
    he = half_ext(t[:, 2])
    ax, ay = t[:, 0] + he - w, t[:, 1] + he - h
    Fi = np.maximum(ax, ay)
    r_bad = (ax > 0.0) & (t[:, 1] - he < 1.0)
    t_bad = (ay > 0.0) & (t[:, 0] - he < 1.0)
    if kind == 1:
        Fi = np.where((ax <= 0.0) | (ay <= 0.0), Fi, INF)
    elif kind == 2:
        Fi = np.where(r_bad, INF, Fi)
    elif kind == 3:
        Fi = np.where(t_bad, INF, Fi)
    elif kind == 4:
        Fi = np.where(r_bad | t_bad, INF, Fi)
    order = np.argsort(Fi)[: w * h + e]
    return t[order], float(Fi[order].max())


def grid_block(w: int, h: int) -> np.ndarray:
    return np.array([[0.5 + i, 0.5 + j, 0.0] for i in range(w) for j in range(h)], dtype=np.float64).reshape(-1, 3)


def compose(lib, n, spec, TD, TS):
    """Build the layout of one composition spec = (F, m, k, wA, hA, eA, kA, cA, kB, cB):
    window A (kind kA, donor rank cA) at the top-left corner, window B at the
    bottom-right corner, upright grids in the two other rectangles."""
    _, m, k, wA, hA, eA, kA, cA, kB, cB = spec
    wB, hB, eB = m - wA, m - hA, k - eA
    FA = FB = 0.0
    if eA > 0:
        A, FA = window_squares(lib, int(TD[kA, cA, wA, hA, eA]), int(TS[kA, cA, wA, hA, eA]), wA, hA, eA, kA)
    else:
        A = grid_block(wA, hA)
    if eB > 0:
        B, FB = window_squares(lib, int(TD[kB, cB, wB, hB, eB]), int(TS[kB, cB, wB, hB, eB]), wB, hB, eB, kB)
    else:
        B = grid_block(wB, hB)
    F = max(FA, FB)
    L = m + F
    if len(A):                                   # A at the top-left corner (mirror y)
        A = np.stack([A[:, 0], L - A[:, 1], -A[:, 2]], axis=1)
    if len(B):                                   # B at the bottom-right corner (mirror x)
        B = np.stack([L - B[:, 0], B[:, 1], -B[:, 2]], axis=1)
    tr = grid_block(wB, hA)
    tr[:, 0] += wA + F
    tr[:, 1] += m - hA + F
    bl = grid_block(wA, hB)
    out = np.vstack([A, B, tr, bl])
    assert len(out) == n, (len(out), n)
    coll = sat_overlap(A, B) if len(A) and len(B) else 0.0
    return out, L, coll


def candidates(n: int, L_n: float, TF, top: int, slack: float):
    """Best compositions for n with F below the current fraction + slack. Pairs with at
    least one clean window (or a pure grid side) cannot collide and come first at equal F."""
    m = int(math.floor(L_n + 1e-12))
    k = n - m * m
    if k < 1 or k > 2 * m or m > WMAX:
        return []
    f_n = L_n - m
    wA = np.arange(0, m + 1)[:, None, None]
    hA = np.arange(0, m + 1)[None, :, None]
    eA = np.arange(0, k + 1)[None, None, :]
    wB, hB, eB = m - wA, m - hA, k - eA

    def look(T, w, h, e):
        v = T[np.clip(w, 0, WMAX), np.clip(h, 0, WMAX), np.clip(e, 0, EMAX)]
        v = np.where(e == 0, 0.0, v)                                   # pure grid
        v = np.where(((w == 0) | (h == 0)) & (e > 0), INF, v)
        v = np.where((w > WMAX) | (h > WMAX) | (e > EMAX), INF, v)
        return v

    res = []
    for kA, kB in ((1, 0), (0, 1), (1, 1), (0, 0)):
        for cA in range(TOPK):
            for cB in range(TOPK):
                if cA and cB:
                    continue
                FA = look(TF[kA, cA], wA, hA, eA)
                FB = look(TF[kB, cB], wB, hB, eB)
                Fc = np.maximum(FA, FB)
                Fc = np.where((eA == 0) & (eB == 0), INF, Fc)
                for a, b, c in np.argwhere(Fc < f_n + slack):
                    safe = kA == 1 or kB == 1 or c == 0 or c == k
                    res.append((float(Fc[a, b, c]), m, k, int(a), int(b), int(c), kA, cA, kB, cB, safe))
    res.sort(key=lambda t: (t[0], not t[10]))
    seen, out = set(), []
    for r in res:
        key = (round(r[0], 9), r[3], r[4], r[5])
        if key in seen:
            continue
        seen.add(key)
        out.append(r[:10])
        if len(out) >= top:
            break
    return out


def run_repair(opt: Path, n: int, L_bar: float, arr: np.ndarray, seconds: float):
    from goal_campaign import write_state_file
    with tempfile.TemporaryDirectory() as td:
        fi, fo = Path(td) / "i.txt", Path(td) / "o.txt"
        write_state_file(fi, arr)
        try:
            subprocess.run([str(opt), "repair", str(n), f"{L_bar:.15f}", str(fi), str(fo), "1", f"{seconds:.1f}"],
                           capture_output=True, text=True, timeout=seconds * 3 + 120)
        except subprocess.TimeoutExpired:
            return None
        if not fo.exists():
            return None
        lines = fo.read_text(encoding="utf-8").strip().splitlines()
        return np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)


def main() -> int:
    from goal_campaign import load_squares
    from merger import save_atomic_json
    from public_watch import stored_L
    from validator import puzzle_score
    from analytical_generators import propagate_closures_on_dir

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if sys.platform == "win32" else "super_optimizer"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top", type=int, default=6, help="compositions tried per n")
    ap.add_argument("--slack", type=float, default=0.004, help="also try compositions up to this much above f")
    ap.add_argument("--repair-time", type=float, default=20.0)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lib = {}
    for n in range(1, 1001):
        if (args.solutions_dir / f"n_{n:04d}.json").exists():
            lib[n] = normalized(load_squares(args.solutions_dir, n))
    TF, TD, TS = build_table(lib, args.workers)
    print(f"[TABLE] {len(lib)} donneurs, {np.isfinite(TF[0, 0]).sum()} cles (w,h,e), "
          f"{np.isfinite(TF[1, 0]).sum()} propres, en {time.time() - t0:.0f} s", flush=True)
    targets = [int(v) for v in args.only.split(",")] if args.only else list(range(2, 1001))

    def work(n):
        best_msg = None
        for spec in candidates(n, L_now[n], TF, args.top, args.slack):
            F, m, k, wA, hA, eA, kA, cA, kB, cB = spec
            arr, L, coll = compose(lib, n, spec, TD, TS)
            dA = int(TD[kA, cA, wA, hA, eA]) if eA else 0
            dB = int(TD[kB, cB, m - wA, m - hA, k - eA]) if k - eA else 0
            tag = (f"m={m} k={k} A=({wA},{hA},{eA}){'c' if kA else ''} from n={dA} "
                   f"B=({m - wA},{m - hA},{k - eA}){'c' if kB else ''} from n={dB}")
            if args.dry_run:
                print(f"  n={n} F={F:.6f} (f={L_now[n] - m:.6f}) L={L:.6f} collision={coll:.2e} {tag}", flush=True)
                continue
            src = f"own solutions, window composition {tag}"
            if coll >= -1e-12 and L < L_now[n] - 1e-9:
                for scale in (2e-9, 5e-9):          # never 0: compositions hold exact contacts
                    ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method="window_compose",
                                                     safety_scale=scale, source=src)
                    if ok:
                        return n, newL, "direct " + tag
                    if "Rejected" not in msg:
                        break
            if coll > -0.03:
                out = run_repair(args.opt_bin, n, L_now[n], arr, args.repair_time)
                if out is not None and len(out) == n:
                    for scale in (2e-9, 5e-9):
                        ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method="window_compose_repair",
                                                         safety_scale=scale, source=src + " (relaxed)")
                        if ok:
                            return n, newL, "repaired " + tag
        return n, None, best_msg

    gain, wins = 0.0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, newL, how in ex.map(work, targets):
            if newL is not None and newL < L_now[n] - 1e-9:
                g = puzzle_score(n, L_now[n]) - puzzle_score(n, newL)
                gain += g
                wins += 1
                print(f"[WIN ] n={n:4d} L {L_now[n]:.9f} -> {newL:.9f} (+{g:.7f}) {how}", flush=True)
    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] fermetures: +{c}", flush=True)
    print(f"[DONE] {wins} puzzles ameliores, gain direct +{gain:.7f} en {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
fault_dp.py — Fault-line gadget chains built from the whole solution library

Construction (idea of Chris Deotte, implemented publicly by Alex Chilton as fault_dp.py
and documented in the public research archive of the competition, CC0): for
n = K^2 + D and side K + f, an upright lattice A fills the lower-left part of the box,
a second upright lattice B shifted by (f, f) fills the upper-right part, and the
staircase fault between them is filled by a chain of gadgets running from the
top-left wall to the bottom-right wall. A gadget (w, h, e) is a crop of any packing of
the library (8 symmetries) holding w*h + e squares in the (w + F) x (h + F) box at the
packing's corner (window_compose.donor_table); it replaces a w x h block of lattice
cells, so the count is K^2 + sum(e) and the side is K + max F.

Consecutive gadgets either touch at a corner, which needs the lower-right tip of the
left gadget or the upper-left tip of the right one to be free (crop kinds R / T / RT
of window_compose, so touching chains cannot collide), or are separated by one buffer
column / row of lattice cells, which costs nothing. Chains of 1, 2 and 3 gadgets are
searched exactly (min-max of F; 3-chains through tip-aware pair tables), the best
ones are built and strictly validated; a build that still overlaps a little is relaxed
by super_optimizer mode "repair". Re-running after wins re-crops the new packings
(depth-2 gadgets).

Seed bank (--seed-bank DIR): fresh starts for the campaign. Chains whose side lies
just above the record (up to --slack, default 0.004) and that build without any
collision are written as init files (best 3 per n); relaxing such near-bar fresh
layouts is what pays (a competitor measured compositions 1.6-2.3e-3 above the bar
ending below it after quench), while polishing the jammed records does not.

    python src/fault_dp.py --workers 12
    python src/fault_dp.py --only 371,453,491 --dry-run
    python src/fault_dp.py --seed-bank build/mega/compose_seeds
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from window_compose import (EMAX, INF, WMAX, build_table, normalized, run_repair,  # noqa: E402
                            sat_overlap, window_squares)

# seams between consecutive gadgets: "tR" touching, the left gadget has its lower-right
# tip free; "tT" touching, the right gadget has its upper-left tip free; "col" / "row"
# one buffer column / row of lattice cells (no contact)
SEAMS = ("tR", "tT", "col", "row")


def kind_of(need_r: bool, need_t: bool) -> int:
    """window_compose crop kind: 0 any, 2 R, 3 T, 4 RT."""
    if need_r and need_t:
        return 4
    if need_r:
        return 2
    if need_t:
        return 3
    return 0


# ----------------------------------------------------------------------------- tables
def pair_table(T1: np.ndarray, T2: np.ndarray):
    """P[w, h, e] = min over splits of max(T1[w1, h1, e1], T2[w - w1, h - h1, e - e1])
    for two gadgets side by side (touching geometry), with the argmin of the first."""
    S = WMAX + 1
    P = np.full((S, S, EMAX + 1), INF)
    A = np.zeros((S, S, EMAX + 1, 3), dtype=np.int16)
    for w1, h1, e1 in np.argwhere(np.isfinite(T1)):
        t = T1[w1, h1, e1]
        cand = np.maximum(t, T2[: S - w1, : S - h1, : EMAX + 1 - e1])
        tgt = P[w1:, h1:, e1:]
        better = cand < tgt
        if better.any():
            P[w1:, h1:, e1:] = np.where(better, cand, tgt)
            for c, v in enumerate((w1, h1, e1)):
                A[w1:, h1:, e1:, c] = np.where(better, v, A[w1:, h1:, e1:, c])
    return P, A


def shifted(P: np.ndarray, A: np.ndarray, seam: str):
    """Pair table seen with a buffer seam inside: one more column (col) or row (row)."""
    if seam not in ("col", "row"):
        return P, A
    Q = np.full_like(P, INF)
    B = np.zeros_like(A)
    if seam == "col":
        Q[1:], B[1:] = P[:-1], A[:-1]
    else:
        Q[:, 1:], B[:, 1:] = P[:, :-1], A[:, :-1]
    return Q, B


def look(T, w, h, e):
    ok = (w >= 1) & (h >= 1) & (e >= 1) & (w <= WMAX) & (h <= WMAX) & (e <= EMAX)
    return np.where(ok, T[np.clip(w, 0, WMAX), np.clip(h, 0, WMAX), np.clip(e, 0, EMAX)], INF)


# ----------------------------------------------------------------------------- search
def chains(K: int, D: int, f_lim: float, TK: dict, PT: dict, top: int):
    """Best tip-compatible chains for (K, D) with max F < f_lim:
    list of (F, gadgets[(w, h, e, kind)], seams, edge_cols, edge_rows)."""
    out = []
    w1 = np.arange(1, WMAX + 1)[:, None, None]
    h1 = np.arange(1, WMAX + 1)[None, :, None]
    e1 = np.arange(1, EMAX + 1)[None, None, :]
    for bw in range(2):
        for bh in range(2):
            W0, H0 = K - bw, K - bh
            if 1 <= W0 <= WMAX and 1 <= H0 <= WMAX and D <= EMAX and TK[0][W0, H0, D] < f_lim:
                out.append((float(TK[0][W0, H0, D]), [(W0, H0, D, 0)], [], bw, bh))
            for s1 in SEAMS:
                W = W0 - (s1 == "col")
                H = H0 - (s1 == "row")
                # two gadgets
                k1, k2 = kind_of(s1 == "tR", False), kind_of(False, s1 == "tT")
                F2 = np.maximum(look(TK[k1], w1, h1, e1), look(TK[k2], W - w1, H - h1, D - e1))
                for a, b, c in np.argwhere(F2 < f_lim):
                    g1 = (int(a) + 1, int(b) + 1, int(c) + 1)
                    out.append((float(F2[a, b, c]), [g1 + (k1,), (W - g1[0], H - g1[1], D - g1[2], k2)],
                                [s1], bw, bh))
                # three gadgets: G1, then a pair (G2, G3) joined by seam s2
                for s2 in SEAMS:
                    k1 = kind_of(s1 == "tR", False)
                    k2 = kind_of(s2 == "tR", s1 == "tT")
                    k3 = kind_of(False, s2 == "tT")
                    key = (k2, k3, s2)
                    if key not in PT:
                        continue
                    P, PA = PT[key]
                    F3 = np.maximum(look(TK[k1], w1, h1, e1), look(P, W - w1, H - h1, D - e1))
                    for a, b, c in np.argwhere(F3 < f_lim):
                        g1 = (int(a) + 1, int(b) + 1, int(c) + 1)
                        rw, rh, re_ = W - g1[0], H - g1[1], D - g1[2]
                        g2 = tuple(int(v) for v in PA[rw, rh, re_])
                        g3 = (rw - g2[0] - (s2 == "col"), rh - g2[1] - (s2 == "row"), re_ - g2[2])
                        if min(g2) < 1 or min(g3) < 1:
                            continue
                        out.append((float(F3[a, b, c]), [g1 + (k1,), g2 + (k2,), g3 + (k3,)], [s1, s2], bw, bh))
    out.sort(key=lambda t: (t[0], len(t[1])))
    seen, res = set(), []
    for c in out:
        key = (round(c[0], 10), tuple(c[1]), tuple(c[2]))
        if key in seen:
            continue
        seen.add(key)
        res.append(c)
        if len(res) >= top:
            break
    return res


# ----------------------------------------------------------------------------- build
def build_chain(lib, K: int, D: int, chain, ranks, TD, TS):
    """Lay out one chain: edge buffer columns on the left (all lattice A), edge buffer
    rows on top (lattice B over the first gadget), seams as given. Column rule: below
    the fault row of a column the cells belong to lattice A, at or above it to B (the
    fault row is the bottom of the gadget owning the column, or of the last gadget to
    its left for a buffer column)."""
    _, gadgets, seams, lc, tr = chain
    crops, Fs = [], []
    for (w, h, e, k), r in zip(gadgets, ranks):
        sq, F = window_squares(lib, int(TD[k, r, w, h, e]), int(TS[k, r, w, h, e]), w, h, e, k)
        if not np.isfinite(F):
            return None
        crops.append(sq)
        Fs.append(F)
    f = max(Fs)
    c0, top = lc, K - tr
    boxes = []
    for i, (w, h, e, k) in enumerate(gadgets):
        r0 = top - h
        boxes.append((c0, r0, w, h))
        c0 += w
        top = r0
        if i < len(seams):
            if seams[i] == "col":
                c0 += 1
            elif seams[i] == "row":
                top -= 1
    if c0 != K or top != 0:
        return None
    covered = np.zeros((K, K), dtype=bool)
    owner = [-1] * K
    for gi, (gc, gr, w, h) in enumerate(boxes):
        covered[gc:gc + w, gr:gr + h] = True
        for i in range(gc, gc + w):
            owner[i] = gi
    pts = []
    for i in range(K):
        if owner[i] >= 0:
            phi = boxes[owner[i]][1]
        else:
            left = [gi for gi, (gc, gr, w, h) in enumerate(boxes) if gc + w <= i]
            phi = K if not left else boxes[left[-1]][1]
        for j in range(K):
            if covered[i, j]:
                continue
            pts.append((i + 0.5, j + 0.5, 0.0) if j < phi else (i + 0.5 + f, j + 0.5 + f, 0.0))
    placed = []
    for (gc, gr, w, h), sq in zip(boxes, crops):
        g = sq.copy()
        g[:, 0] += gc
        g[:, 1] += gr
        placed.append(g)
    arr = np.vstack([np.asarray(pts, dtype=np.float64).reshape(-1, 3)] + placed)
    if len(arr) != K * K + D:
        return None
    coll = 0.0
    for a, b in zip(placed, placed[1:]):
        coll = min(coll, sat_overlap(a, b))
    return arr, K + f, coll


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
    ap.add_argument("--top", type=int, default=12, help="chains built per n")
    ap.add_argument("--repair-time", type=float, default=20.0)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed-bank", type=Path, default=None, help="write near-bar fresh starts here instead")
    ap.add_argument("--slack", type=float, default=0.004)
    args = ap.parse_args()
    t0 = time.time()
    L_now = stored_L(args.solutions_dir)
    lib = {n: normalized(load_squares(args.solutions_dir, n)) for n in range(1, 1001)
           if (args.solutions_dir / f"n_{n:04d}.json").exists()}
    TF, TD, TS = build_table(lib, args.workers)
    TK = {k: TF[k, 0] for k in (0, 2, 3, 4)}
    base = {}
    PT = {}
    for k2, k3, s2 in ((0, 0, "col"), (0, 0, "row"), (3, 0, "col"), (3, 0, "row"),
                       (2, 0, "tR"), (4, 0, "tR"), (0, 3, "tT"), (3, 3, "tT")):
        if (k2, k3) not in base:
            base[(k2, k3)] = pair_table(TK[k2], TK[k3])
        PT[(k2, k3, s2)] = shifted(*base[(k2, k3)], s2)
    print(f"[TABLE] {len(lib)} donneurs, {np.isfinite(TK[0]).sum()} gadgets "
          f"({np.isfinite(TK[4]).sum()} a pointes libres), paires en {time.time() - t0:.0f} s", flush=True)
    targets = [int(v) for v in args.only.split(",")] if args.only else list(range(2, 1001))

    if args.seed_bank is not None:
        from goal_campaign import write_state_file
        args.seed_bank.mkdir(parents=True, exist_ok=True)
        for old in args.seed_bank.glob("n_*.txt"):
            old.unlink(missing_ok=True)

        def bank(n):
            K = int(math.floor(L_now[n] + 1e-12))
            D = n - K * K
            if D < 1 or D > 2 * K or K > WMAX:
                return 0
            f_n = L_now[n] - K
            kept = 0
            for ch in chains(K, D, f_n + args.slack, TK, PT, 40):
                b = build_chain(lib, K, D, ch, [0] * len(ch[1]), TD, TS)
                if b is None or b[2] < -1e-12 or b[1] <= L_now[n] + 1e-7:
                    continue
                write_state_file(args.seed_bank / f"n_{n:04d}_{kept}_{b[1]:.6f}.txt", b[0])
                kept += 1
                if kept >= 3:
                    break
            return kept

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            counts = list(ex.map(bank, targets))
        print(f"[BANK] {sum(counts)} departs frais pour {sum(1 for c in counts if c)} puzzles "
              f"(au plus {args.slack} au-dessus du record) en {time.time() - t0:.0f} s", flush=True)
        return 0

    def work(n):
        K = int(math.floor(L_now[n] + 1e-12))
        D = n - K * K
        if D < 1 or D > 2 * K or K > WMAX:
            return n, None, ""
        f_n = L_now[n] - K
        for ch in chains(K, D, f_n - 1e-7, TK, PT, args.top):
            for ranks in ([0] * len(ch[1]), [1] + [0] * (len(ch[1]) - 1), [0] * (len(ch[1]) - 1) + [1]):
                b = build_chain(lib, K, D, ch, ranks, TD, TS)
                if b is None:
                    continue
                arr, L, coll = b
                if L >= L_now[n] - 1e-9:
                    continue
                tag = f"K={K} D={D} chain={[g[:3] for g in ch[1]]} seams={ch[2]} donors=" + ",".join(
                    str(int(TD[k, r, w, h, e])) for (w, h, e, k), r in zip(ch[1], ranks))
                if args.dry_run:
                    print(f"  n={n} F={L - K:.6f} (f={f_n:.6f}) coll={coll:.2e} {tag}", flush=True)
                    break
                src = f"own solutions, fault-line gadget chain {tag}"
                if coll >= -1e-12:
                    for scale in (2e-9, 5e-9):          # never 0: compositions hold exact contacts
                        ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method="fault_dp",
                                                         safety_scale=scale, source=src)
                        if ok:
                            return n, newL, "direct " + tag
                        if "Rejected" not in msg:
                            break
                if coll > -0.05:
                    out = run_repair(args.opt_bin, n, L_now[n], arr, args.repair_time)
                    if out is not None and len(out) == n:
                        for scale in (2e-9, 5e-9):
                            ok, newL, msg = save_atomic_json(args.solutions_dir, n, out, method="fault_dp_repair",
                                                             safety_scale=scale, source=src + " (relaxed)")
                            if ok:
                                return n, newL, "repaired " + tag
        return n, None, ""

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

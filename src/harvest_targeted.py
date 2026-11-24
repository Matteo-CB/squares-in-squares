#!/usr/bin/env python3
"""
Targeted ingestion of newly discovered Kaggle datasets, notebooks, and GitHub repos.
Applies strict local validation first, falling back to Wide-TR SLP repair for
near-feasible candidates, and saves improved packings atomically into `solutions/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from merger import save_atomic_json  # noqa: E402
from public_watch import (  # noqa: E402
    DATA_EXT,
    NEVER,
    interpretations,
    kaggle_bin,
    layouts_from_bytes,
    raw_side,
    stored_L,
)
from slp_polish import min_gap, near_pairs, repair_and_polish  # noqa: E402
from validator import puzzle_score  # noqa: E402

TARGET_DATASETS = [
    "evgendvorkin/squares-in-squares-dataset-v1",
    "alexchilton/squares-in-squares-starter-kit",
    "rosswade/growing-packings-code-and-data",
]

TARGET_KERNELS = [
    "alexchilton/fault-line-dp-basin-hopping-lb-22-2620",
    "kmmmvs/squares-public-merge-daily-261124",
    "malyshevdanil/squares-in-squares-living-atlas-of-tight-packings",
    "mizeroluckygall/squares-in-squares-best-packing-per-n-lb-22-09",
    "lucifer19/think-select-reclose",
    "grennwolf/squares-in-squares-top-1-santa-2025",
    "alexchilton/squares-101-the-starter-kit-19-400-downloads",
    "jazivxt/boxed-in-sub",
]

TARGET_GITHUB = [
    "GeiserX/squares-in-squares",
    "dostashev/square-packing",
    "JonathanGun/square-packing-upper-bounds",
    "Davidebyzero/packing_squares_in_squares__tools",
]


def _run(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def download_dataset(kbin: str, slug: str, dest: Path) -> Tuple[str, bool, str]:
    d = dest / "datasets" / slug.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    try:
        p = _run([kbin, "datasets", "download", "-d", slug, "-p", str(d), "--unzip", "--force"], timeout=120)
        files = [f for f in d.rglob("*") if f.is_file()]
        return f"dataset:{slug}", p.returncode == 0 or len(files) > 0, f"files={len(files)}"
    except Exception as exc:
        return f"dataset:{slug}", False, repr(exc)


def download_kernel(kbin: str, slug: str, dest: Path) -> Tuple[str, bool, str]:
    d = dest / "kernels" / slug.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    try:
        st = _run([kbin, "kernels", "status", slug], timeout=30)
        st_txt = (st.stdout + st.stderr).strip()
        p = _run([kbin, "kernels", "output", slug, "-p", str(d)], timeout=90)
        files = [f for f in d.rglob("*") if f.is_file() and f.suffix.lower() != ".log"]
        return f"kernel:{slug}", len(files) > 0, f"files={len(files)} ({st_txt[:45]})"
    except Exception as exc:
        return f"kernel:{slug}", False, repr(exc)


def download_github(repo: str, dest: Path) -> Tuple[str, bool, str]:
    d = dest / "github" / repo.replace("/", "__")
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    # Try git clone --depth 1 first, fallback to zip archive
    try:
        p = _run(["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(d)], timeout=45)
        files = [f for f in d.rglob("*") if f.is_file() and ".git" not in f.parts]
        if p.returncode == 0 and files:
            return f"github:{repo}", True, f"clone files={len(files)}"
    except Exception:
        pass
    try:
        zip_p = dest / "github" / f"{repo.replace('/', '__')}.zip"
        req = urllib.request.Request(f"https://github.com/{repo}/archive/HEAD.zip", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            zip_p.write_bytes(resp.read())
        with zipfile.ZipFile(zip_p) as zf:
            zf.extractall(d)
        zip_p.unlink(missing_ok=True)
        files = [f for f in d.rglob("*") if f.is_file()]
        return f"github:{repo}", len(files) > 0, f"zip files={len(files)}"
    except Exception as exc:
        return f"github:{repo}", False, repr(exc)


def audit_csv_packings(path: Path) -> Tuple[int, float]:
    """Quick parse of submission-format CSVs to compute 1000-puzzle raw bbox score."""
    groups: Dict[int, List[Tuple[float, float, float]]] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            hdr = [c.strip().lower() for c in (next(reader, None) or [])]
            if not hdr:
                return 0, float("inf")
            if "n" in hdr and "x" in hdr and "y" in hdr and ("angle" in hdr or "deg" in hdr):
                in_i = hdr.index("n")
                ix = hdr.index("x")
                iy = hdr.index("y")
                ia = hdr.index("angle") if "angle" in hdr else hdr.index("deg")
                for row in reader:
                    if len(row) <= max(in_i, ix, iy, ia):
                        continue
                    try:
                        nv = int(float(row[in_i]))
                        groups.setdefault(nv, []).append((float(row[ix]), float(row[iy]), float(row[ia])))
                    except ValueError:
                        continue
    except Exception:
        return 0, float("inf")
    if len(groups) < 950:
        return len(groups), float("inf")
    tot = 0.0
    for nv, pts in groups.items():
        if len(pts) != nv:
            return len(groups), float("inf")
        arr = np.asarray(pts, dtype=np.float64)
        tot += puzzle_score(nv, raw_side(arr))
    return len(groups), tot


def maybe_update_frontier(files: List[Path], lb_path: Path) -> int:
    """Update lb_kaggle_20261124.json with any strictly lower per-n frontier values found in tables."""
    if not lb_path.exists():
        return 0
    lb_raw = json.loads(lb_path.read_text(encoding="utf-8"))
    if isinstance(lb_raw, list):
        lb = {int(d.get("n", i + 1)): float(d.get("L", d.get("best_L", d.get("frontier_L")))) for i, d in enumerate(lb_raw)}
    else:
        lb = {int(k): float(v) for k, v in lb_raw.items()}
    updates = 0
    for p in files:
        if p.suffix.lower() != ".csv" or p.stat().st_size > 2_000_000:
            continue
        name_l = p.name.lower()
        if not any(k in name_l for k in ("lb", "frontier", "atlas", "record", "gap", "per_n")):
            continue
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                continue
            keys = {k.lower().strip(): k for k in rows[0].keys() if k}
            nk = next((keys[k] for k in ("n", "puzzle", "num_squares") if k in keys), None)
            lk = next((keys[k] for k in ("best_l", "frontier_l", "lb_l", "l", "side", "best_side") if k in keys), None)
            if not nk or not lk:
                continue
            for row in rows:
                try:
                    nv = int(float(row[nk]))
                    lv = float(row[lk])
                except Exception:
                    continue
                if 1 <= nv <= 1000 and math.sqrt(nv) - 1e-7 <= lv < lb.get(nv, 1e9) - 1e-9:
                    lb[nv] = lv
                    updates += 1
        except Exception:
            continue
    if updates:
        if isinstance(lb_raw, list):
            for i, d in enumerate(lb_raw):
                nv = int(d.get("n", i + 1))
                for key in ("L", "best_L", "frontier_L"):
                    if key in d:
                        d[key] = lb[nv]
            lb_path.write_text(json.dumps(lb_raw, indent=1), encoding="utf-8")
        else:
            lb_path.write_text(json.dumps({str(k): lb[k] for k in sorted(lb)}, indent=1), encoding="utf-8")
    return updates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "harvest_1625")
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261124.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    kbin = kaggle_bin()

    if not args.skip_download:
        futs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for d in TARGET_DATASETS:
                futs.append(ex.submit(download_dataset, kbin, d, args.work_dir))
            for k in TARGET_KERNELS:
                futs.append(ex.submit(download_kernel, kbin, k, args.work_dir))
            for g in TARGET_GITHUB:
                futs.append(ex.submit(download_github, g, args.work_dir))
            for fut in concurrent.futures.as_completed(futs):
                tag, ok, msg = fut.result()
                print(f"[GET ] {tag:62s} ok={str(ok):5s} {msg}", flush=True)

    all_files = sorted(f for f in args.work_dir.rglob("*") if f.is_file() and ".git" not in f.parts)
    fb_up = maybe_update_frontier(all_files, args.lb_json)
    if fb_up:
        print(f"[FRNT] updated {fb_up} frontier entries in {args.lb_json}", flush=True)

    # Audit CSVs and mirror strong 1000-puzzle submissions into build/public_watch for donor reuse
    pw_dir = ROOT / "build" / "public_watch"
    pw_dir.mkdir(parents=True, exist_ok=True)
    for f in all_files:
        if f.suffix.lower() == ".csv" and f.stat().st_size > 1_000_000:
            cnt, raw_sc = audit_csv_packings(f)
            if cnt > 0 and raw_sc < 25.0:
                rel = f.relative_to(args.work_dir)
                print(f"[AUD ] {str(rel):65s} parsed={cnt:4d}/1000 raw_score={raw_sc:.10f}", flush=True)
                if cnt == 1000 and raw_sc < 22.0925:
                    sub_dir = pw_dir / f"targeted_{f.parent.name}"
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, sub_dir / f.name)

    L_now = stored_L(args.solutions_dir)
    score_before = sum(puzzle_score(n, L) for n, L in L_now.items())
    print(f"[SCAN] score_before={score_before:.10f}, scanning {len(all_files)} files...", flush=True)

    best_cand: Dict[int, List[Tuple[float, np.ndarray, str]]] = {}
    scanned = 0
    layouts_seen = 0
    for p in all_files:
        if p.suffix.lower() in NEVER or p.suffix.lower() not in DATA_EXT:
            continue
        if p.stat().st_size > 60_000_000:
            continue
        scanned += 1
        try:
            layouts = layouts_from_bytes(p.name, p.read_bytes())
        except Exception:
            continue
        rel = str(p.relative_to(args.work_dir))
        for arr in layouts:
            n = len(arr)
            if not (1 <= n <= 1000) or not np.all(np.isfinite(arr)):
                continue
            layouts_seen += 1
            for cand in interpretations(arr):
                Lr = raw_side(cand)
                if math.sqrt(n) - 1e-7 <= Lr < L_now[n] - 1e-8:
                    lst = best_cand.setdefault(n, [])
                    if len(lst) < 4 or Lr < lst[-1][0]:
                        lst.append((Lr, cand, rel))
                        lst.sort(key=lambda t: t[0])
                        del lst[4:]

    print(f"[CAND] scanned={scanned} layouts={layouts_seen} improved_raw_ns={len(best_cand)}", flush=True)

    from validator import canonicalize_squares, compute_bounding_square  # fast float bbox precheck

    def try_certify_or_repair(n: int):
        old = L_now[n]
        last_msg = ""
        last_src = ""
        for Lr, arr, src in best_cand[n]:
            last_src = src
            pairs = near_pairs(arr, 0.25)
            mg = min_gap(arr, pairs)
            if mg >= -1e-5:
                arr_c = canonicalize_squares(arr, 0.0)
                L_c, _, _, _, _ = compute_bounding_square(arr_c)
                if L_c >= old - 1e-9:
                    last_msg = f"No strict improvement: {L_c:.10f} >= {old:.10f}"
                    continue
                for scale in (0.0, 2e-9, 5e-9, 1e-8):
                    ok, newL, msg = save_atomic_json(
                        args.solutions_dir, n, arr, method="public_watch",
                        safety_scale=scale, source=f"Public {src}",
                    )
                    if ok:
                        return n, old, newL, src, "direct"
                    last_msg = msg
                    if "Rejected" not in msg:
                        break
            elif mg > -0.04 and Lr < old - 2e-5:
                pol, Lp, rep_ok = repair_and_polish(
                    arr, target_L=old, max_overlap=0.04, iters=65,
                    rho_init=0.06, rho_max=0.14, margin=2.5e-9,
                )
                if rep_ok and Lp < old - 1e-9:
                    for scale in (0.0, 2e-9, 5e-9):
                        ok, newL, msg = save_atomic_json(
                            args.solutions_dir, n, pol, method="public_watch_slp",
                            safety_scale=scale, source=f"Public+SLP {src}",
                        )
                        if ok:
                            return n, old, newL, src, "slp_repaired"
                        last_msg = msg
                else:
                    last_msg = f"slp_miss L={Lp:.6f} ok={rep_ok}"
            else:
                last_msg = f"overlap={mg:.4f} L={Lr:.6f}"
        return n, old, old, last_src, last_msg

    wins = []
    misses = 0
    gain = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, old, newL, src, mode in ex.map(try_certify_or_repair, sorted(best_cand)):
            if newL < old - 1e-9:
                g = puzzle_score(n, old) - puzzle_score(n, newL)
                gain += g
                wins.append((n, old, newL, g, src, mode))
                print(f"[WIN ] n={n:4d} {old:.9f} -> {newL:.9f} (+{g:.7f}) [{mode}] <- {src}", flush=True)
            else:
                misses += 1
                if misses <= 25 or not mode.startswith("overlap="):
                    print(f"[MISS] n={n:4d} {mode[:90]} ({src})", flush=True)
    print(f"[SUMM] misses={misses} wins={len(wins)}", flush=True)

    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        print(f"[CLOS] propagated +{c}", flush=True)
    score_after = sum(puzzle_score(n, L) for n, L in stored_L(args.solutions_dir).items())
    print(f"[DONE] wins={len(wins)} direct_gain=+{gain:.7f} score_after={score_after:.10f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

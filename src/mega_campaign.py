#!/usr/bin/env python3
"""
mega_campaign.py — Long-running, self-tuning improvement campaign (all strategies)

Findings that shaped it (tests of 2026-11-24, reproducible with slp_polish.py):
  * the current packings are certified first-order optimal (slp_polish) and strictly
    jammed: no continuous deformation lowers L, so only discrete rearrangements help;
  * such rearrangements are rare, so the campaign maximises the number of diverse
    discrete attempts, spends them where the per-puzzle Kaggle frontier says the gap is,
    and learns online which strategy pays (UCB bandit on score gained per CPU second).

Strategies (all certified through merger.save_atomic_json, strict and monotone):
  lkick / lns / pit       stochastic kicks + hard-box squeeze on S_n
  insert                  S_{n-1} + one square at the largest void (insert_relax)
  drop                    S_{n+1} minus one square, squeezed (drop_squeeze)
  vacancy                 S_{n+1} minus a low-contact square, homotopy + kicks
  generator               two-arm generator start (random widths/phases), homotopy + kicks
  slack_insert            S_{n-1} dilated to a side between L(n-1) and L(n), one square
                          added in the freest window, local repack with the rest frozen
  expand                  blow the box up by 1+eps, jitter, recompress in stages, polish to
                          feasibility, Metropolis walk between basins, hard-box squeeze
  deepflip                deep pit flip: rotate a heavily loaded / seam square straight into a
                          clearance peak of its angle profile (crosses the 0-degree kink),
                          re-settle its ~30 nearest squares, polish, hard-box squeeze
  band                    corner-to-corner 45-degree band seed (band_generator.py, width and
                          offset searched per n) relaxed by perturb-and-shrink, then kicks
  pool                    continue a promising structure kept from an earlier band / compose /
                          pool job (jammed state within 0.4 % of the record, best 3 per n in
                          build/mega/pool) with perturb-and-shrink hops or the soft-box island
                          GA, so long constructions accumulate search time
  compose                 fresh near-bar start from the fault-line gadget seed bank
                          (fault_dp.py --seed-bank, refreshed every few hours: collision-free
                          chains of gadgets cropped from the library, at most 0.004 above the
                          record), relaxed by perturb-and-shrink; non-winning ends go to the pool
Maintenance (background thread): downward/upward closures after wins, deep strip cut,
hourly merge + strict CSV validation, public notebook refresh every few hours,
optional Kaggle submission and Google Drive (desktop mount) sync.

Run from the repository root:
    python src/mega_campaign.py --hours 12
Stop at any time with Ctrl+C (a final merge is written). Stats persist in build/mega/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from goal_campaign import load_all_L, load_squares, write_state_file  # noqa: E402
from merger import make_grid_solution, merge_solutions, save_atomic_json  # noqa: E402
from validator import baseline_L, puzzle_score  # noqa: E402

STRATEGIES = ["lkick", "lns", "pit", "insert", "drop", "vacancy", "generator", "slack_insert", "expand",
              "deepflip", "band", "pool", "compose"]
MODE_OF = {"lkick": "lkick", "lns": "lns_zone", "pit": "pit_flip", "insert": "insert_relax",
           "drop": "drop_squeeze", "vacancy": "homotopy_kick", "generator": "homotopy_kick",
           "slack_insert": "repack", "expand": "expand_jitter", "deepflip": "deep_flip",
           "band": "perturb_shrink", "pool": "perturb_shrink", "compose": "perturb_shrink"}
# constructions from scratch get a longer budget (the bandit measures gain per second)
TIME_MULT = {"band": 2.0, "pool": 2.0, "compose": 2.0}
POOL_MARGIN = 0.004       # keep a non-winning final state when L < L_record * (1 + POOL_MARGIN)
POOL_KEEP = 3

STOP = threading.Event()
LOG_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- utils
class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        with LOG_LOCK:
            print(line, flush=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def side(sq: np.ndarray) -> float:
    h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
    return float(max((sq[:, 0] + h).max() - (sq[:, 0] - h).min(), (sq[:, 1] + h).max() - (sq[:, 1] - h).min()))


def normalized(sq: np.ndarray) -> np.ndarray:
    sq = sq.copy()
    h = 0.5 * (np.abs(np.cos(sq[:, 2])) + np.abs(np.sin(sq[:, 2])))
    sq[:, 0] -= (sq[:, 0] - h).min()
    sq[:, 1] -= (sq[:, 1] - h).min()
    return sq


def squares_of(solutions: Path, n: int) -> np.ndarray:
    f = solutions / f"n_{n:04d}.json"
    if f.exists():
        return normalized(load_squares(solutions, n))
    return np.asarray(make_grid_solution(n), dtype=np.float64)


class LCache:
    """Side length of every puzzle, re-reading only JSON files whose mtime changed
    (and only their header: save_atomic_json writes "n" then "L" first)."""

    _re = re.compile(r'"L":\s*([0-9.eE+-]+)')

    def __init__(self, solutions: Path):
        self.solutions = solutions
        self.mtimes: dict[int, float] = {}
        self.L: dict[int, float] = {n: float(baseline_L(n)) for n in range(1, 1001)}
        self.lock = threading.Lock()

    def get(self) -> dict:
        with self.lock:
            for entry in os.scandir(self.solutions):
                if not (entry.name.startswith("n_") and entry.name.endswith(".json")):
                    continue
                try:
                    n = int(entry.name[2:6])
                    mt = entry.stat().st_mtime
                    if self.mtimes.get(n) == mt:
                        continue
                    with open(entry.path, "r", encoding="utf-8") as fh:
                        m = self._re.search(fh.read(400))
                except (OSError, ValueError):     # being replaced right now: next round
                    continue
                if m:
                    self.L[n] = min(float(m.group(1)), float(baseline_L(n)))
                    self.mtimes[n] = mt
            return {n: (L, "") for n, L in self.L.items()}


def load_frontier(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(d["n"]): float(d["L"]) for d in data if d.get("listed", True)}


# ----------------------------------------------------------------------------- bandit
class Bandit:
    def __init__(self, path: Path, enabled: list[str]):
        self.path = path
        self.enabled = enabled
        self.stats = {s: {"tries": 0, "wins": 0, "gain": 0.0, "secs": 0.0} for s in STRATEGIES}
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                for s, v in old.items():
                    if s in self.stats:
                        self.stats[s].update(v)
            except (OSError, ValueError):
                pass
        self.lock = threading.Lock()

    def pick(self, rng: random.Random) -> str:
        with self.lock:
            total = sum(self.stats[s]["tries"] for s in self.enabled) + 1
            best, best_v = None, -1.0
            for s in self.enabled:
                st = self.stats[s]
                rate = (st["gain"] + 1e-7) / (st["secs"] + 600.0)       # score per CPU second (with prior)
                bonus = 2e-7 * math.sqrt(math.log(total + 1) / (st["tries"] + 1))
                v = rate + bonus + rng.random() * 1e-9
                if v > best_v:
                    best, best_v = s, v
            return best

    def record(self, s: str, secs: float, gain: float) -> None:
        with self.lock:
            st = self.stats[s]
            st["tries"] += 1
            st["secs"] += secs
            if gain > 0:
                st["wins"] += 1
                st["gain"] += gain
            self.path.write_text(json.dumps(self.stats, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- pool
class Pool:
    """Promising jammed structures that do not beat the record yet, best POOL_KEEP per n
    (files n_XXXX_<L>_<tag>.txt in the super_optimizer state format)."""

    def __init__(self, d: Path):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def entries(self, n: int | None = None) -> list[tuple[int, float, Path]]:
        pat = f"n_{n:04d}_*.txt" if n is not None else "n_*.txt"
        out = []
        for f in self.d.glob(pat):
            try:
                parts = f.stem.split("_")
                out.append((int(parts[1]), float(parts[2]), f))
            except (IndexError, ValueError):
                continue
        return out

    def add(self, n: int, arr: np.ndarray, L: float, L_rec: float, rng: random.Random) -> bool:
        if not (L < L_rec * (1.0 + POOL_MARGIN)):
            return False
        with self.lock:
            cur = sorted(self.entries(n), key=lambda t: t[1])
            if any(abs(L - q[1]) < 1e-9 for q in cur):
                return False
            if len(cur) >= POOL_KEEP and L >= cur[-1][1]:
                return False
            f = self.d / f"n_{n:04d}_{L:.9f}_{rng.randrange(1 << 30):08x}.txt"
            write_state_file(f, arr)
            for _, _, old in sorted(cur + [(n, L, f)], key=lambda t: t[1])[POOL_KEEP:]:
                old.unlink(missing_ok=True)
            return True

    def pick(self, L_map: dict, rng: random.Random):
        ents = [(n, L, f) for n, L, f in self.entries() if L > L_map[n][0] - 1e-12]
        for n, L, f in self.entries():
            if L <= L_map[n][0] - 1e-12:       # stale: the record moved below it
                f.unlink(missing_ok=True)
        if not ents:
            return None
        w = [1.0 / (1e-4 + (L - L_map[n][0]) / L_map[n][0]) for n, L, _ in ents]
        return rng.choices(ents, weights=w, k=1)[0]


# ----------------------------------------------------------------------------- jobs
def run_binary(opt_bin: Path, mode: str, n: int, L_bar: float, arr: np.ndarray, seed: int, t: float,
               movable=None, final: list | None = None):
    with tempfile.TemporaryDirectory() as td:
        init_f, out_f = Path(td) / "init.txt", Path(td) / "out.txt"
        if movable is None:
            write_state_file(init_f, arr)
        else:
            with open(init_f, "w", encoding="utf-8") as fh:
                fh.write(f"{len(arr)}\n")
                for (x, y, a), m in zip(arr, movable):
                    fh.write(f"{x:.17g} {y:.17g} {a:.17g} {int(m)}\n")
        try:
            subprocess.run([str(opt_bin), mode, str(n), f"{L_bar:.15f}", str(init_f), str(out_f), str(seed), f"{t:.2f}"],
                           capture_output=True, text=True, timeout=t * 3 + 120)
        except subprocess.TimeoutExpired:
            return None
        fin = Path(str(out_f) + ".final")
        if final is not None and fin.exists():          # final jammed state (pool candidates)
            lines = fin.read_text(encoding="utf-8").strip().splitlines()
            final.append((float(lines[0].split()[1]),
                          np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)))
        if not out_f.exists():
            return None
        lines = out_f.read_text(encoding="utf-8").strip().splitlines()
        return np.asarray([list(map(float, ln.split())) for ln in lines[1:]], dtype=np.float64)


def contact_poor(sq: np.ndarray, k: int, rng: random.Random) -> list[int]:
    from vacancy_homotopy import contact_counts
    cnt = contact_counts(sq)
    order = list(np.argsort(cnt + np.array([rng.random() * 0.5 for _ in range(len(sq))])))
    return [int(i) for i in order[:k]]


def build_job(strategy: str, n: int, L_map: dict, args, rng: random.Random):
    """Return (mode, n, L_bar, arr, movable) or None when the strategy does not apply."""
    sol = args.solutions_dir
    L_n = L_map[n][0]
    if strategy in ("lkick", "lns", "pit", "expand", "deepflip"):
        return MODE_OF[strategy], n, L_n, squares_of(sol, n), None
    if strategy == "band":
        from band_generator import random_band_start
        if n < 80:
            return None
        try:
            sq, _ = random_band_start(n, L_n, rng)
        except ValueError:
            return None
        return "perturb_shrink", n, L_n, sq, None
    if strategy == "insert":
        if n - 1 < 4:
            return None
        return "insert_relax", n, L_n, squares_of(sol, n - 1), None
    if strategy == "drop":
        if n + 1 > 1000:
            return None
        return "drop_squeeze", n, L_n, squares_of(sol, n + 1), None
    if strategy == "vacancy":
        if n + 1 > 1000 or L_map[n + 1][0] >= baseline_L(n + 1) - 1e-9:
            return None
        big = squares_of(sol, n + 1)
        idx = rng.choice(contact_poor(big, 30, rng))
        return "homotopy_kick", n, L_n, np.delete(big, idx, axis=0), None
    if strategy == "generator":
        from two_arm_generator import build
        k = math.isqrt(n)
        if n - k * k < 4 or k < 12:
            return None
        f = (L_n - k) + rng.uniform(0.01, 0.12)
        for _ in range(6):
            m1, m2 = rng.randint(4, min(14, k - 3)), rng.randint(4, min(14, k - 3))
            sq = build(k, min(f, 0.999), m1, m2, rng.choice([0, 1, 2, 3, 4, 5, 6, 7]),
                       rng.choice([0, 1, 2, 3, 4, 5, 6, 7]), rng.random(), rng.random())
            if sq is not None and len(sq) >= n:
                order = np.argsort(-(sq[:, 0] + sq[:, 1]))
                sq = np.delete(sq, order[: len(sq) - n], axis=0)
                return "homotopy_kick", n, L_n, sq, None
            f = min(0.999, f + 0.02)
        return None
    if strategy == "slack_insert":
        from region_insert import windows
        if n - 1 < 10 or L_map[n - 1][0] >= baseline_L(n - 1) - 1e-9:
            return None
        small = squares_of(sol, n - 1)
        L0 = side(small)
        Lstar = L0 + rng.uniform(0.55, 0.97) * (L_n - L0)
        if Lstar <= L0:
            return None
        scaled = small.copy()
        scaled[:, 0] *= Lstar / L0
        scaled[:, 1] *= Lstar / L0
        R = rng.choice([1.8, 2.4, 3.0])
        wins = windows(scaled, Lstar, R, 6)
        if not wins:
            return None
        cx, cy, _, nx_, ny_ = rng.choice(wins)
        mov = ((scaled[:, 0] - cx) ** 2 + (scaled[:, 1] - cy) ** 2) <= R * R
        arr = np.vstack([scaled, [nx_, ny_, 0.0]])
        return "repack", n, Lstar, arr, np.append(mov, True)
    return None


# ----------------------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, args):
        self.args = args
        self.mega = ROOT / "build" / "mega"
        self.log = Logger(self.mega / "log.txt")
        enabled = [s for s in STRATEGIES if s not in set(args.disable)]
        self.bandit = Bandit(self.mega / "stats.json", enabled)
        self.frontier = load_frontier(args.lb_json)
        self.rng = random.Random(args.seed if args.seed is not None else time.time_ns())
        self.wins_since_merge = 0
        self.total_gain = 0.0
        self.last_merge = time.time()
        self.last_public = time.time() - (args.public_every * 3600 if args.public_at_start else 0)
        self.last_stripcut = time.time()
        self.last_closure = 0.0
        self.pending_closure = False
        self.maint_lock = threading.Lock()
        self.submits_today = []
        self.cache = LCache(args.solutions_dir)
        self.out_dir = self.mega / "submissions"
        self.pool = Pool(self.mega / "pool")
        self.bank = self.mega / "compose_seeds"
        self.last_bank = 0.0 if not any(self.bank.glob("n_*.txt")) else time.time()

    # --- targets: probability ~ gap to the per-puzzle frontier (plus exploration)
    def pick_target(self, L_map: dict) -> int:
        weights, ns = [], []
        for n in range(5, 1001):
            L = L_map[n][0]
            if L >= baseline_L(n) - 1e-9:
                continue
            gap = (L - self.frontier[n]) / math.sqrt(n) if n in self.frontier else 0.0
            w = max(gap, 0.0) + 2e-5
            ns.append(n)
            weights.append(w)
        return self.rng.choices(ns, weights=weights, k=1)[0]

    def job(self, strategy: str, n: int, L_map: dict, seed: int):
        t0 = time.time()
        gain, msg = 0.0, ""
        try:
            rng = random.Random(seed)
            if strategy == "pool":
                pk = self.pool.pick(L_map, rng)
                if pk is None:
                    return strategy, n, 0.0, time.time() - t0, "n/a"
                n, _, f = pk
                mode = "island" if rng.random() < 0.3 else "perturb_shrink"
                spec = (mode, n, L_map[n][0], np.loadtxt(f, skiprows=1, ndmin=2), None)
            elif strategy == "compose":
                seeds = sorted(self.bank.glob("n_*.txt"))
                seeds = [f for f in seeds if float(f.stem.split("_")[-1]) > L_map[int(f.name[2:6])][0] + 1e-9]
                if not seeds:
                    return strategy, n, 0.0, time.time() - t0, "n/a"
                f = rng.choice(seeds)
                n = int(f.name[2:6])
                spec = ("perturb_shrink", n, L_map[n][0], np.loadtxt(f, ndmin=2, skiprows=1), None)
            else:
                spec = build_job(strategy, n, L_map, self.args, rng)
            if spec is None:
                return strategy, n, 0.0, time.time() - t0, "n/a"
            mode, n_t, L_bar, arr, movable = spec
            t_job = self.args.job_time * TIME_MULT.get(strategy, 1.0)
            final: list = []
            out = run_binary(self.args.opt_bin, mode, n_t, L_bar, arr, seed, t_job, movable, final)
            if out is None and final and self.pool.add(n_t, final[0][1], final[0][0], L_bar, rng):
                msg = f"pool {final[0][0]:.6f} (record {L_bar:.6f})"
            if out is not None and len(out) == n_t:
                old = self.cache.get()[n_t][0]
                ok, newL, msg = save_atomic_json(self.args.solutions_dir, n_t, out, method=f"mega_{strategy}", safety_scale=0.0)
                if not ok and "Rejected" in msg:
                    ok, newL, msg = save_atomic_json(self.args.solutions_dir, n_t, out, method=f"mega_{strategy}", safety_scale=2e-9)
                if ok:
                    gain = puzzle_score(n_t, old) - puzzle_score(n_t, newL)
                    msg = f"L {old:.9f} -> {newL:.9f}"
        except Exception as e:  # keep the campaign alive, log the failure
            msg = f"error {e!r}"
            self.log(f"[ERR ] {strategy} n={n}: {traceback.format_exc(limit=2)}")
        return strategy, n, gain, time.time() - t0, msg

    # --- maintenance
    def maintenance(self):
        while not STOP.is_set():
            time.sleep(15)
            try:
                if self.pending_closure and time.time() - self.last_closure > 300:
                    with self.maint_lock:
                        self.pending_closure = False
                        self.last_closure = time.time()
                        c = propagate_closures_on_dir(self.args.solutions_dir)
                        if c:
                            self.wins_since_merge += c
                            self.log(f"[CLOS] fermetures: +{c} puzzles")
                if time.time() - self.last_bank > 4 * 3600:
                    self.last_bank = time.time()
                    self.refresh_bank()
                if self.args.stripcut_every > 0 and time.time() - self.last_stripcut > self.args.stripcut_every * 3600:
                    self.last_stripcut = time.time()
                    self.run_stripcut()
                if self.args.public_every > 0 and time.time() - self.last_public > self.args.public_every * 3600:
                    self.last_public = time.time()
                    self.refresh_public()
                if time.time() - self.last_merge > self.args.merge_every * 60 and self.wins_since_merge > 0:
                    self.last_merge = time.time()
                    self.merge()
            except Exception:
                self.log(f"[ERR ] maintenance: {traceback.format_exc(limit=3)}")

    def refresh_bank(self):
        """Re-crop the library: direct fault-line gadget chains (certified wins), then
        rebuild the near-bar seed bank (strategy compose)."""
        with self.maint_lock:
            d = subprocess.run([sys.executable, "-E", str(SRC / "fault_dp.py"), "--workers", "4",
                                "--solutions-dir", str(self.args.solutions_dir)],
                               capture_output=True, text=True, cwd=str(SRC))
        wins = len(re.findall(r"^\[WIN \]", d.stdout, re.M))
        if wins:
            self.wins_since_merge += wins
            self.pending_closure = True
        self.log(f"[FDP ] chaines de gadgets: {wins} gains")
        p = subprocess.run([sys.executable, "-E", str(SRC / "fault_dp.py"), "--workers", "4", "--seed-bank",
                            str(self.bank), "--solutions-dir", str(self.args.solutions_dir)],
                           capture_output=True, text=True, cwd=str(SRC))
        line = [ln for ln in p.stdout.splitlines() if "[BANK]" in ln]
        self.log(f"[BANK] {line[-1].split('[BANK]')[-1].strip() if line else 'rc=' + str(p.returncode)}")

    def run_stripcut(self):
        with self.maint_lock:
            p = subprocess.run([sys.executable, "-E", str(SRC / "deep_strip_cut.py"), "--solutions-dir",
                                str(self.args.solutions_dir), "--max-depth", "6"], capture_output=True, text=True, cwd=str(SRC))
            wins = len(re.findall(r"^\[WIN\]", p.stdout, re.M))
            if wins:
                self.wins_since_merge += wins
            self.log(f"[CUT ] decoupe profonde: {wins} gains")

    def refresh_public(self):
        # Exhaustive incremental watch (all notebooks + all datasets), see public_watch.py
        p = subprocess.run([sys.executable, str(SRC / "public_watch.py"), "--no-merge", "--downloads", "2",
                            "--workers", "2", "--solutions-dir", str(self.args.solutions_dir)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        done = [ln for ln in p.stdout.splitlines() if "[DONE]" in ln or "[WIN ]" in ln]
        wins = sum(1 for ln in done if "[WIN ]" in ln)
        if wins:
            self.wins_since_merge += wins
            self.pending_closure = True
        self.log(f"[PUB ] veille publique: {done[-1].split('[DONE]')[-1].strip() if done else 'rc=' + str(p.returncode)}")
        return

    def _refresh_public_legacy(self):
        kaggle = shutil.which("kaggle")
        if kaggle is None:
            self.log("[PUB ] CLI kaggle absent, veille publique ignoree")
            return
        p = subprocess.run([kaggle, "kernels", "list", "--competition", "squares-in-squares", "--sort-by", "scoreAscending",
                            "--page-size", str(self.args.public_top)], capture_output=True, text=True, timeout=300)
        slugs = re.findall(r"^\s*(?:b')?([A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+)\s", p.stdout, re.M)
        slugs = [s for s in slugs if s != "ref/title"][: self.args.public_top]
        raw = ROOT / "data" / "raw"
        from import_references import import_submission_csv
        from fetch_public_notebooks import find_submission_csvs
        saved_total = 0
        for slug in slugs:
            dest = raw / slug.replace("/", "__")
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run([kaggle, "kernels", "output", slug, "-p", str(dest), "--file-pattern", r".*\.(csv|gz)$", "-q"],
                               capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired:
                continue
            for csv_path in find_submission_csvs(dest):
                with self.maint_lock:
                    s, _ = import_submission_csv(csv_path, self.args.solutions_dir, method=f"kaggle_public:{slug}",
                                                 source=f"Kaggle public notebook {slug} ({csv_path.name})")
                saved_total += s
        if saved_total:
            self.wins_since_merge += saved_total
            self.pending_closure = True
        self.log(f"[PUB ] veille notebooks publics: {len(slugs)} notebooks, {saved_total} puzzles ameliores")

    def merge(self):
        with self.maint_lock:
            out_dir = self.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            out_csv, score, _ = merge_solutions(self.args.solutions_dir, out_dir, None, 1e-9, out_dir / "merge_summary.json")
            self.wins_since_merge = 0
            self.log(f"[MERG] soumission certifiee: {out_csv} | score {score:.7f}")
            # campaign CSVs live in build/mega/submissions (git-ignored); keep the 2 newest
            mine = sorted(out_dir.glob("submission_*.csv"), key=lambda p: p.stat().st_mtime)
            for old in mine[:-2]:
                old.unlink(missing_ok=True)
            if self.args.drive_dir:
                dest = Path(self.args.drive_dir)
                if dest.is_dir():
                    subprocess.run([sys.executable, "-E", str(SRC / "upload_to_drive.py"), "--local-dir", str(dest),
                                    str(self.args.solutions_dir), str(out_csv), str(out_dir / "merge_summary.json")],
                                   capture_output=True, text=True)
                    self.log(f"[SYNC] Drive: {dest}")
            if self.args.auto_submit:
                self.maybe_submit(out_csv, score)
            return out_csv, score

    def maybe_submit(self, out_csv: Path, score: float):
        state_f = self.mega / "last_submitted.json"
        last = json.loads(state_f.read_text()) if state_f.exists() else {"score": 1e9}
        day = dt.date.today().isoformat()
        self.submits_today = [d for d in self.submits_today if d == day]
        if score >= last["score"] - 1e-6 or len(self.submits_today) >= self.args.max_submits_per_day:
            return
        kaggle = shutil.which("kaggle")
        if kaggle is None:
            return
        p = subprocess.run([kaggle, "competitions", "submit", "-c", "squares-in-squares", "-f", str(out_csv),
                            "-m", f"Per-puzzle merge, strict local validation ({score:.6f})"], capture_output=True, text=True)
        if p.returncode == 0:
            self.submits_today.append(day)
            state_f.write_text(json.dumps({"score": score, "file": out_csv.name, "at": dt.datetime.now().isoformat()}))
            self.log(f"[KAGL] soumis sur Kaggle: {out_csv.name} ({score:.7f})")
        else:
            self.log(f"[KAGL] echec soumission: {p.stderr.strip()[-200:]}")

    # --- main loop
    def run(self):
        a = self.args
        L_map = self.cache.get()
        score0 = sum(puzzle_score(n, L_map[n][0]) for n in range(1, 1001))
        self.log(f"[START] score courant {score0:.7f} | workers={a.workers} | job={a.job_time}s | "
                 f"strategies={self.bandit.enabled} | duree={'illimitee' if a.hours <= 0 else str(a.hours) + ' h'}")
        deadline = time.time() + a.hours * 3600 if a.hours > 0 else float("inf")
        maint = threading.Thread(target=self.maintenance, daemon=True)
        maint.start()
        done_jobs = 0
        last_report = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            running = set()
            try:
                while not STOP.is_set():
                  try:
                    while len(running) < a.workers and time.time() < deadline:
                        L_map = self.cache.get()
                        n = self.pick_target(L_map)
                        s = self.bandit.pick(self.rng)
                        running.add(ex.submit(self.job, s, n, L_map, self.rng.randrange(1 << 30)))
                    if not running:
                        break
                    finished, running = concurrent.futures.wait(running, timeout=5, return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in finished:
                        try:
                            strategy, n, gain, secs, msg = fut.result()
                        except Exception:
                            self.log(f"[ERR ] job: {traceback.format_exc(limit=3)}")
                            continue
                        if msg == "n/a":
                            continue
                        done_jobs += 1
                        self.bandit.record(strategy, secs, gain)
                        if msg.startswith("pool "):
                            self.log(f"[POOL] {strategy:<12} n={n:4d} {msg}")
                        if gain > 0:
                            self.total_gain += gain
                            self.wins_since_merge += 1
                            self.pending_closure = True
                            self.log(f"[WIN ] {strategy:<12} n={n:4d} {msg} dScore=+{gain:.7f} (total +{self.total_gain:.7f})")
                    if time.time() - last_report > 600:
                        last_report = time.time()
                        st = self.bandit.stats
                        summary = ", ".join(f"{s}:{st[s]['wins']}/{st[s]['tries']}" for s in self.bandit.enabled)
                        self.log(f"[STAT] jobs={done_jobs} gain=+{self.total_gain:.7f} | {summary}")
                    if time.time() >= deadline and not running:
                        break
                  except KeyboardInterrupt:
                    raise
                  except Exception:
                    # never let one bad iteration (e.g. a Windows file lock) stop the campaign
                    self.log(f"[ERR ] boucle principale: {traceback.format_exc(limit=4)}")
                    time.sleep(2)
            except KeyboardInterrupt:
                self.log("[STOP] Ctrl+C recu: arret propre (fin des jobs en cours, puis fusion finale)")
                STOP.set()
                for f in running:
                    f.cancel()
        STOP.set()
        if self.wins_since_merge > 0 or self.total_gain > 0:
            if self.pending_closure:
                propagate_closures_on_dir(a.solutions_dir)
            self.merge()
        self.log(f"[END ] gain total de la session: +{self.total_gain:.7f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--hours", type=float, default=0.0, help="duree (0 = jusqu'a Ctrl+C)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--job-time", type=float, default=90.0, help="secondes par tentative")
    ap.add_argument("--merge-every", type=float, default=60.0, help="minutes entre deux fusions certifiees")
    ap.add_argument("--public-every", type=float, default=6.0, help="heures entre deux veilles publiques (0 = off)")
    ap.add_argument("--public-at-start", action="store_true", help="faire une veille publique des le debut")
    ap.add_argument("--public-top", type=int, default=12)
    ap.add_argument("--stripcut-every", type=float, default=2.0, help="heures entre deux decoupes profondes (0 = off)")
    ap.add_argument("--auto-submit", action="store_true", help="soumettre sur Kaggle quand le score certifie baisse")
    ap.add_argument("--max-submits-per-day", type=int, default=3)
    ap.add_argument("--drive-dir", type=str, default=None,
                    help="dossier 04 du Drive monte (ex. 'G:/Mon Drive/Kaggle - Squares in Squares/04_Submissions_Et_Solutions_Par_N')")
    ap.add_argument("--disable", nargs="*", default=[], choices=STRATEGIES)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--opt-bin", type=Path, default=ROOT / "build" / ("super_optimizer.exe" if os.name == "nt" else "super_optimizer"))
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--lb-json", type=Path, default=ROOT / "data" / "lb_kaggle_20261123.json")
    args = ap.parse_args()
    if not args.opt_bin.exists():
        print(f"Binaire introuvable: {args.opt_bin} (compiler avec mingw32-make)")
        return 1
    camp = Campaign(args)
    try:
        camp.run()
    except Exception:
        camp.log(f"[FATAL] {traceback.format_exc()}")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

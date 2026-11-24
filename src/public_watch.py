#!/usr/bin/env python3
"""
public_watch.py — Exhaustive, incremental watch of every public Squares-in-Squares source

Sources (everything public and equally accessible to all participants):
  * all competition notebooks (their outputs),
  * every public dataset matching the competition (solution banks, atlases, checkpoints).

For each source the watch is incremental (re-downloads only what changed since the last
run: notebook lastRunTime, dataset lastUpdated, file size), then extracts *every* layout it
can find, whatever the format:
  * CSV with columns n / x / y / angle (+ id / square_id), complete or partial, with any
    extra columns (source, variant, candidate...) treated as variant keys, and banks
    holding several layouts per n;
  * JSON of any shape: lists of [x, y, angle] triples or {x, y, angle|theta|deg} objects,
    dictionaries keyed by n, nested anywhere;
  * .npy / .npz arrays of shape (n, 3) (loaded with allow_pickle=False);
  * .gz / .zip containers of the above.
Never loaded or executed: pickles (.pkl), Python files, notebooks, anything else.

Angles are read as radians; a layout is also tried in degrees when its values suggest it.
Each candidate is first measured (raw side, vectorised); only those beating the stored L
for their square count go through strict validation (merger.save_atomic_json: SAT +
interval certification + virtual side 1 + 1e-9, safety dilation 0 / 2e-9 / 5e-9 only if
needed). The origin is recorded in the JSON "source" field. Then closures, a certified
merge, and optionally a Kaggle submission and a Google Drive (desktop mount) sync.

    python src/public_watch.py                       # full incremental sweep + merge
    python src/public_watch.py --no-datasets         # notebooks only
    python src/public_watch.py --auto-submit --drive-dir "G:/Mon Drive/.../04_Submissions_Et_Solutions_Par_N"
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import gzip
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from analytical_generators import propagate_closures_on_dir  # noqa: E402
from merger import merge_solutions, save_atomic_json  # noqa: E402
from validator import baseline_L, puzzle_score  # noqa: E402

COMP = "squares-in-squares"
DATA_EXT = {".csv", ".json", ".npy", ".npz", ".gz", ".zip", ".txt", ".tsv", ".jsonl"}
NEVER = {".pkl", ".pickle", ".py", ".ipynb", ".joblib", ".pt", ".pth", ".so", ".dll", ".exe", ".whl", ".sh", ".bat"}
MAX_FILE = 600 * 1024 * 1024
HALF_PI = math.pi / 2
# Sources cited in the competition forum that keyword search does not reach.
EXTRA_DATASETS = [
    "davidwarshawsky/squares-in-squares-research-archive",
    "jazivxt/boxed-in",
    "shzgong/squares-in-squares-source-tracked-index",
    "chhailn/sis-apex-seed",
    "lomnafsk/sis-ga-payload",
    "leeyoung9527/sis-public-dp-donors-20261113",
    "aayushmapradhan/sis-scripts",
    "jonathan1506/joegun-squares-packings",
    "asteriospanoras/squares-in-squares-best",
    "samanyu1808/sis-final-packings",
    "mdmuqtadirfuad/sis-certified-portfolio",
    "prvsiyan/squares-verified-best-of-1105",
    "evgendvorkin/squares-in-squares-dataset-v1",
    "alexchilton/squares-in-squares-starter-kit",
    "rosswade/growing-packings-code-and-data",
    "goodpjw2008/squares-in-squares-union-register-packings",
]
GITHUB_REPOS = [
    "GeiserX/squares-in-squares",
    "AHFE0924/Squares-Feeder",
    "jlevy/squares",
    "evand/square-packing",
    "dostashev/square-packing",
    "Davidebyzero/packing_squares_in_squares__tools",
    "RobertoOno/squares-in-square",
    "forloopcodes/least-space-squares",
    "Samanyu-dev/squares_in_squares",
    "franciscouzo/square-packing",
    "JonathanGun/square-packing-upper-bounds",
]
LOCAL_DIRS = ["data/raw/discussions"]
SEARCHES = ["squares in squares", "squares-in-squares", "square packing", "squares packings",
            "unit square packing", "packings 1000", "sis packings"]
UPDATED_SEARCHES = ["squares in squares", "squares-in-squares", "square packing", "sis"]


def log(msg: str) -> None:
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def kaggle_bin() -> str:
    k = shutil.which("kaggle")
    if not k:
        raise SystemExit("CLI kaggle introuvable (pip install kaggle + jeton dans ~/.kaggle/access_token)")
    return k


# The Kaggle CLI prints titles to stdout; on a Windows console (cp1252) a title with an
# emoji makes it crash mid-listing, silently truncating the notebook / dataset lists
# (69 of 215 notebooks were seen on 2026-11-24). Force UTF-8 for the child process.
CHILD_ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def run(cmd, timeout=1800):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
                          env=CHILD_ENV)


# ----------------------------------------------------------------------------- stored L
def stored_L(solutions: Path) -> dict:
    L = {n: float(baseline_L(n)) for n in range(1, 1001)}
    rx = re.compile(r'"L":\s*([0-9.eE+-]+)')
    for f in solutions.glob("n_*.json"):
        m = None
        for i in range(40):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    m = rx.search(fh.read(400))
                break
            except PermissionError:          # being replaced by another process
                time.sleep(0.05 * (i + 1))
        if m:
            n = int(f.name[2:6])
            L[n] = min(L[n], float(m.group(1)))
    return L


# ----------------------------------------------------------------------------- discovery
def list_notebooks(k: str) -> list[dict]:
    out, seen = [], set()
    for sort in ("scoreAscending", "dateRun", "voteCount", "hotness"):
        for page in range(1, 6):
            p = run([k, "kernels", "list", "--competition", COMP, "--sort-by", sort, "--page-size", "100",
                     "--page", str(page), "--csv"], timeout=300)
            rows = list(csv.DictReader(io.StringIO(p.stdout)))
            for r in rows:
                ref = (r.get("ref") or "").strip()
                if "/" in ref and ref not in seen:
                    seen.add(ref)
                    out.append({"kind": "notebook", "ref": ref, "stamp": r.get("lastRunTime", "")})
            if len(rows) < 100:
                break
    return out


def list_datasets(k: str) -> list[dict]:
    out, seen = [], set()
    queries = [(q, None) for q in SEARCHES] + [(q, "updated") for q in UPDATED_SEARCHES]
    for q, sort_by in queries:
        for page in range(1, 4):
            cmd = [k, "datasets", "list", "-s", q, "--csv", "--page", str(page)]
            if sort_by:
                cmd += ["--sort-by", sort_by]
            p = run(cmd, timeout=300)
            rows = list(csv.DictReader(io.StringIO(p.stdout)))
            for r in rows:
                ref = (r.get("ref") or "").strip()
                title = (r.get("title") or "").lower()
                hay = ref.lower() + " " + title
                if "/" not in ref or ref in seen:
                    continue
                if re.search(r"siseases|sistem|sisal|sisarasa", hay):
                    continue
                if not re.search(r"square|packing|boxed|sis\b", hay):
                    continue
                seen.add(ref)
                out.append({"kind": "dataset", "ref": ref, "stamp": r.get("lastUpdated", ""),
                            "size": int(r.get("size") or 0) if str(r.get("size", "")).isdigit() else 0})
            if len(rows) < 20:
                break
    return out


def dataset_files(k: str, ref: str) -> list[tuple[str, int]]:
    files, token = [], None
    for _ in range(50):
        cmd = [k, "datasets", "files", ref, "--page-size", "200", "--csv"]
        if token:
            cmd += ["--page-token", token]
        p = run(cmd, timeout=300)
        text = p.stdout
        m = re.search(r"Next Page Token = (\S+)", text)
        token = m.group(1) if m else None
        body = "\n".join(ln for ln in text.splitlines() if not ln.startswith("Next Page Token"))
        for r in csv.DictReader(io.StringIO(body)):
            name = r.get("name")
            if name:
                try:
                    files.append((name, int(r.get("size") or 0)))
                except ValueError:
                    files.append((name, 0))
        if not token:
            break
    return files


# ----------------------------------------------------------------------------- download
def fetch_source(k: str, src: dict, raw: Path, state: dict, force: bool) -> tuple[Path, list[Path]]:
    key = f"{src['kind']}:{src['ref']}"
    dest = (ROOT / src["ref"]) if src["kind"] == "local" else raw / src["kind"] / src["ref"].replace("/", "__")
    prev = state.get(key, {})
    if not force and prev.get("stamp") == src["stamp"] and dest.exists():
        return dest, []                                  # unchanged since last sweep
    dest.mkdir(parents=True, exist_ok=True)
    if src["kind"] == "notebook":
        cmd = [k, "kernels", "output", src["ref"], "-p", str(dest), "-o", "-q",
               "--file-pattern", r".*\.(csv|json|npy|npz|gz|zip|txt|tsv|jsonl)$"]
    elif src["kind"] == "dataset":
        # one zipped download per dataset: a handful of API calls instead of two per file
        cmd = [k, "datasets", "download", "-d", src["ref"], "-p", str(dest), "-o", "-q", "--unzip"]
    elif src["kind"] == "github":
        url = f"https://github.com/{src['ref']}.git"
        if (dest / ".git").exists():
            cmd = ["git", "-C", str(dest), "pull", "--ff-only", "-q"]
        else:
            shutil.rmtree(dest, ignore_errors=True)
            cmd = ["git", "clone", "--depth", "1", "-q", url, str(dest)]
    else:                                            # local folder: nothing to fetch
        state[key] = {"stamp": src["stamp"], "fetched": dt.datetime.now().isoformat()}
        return dest, [p for p in dest.rglob("*") if p.is_file()]
    complete = kaggle_call(cmd) if src["kind"] != "github" else run(cmd, timeout=3600).returncode == 0
    for p in dest.rglob("*"):                       # binaries are never needed (never executed either)
        if p.is_file() and p.suffix.lower() in {".exe", ".dll", ".so", ".whl", ".dylib"}:
            p.unlink(missing_ok=True)
    complete = complete and any(p.is_file() for p in dest.rglob("*"))
    if complete:                                     # only a fully fetched source is skipped next time
        state[key] = {"stamp": src["stamp"], "fetched": dt.datetime.now().isoformat()}
    else:
        log(f"[MISS] {src['kind']} {src['ref']} (sera retente au prochain passage)")
    changed = [p for p in dest.rglob("*") if p.is_file()]
    return dest, changed


RATE_LOCK = None


def kaggle_call(cmd, tries: int = 6) -> bool:
    """Run a Kaggle CLI call; the CLI exits 0 even on HTTP 429, so read its output and
    back off for minutes (the quota refills slowly)."""
    for attempt in range(tries):
        try:
            p = run(cmd, timeout=3600)
        except subprocess.TimeoutExpired:
            continue
        out = (p.stdout or "") + (p.stderr or "")
        if "429" in out or "Too Many Requests" in out or "rate limited" in out:
            wait = 60 * (attempt + 1)
            log(f"   [429 ] limite Kaggle, attente {wait} s")
            time.sleep(wait)
            continue
        return p.returncode == 0 and "error" not in out.lower()[:200]
    return False


def with_retries(fn, tries: int = 6) -> bool:
    """Retry with exponential backoff."""
    for attempt in range(tries):
        try:
            if fn():
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3 * 2 ** attempt)
    return False


# ----------------------------------------------------------------------------- extraction
NUM = (int, float)


def _corners_to_triple(corners):
    if not isinstance(corners, (list, tuple)) or len(corners) != 4:
        return None
    xs, ys = [], []
    for pt in corners:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        if not (isinstance(pt[0], NUM) and isinstance(pt[1], NUM)):
            return None
        xs.append(float(pt[0]))
        ys.append(float(pt[1]))
    cx = 0.25 * sum(xs)
    cy = 0.25 * sum(ys)
    ang = math.atan2(ys[1] - ys[0], xs[1] - xs[0])
    return [cx, cy, ang]


def _triples(obj):
    """obj looks like a layout? -> (m, 3) float array or None."""
    if isinstance(obj, dict):
        keys = {kk.lower(): kk for kk in obj}
        kc = keys.get("centers") or keys.get("positions")
        ka = keys.get("angles") or keys.get("thetas") or keys.get("rotations")
        if kc and ka and isinstance(obj[kc], list) and isinstance(obj[ka], list):
            cs, ans = obj[kc], obj[ka]
            if 2 <= len(cs) <= 1000 and len(cs) == len(ans):
                try:
                    arr = np.asarray([[float(c[0]), float(c[1]), float(a)] for c, a in zip(cs, ans)], dtype=np.float64)
                    return arr
                except (TypeError, ValueError, IndexError):
                    pass
        if isinstance(obj.get("squares"), list):
            arr = _triples(obj["squares"])
            if arr is not None:
                return arr
    if isinstance(obj, list) and 2 <= len(obj) <= 1000:
        first = obj[0]
        if isinstance(first, (list, tuple)) and len(first) >= 3 and all(isinstance(v, NUM) for v in first[:3]):
            try:
                arr = np.asarray([[float(r[0]), float(r[1]), float(r[2])] for r in obj], dtype=np.float64)
                return arr
            except (TypeError, ValueError, IndexError):
                return None
        if isinstance(first, (list, tuple)) and len(first) == 4 and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in first):
            rows = []
            for item in obj:
                tr = _corners_to_triple(item)
                if tr is None:
                    rows = []
                    break
                rows.append(tr)
            if rows:
                return np.asarray(rows, dtype=np.float64)
        if isinstance(first, dict):
            keys = {kk.lower(): kk for kk in first}
            if "corners" in keys:
                rows = []
                kc = keys["corners"]
                for r in obj:
                    tr = _corners_to_triple(r.get(kc) if isinstance(r, dict) else None)
                    if tr is None:
                        rows = []
                        break
                    rows.append(tr)
                if rows:
                    return np.asarray(rows, dtype=np.float64)
            kx, ky = keys.get("x") or keys.get("cx"), keys.get("y") or keys.get("cy")
            ka = keys.get("angle") or keys.get("theta") or keys.get("a") or keys.get("rot") or keys.get("deg") or keys.get("angle_deg")
            if kx and ky and ka:
                try:
                    arr = np.asarray([[float(r[kx]), float(r[ky]), float(r[ka])] for r in obj], dtype=np.float64)
                    if "deg" in ka.lower():
                        arr[:, 2] = np.deg2rad(arr[:, 2])
                    return arr
                except (TypeError, ValueError, KeyError):
                    return None
            # Nested center: [x, y] or {"x": ..., "y": ...} + angle/theta
            kcen = keys.get("center") or keys.get("pos") or keys.get("xy")
            if kcen and ka:
                try:
                    rows = []
                    for r in obj:
                        c = r[kcen]
                        if isinstance(c, dict):
                            x, y = float(c["x"]), float(c["y"])
                        else:
                            x, y = float(c[0]), float(c[1])
                        rows.append([x, y, float(r[ka])])
                    arr = np.asarray(rows, dtype=np.float64)
                    if "deg" in ka.lower():
                        arr[:, 2] = np.deg2rad(arr[:, 2])
                    return arr
                except (TypeError, ValueError, KeyError, IndexError):
                    return None
    return None


def walk_json(obj, out: list, depth: int = 0):
    if depth > 12:
        return
    arr = _triples(obj)
    if arr is not None:
        out.append(arr)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            walk_json(v, out, depth + 1)
    elif isinstance(obj, list) and len(obj) <= 200000:
        for v in obj:
            if isinstance(v, (dict, list)):
                walk_json(v, out, depth + 1)


def layouts_from_csv_text(text: str, delimiter: str | None = None) -> list[np.ndarray]:
    first_nl = text.find("\n")
    first_line = text[:first_nl] if first_nl != -1 else text
    if delimiter is None:
        delimiter = "\t" if "\t" in first_line and "," not in first_line else ","
    rdr = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = [h.strip().lower() for h in next(rdr)]
    except StopIteration:
        return []
    def col(*names):
        for nm in names:
            if nm in header:
                return header.index(nm)
        return None
    cn, cx, cy = col("n", "puzzle", "puzzle_n", "n_squares"), col("x", "cx", "x_center"), col("y", "cy", "y_center")
    ca = col("angle", "theta", "a", "rot", "rotation", "angle_rad")
    cdeg = col("angle_deg", "deg", "degrees")
    if cn is None or cx is None or cy is None or (ca is None and cdeg is None):
        return []
    skip = {cn, cx, cy, ca, cdeg, col("id", "row_id"), col("square_id", "sid", "k", "i", "idx", "square")}
    num_like = set()
    key_cols = [i for i in range(len(header)) if i not in skip]
    groups: dict = {}
    for row in rdr:
        if len(row) < len(header):
            continue
        try:
            n = int(float(row[cn]))
            x, y = float(row[cx]), float(row[cy])
            a = float(row[ca]) if ca is not None else math.radians(float(row[cdeg]))
        except ValueError:
            continue
        key = (n,) + tuple(row[i] for i in key_cols if i not in num_like)
        groups.setdefault(key, []).append((x, y, a))
    out = []
    for key, rows in groups.items():
        n = key[0]
        if len(rows) == n:
            out.append(np.asarray(rows, dtype=np.float64))
        elif len(rows) > n and len(rows) % n == 0:        # several layouts concatenated
            arr = np.asarray(rows, dtype=np.float64)
            out.extend(arr[i:i + n] for i in range(0, len(rows), n))
    if not out and key_cols:                               # variant columns are per-square data
        return layouts_from_csv_text(_drop_cols(text, key_cols, delimiter=delimiter), delimiter=delimiter)
    return out


def _drop_cols(text: str, cols: list[int], delimiter: str = ",") -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delimiter)
    for row in csv.reader(io.StringIO(text), delimiter=delimiter):
        w.writerow([v for i, v in enumerate(row) if i not in cols])
    return buf.getvalue()


def layouts_from_bytes(name: str, data: bytes, depth: int = 0) -> list[np.ndarray]:
    ext = Path(name).suffix.lower()
    if depth > 3 or ext in NEVER:
        return []
    try:
        if ext == ".gz":
            return layouts_from_bytes(name[:-3], gzip.decompress(data), depth + 1)
        if ext == ".zip":
            out = []
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if info.file_size <= MAX_FILE and Path(info.filename).suffix.lower() not in NEVER:
                        out += layouts_from_bytes(info.filename, zf.read(info), depth + 1)
            return out
        if ext in (".npy", ".npz"):
            obj = np.load(io.BytesIO(data), allow_pickle=False)
            by_key = {}
            arrays = []
            if hasattr(obj, "files"):
                for f in obj.files:
                    try:
                        a = obj[f]
                    except ValueError:
                        continue
                    by_key[f] = a
                    arrays.append(a)
                obj.close()
            else:
                arrays = [obj]
            out = []
            poses = by_key.get("poses")
            lengths = by_key.get("lengths")
            if (isinstance(poses, np.ndarray) and isinstance(lengths, np.ndarray)
                    and poses.ndim == 2 and poses.shape[1] >= 3
                    and lengths.ndim == 1 and len(lengths) > 0
                    and np.all(lengths > 0) and int(lengths.sum()) == poses.shape[0]):
                splits = np.cumsum(lengths[:-1], dtype=np.int64)
                for chunk in np.split(poses[:, :3], splits):
                    if 2 <= len(chunk) <= 1000:
                        out.append(np.asarray(chunk, dtype=np.float64))
            for a in arrays:
                if not isinstance(a, np.ndarray) or not np.issubdtype(a.dtype, np.number):
                    continue
                if a.ndim == 2 and a.shape[1] >= 3 and 2 <= a.shape[0] <= 1000:
                    out.append(np.asarray(a[:, :3], dtype=np.float64))
                elif a.ndim == 2 and a.shape[0] == 3 and 4 <= a.shape[1] <= 1000:
                    out.append(np.asarray(a.T, dtype=np.float64))
                elif a.ndim == 3 and a.shape[2] >= 3 and 2 <= a.shape[1] <= 1000:
                    out.extend(np.asarray(a[i, :, :3], dtype=np.float64) for i in range(a.shape[0]))
            return out
        text = data.decode("utf-8", errors="replace")
        if ext == ".jsonl":
            out = []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except ValueError:
                    continue
                walk_json(obj, out)
            return out
        if ext == ".json" or text.lstrip()[:1] in "[{":
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
            if obj is not None:
                out = []
                if isinstance(obj, dict):                 # {"123": [[x,y,a],...], ...}
                    for kk, v in obj.items():
                        arr = _triples(v)
                        if arr is not None:
                            out.append(arr)
                if not out:
                    walk_json(obj, out)
                return out
        if ext in (".csv", ".txt", ".tsv"):
            return layouts_from_csv_text(text)
    except (OSError, ValueError, zipfile.BadZipFile, EOFError, KeyError) as e:
        log(f"   [skip] {name}: {e}")
    return []


def raw_side(arr: np.ndarray) -> float:
    h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    return float(max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(), (arr[:, 1] + h).max() - (arr[:, 1] - h).min()))


def interpretations(arr: np.ndarray):
    yield arr
    if np.abs(arr[:, 2]).max() > 2 * math.pi + 1e-9 or (np.abs(arr[:, 2]).max() > 1.6 and
                                                          np.all(np.abs(arr[:, 2] - np.round(arr[:, 2])) < 1e-9)):
        d = arr.copy()
        d[:, 2] = np.deg2rad(d[:, 2])
        yield d


# ----------------------------------------------------------------------------- main sweep
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--solutions-dir", type=Path, default=ROOT / "solutions")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "public_watch")
    ap.add_argument("--no-notebooks", action="store_true")
    ap.add_argument("--no-datasets", action="store_true")
    ap.add_argument("--no-github", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download even unchanged sources")
    ap.add_argument("--rescan", action="store_true", help="re-extract every downloaded file")
    ap.add_argument("--downloads", type=int, default=2, help="parallel downloads (Kaggle rate-limits beyond ~2)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="parallel validations")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--auto-submit", action="store_true")
    ap.add_argument("--drive-dir", type=str, default=None)
    args = ap.parse_args()

    k = kaggle_bin()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    state_f = args.raw_dir / "_state.json"
    state = json.loads(state_f.read_text(encoding="utf-8")) if state_f.exists() else {}
    seen_f = args.raw_dir / "_seen_files.json"
    seen = {} if args.rescan or not seen_f.exists() else json.loads(seen_f.read_text(encoding="utf-8"))

    t0 = time.time()
    sources = []
    if not args.no_notebooks:
        nb = list_notebooks(k)
        log(f"[DISC] {len(nb)} notebooks publics")
        sources += nb
    if not args.no_datasets:
        ds = list_datasets(k)
        known = {d["ref"] for d in ds}
        ds += [{"kind": "dataset", "ref": r, "stamp": ""} for r in EXTRA_DATASETS if r not in known]
        log(f"[DISC] {len(ds)} datasets publics lies a la competition")
        sources += ds
    if not args.no_github:
        for repo in GITHUB_REPOS:
            head = run(["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"], timeout=120).stdout.split()
            sources.append({"kind": "github", "ref": repo, "stamp": head[0] if head else ""})
        log(f"[DISC] {len(GITHUB_REPOS)} depots GitHub cites sur le forum")
    for d in LOCAL_DIRS:
        p = ROOT / d
        if p.is_dir():
            sig = str(sum(f.stat().st_mtime_ns for f in p.rglob("*") if f.is_file()))
            sources.append({"kind": "local", "ref": d, "stamp": sig})

    # 1. incremental downloads
    fetched = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.downloads) as ex:
        futs = {ex.submit(fetch_source, k, s, args.raw_dir, state, args.force): s for s in sources}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            try:
                dest, changed = fut.result()
                fetched[f"{s['kind']}:{s['ref']}"] = dest
                if changed:
                    log(f"[GET ] {s['kind']:<8} {s['ref']}: {len(changed)} fichiers")
            except Exception as e:  # one bad source must not stop the sweep
                log(f"[ERR ] {s['ref']}: {e!r}")
    state_f.write_text(json.dumps(state, indent=1), encoding="utf-8")

    # 2. extraction (every data file not yet scanned at this size/mtime) + raw prefilter
    L_now = stored_L(args.solutions_dir)
    best_cand: dict[int, list] = {}
    n_layouts = n_files = 0
    for key, dest in fetched.items():
        for p in sorted(dest.rglob("*")):
            if not p.is_file() or p.suffix.lower() in NEVER or p.suffix.lower() not in DATA_EXT:
                continue
            sig = f"{p.stat().st_size}:{int(p.stat().st_mtime)}"
            rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            if seen.get(rel) == sig:
                continue
            seen[rel] = sig
            n_files += 1
            try:
                layouts = layouts_from_bytes(p.name, p.read_bytes())
            except MemoryError:
                continue
            for arr in layouts:
                n = len(arr)
                if not (1 <= n <= 1000) or not np.all(np.isfinite(arr)):
                    continue
                n_layouts += 1
                for cand in interpretations(arr):
                    Lr = raw_side(cand)
                    # 1e-7 margin: skip undilated twins of our own (2e-9 dilated) solutions
                    if Lr < L_now[n] - 1e-7 and Lr >= math.sqrt(n) - 1e-7:
                        lst = best_cand.setdefault(n, [])
                        if len(lst) < 4 or Lr < lst[-1][0]:
                            lst.append((Lr, cand, f"{key.replace(':', ' ')} ({p.name})"))
                            lst.sort(key=lambda t: t[0])
                            del lst[4:]
    seen_f.write_text(json.dumps(seen), encoding="utf-8")
    log(f"[SCAN] {n_files} fichiers lus, {n_layouts} agencements, {len(best_cand)} puzzles avec un candidat brut meilleur")

    # 3. strict validation of the best raw candidate per puzzle (then the next ones are moot)
    def certify(n):
        old = L_now[n]
        msg, src = "", ""
        for Lr, arr, src in best_cand[n]:            # best raw first; next ones if rejected
            for scale in (0.0, 2e-9, 5e-9):
                ok, newL, msg = save_atomic_json(args.solutions_dir, n, arr, method="public_watch",
                                                 safety_scale=scale, source=f"Kaggle public {src}")
                if ok:
                    return n, old, newL, src, "ok"
                if "Rejected" not in msg:
                    break
            if "No strict improvement" in msg:
                break
        return n, old, old, src, msg

    gain = 0.0
    wins = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, old, newL, src, msg in ex.map(certify, sorted(best_cand)):
            if newL < old - 1e-9:
                g = puzzle_score(n, old) - puzzle_score(n, newL)
                gain += g
                wins.append((n, old, newL, src))
                log(f"[WIN ] n={n:4d} L {old:.9f} -> {newL:.9f} (+{g:.7f}) <- {src}")
            else:
                log(f"[ -- ] n={n:4d} candidat rejete: {msg[:90]}")
    if wins:
        c = propagate_closures_on_dir(args.solutions_dir)
        log(f"[CLOS] fermetures: +{c}")
    report = {"at": dt.datetime.now().isoformat(), "sources": len(sources), "files_scanned": n_files,
              "layouts": n_layouts, "wins": [{"n": n, "old": o, "new": nl, "source": s} for n, o, nl, s in wins],
              "direct_gain": gain, "seconds": round(time.time() - t0)}
    (args.raw_dir / f"report_{dt.datetime.now():%Y%m%d_%H%M}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"[DONE] {len(wins)} puzzles ameliores, gain direct +{gain:.7f} en {report['seconds']} s")

    # 4. certified merge (+ optional submit / Drive sync)
    if wins and not args.no_merge:
        out_dir = ROOT / "build" / "public_watch"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv, score, _ = merge_solutions(args.solutions_dir, out_dir, None, 1e-9, out_dir / "merge_summary.json")
        log(f"[MERG] {out_csv} | score certifie {score:.7f}")
        for old in sorted(out_dir.glob("submission_*.csv"), key=lambda q: q.stat().st_mtime)[:-2]:
            old.unlink(missing_ok=True)
        if args.drive_dir and Path(args.drive_dir).is_dir():
            run([sys.executable, str(SRC / "upload_to_drive.py"), "--local-dir", args.drive_dir,
                 str(args.solutions_dir), str(out_csv), str(out_dir / "merge_summary.json")])
            log(f"[SYNC] Drive: {args.drive_dir}")
        if args.auto_submit:
            p = run([k, "competitions", "submit", "-c", COMP, "-f", str(out_csv),
                     "-m", f"Per-puzzle merge incl. public sources, strict local validation ({score:.6f})"])
            log("[KAGL] soumis" if p.returncode == 0 else f"[KAGL] echec: {p.stderr.strip()[-200:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

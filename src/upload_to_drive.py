#!/usr/bin/env python3
"""
upload_to_drive.py — Idempotent Parallel Google Drive Sync for Team Folders

Uploads or updates in-place:
  - Scripts into 05_Code_Scripts_Et_Baseline/
  - Validated atomic n_XXXX.json and merged submission CSV into 04_Submissions_Et_Solutions_Par_N/

Checks existing files in the target Drive folder first so re-runs update existing IDs
without ever creating duplicates.

Two transports:
  --folder-id ID   : `gdrive` CLI (devbox environment)
  --local-dir DIR  : Google Drive for desktop mount (e.g. on Windows
                     "G:/Mon Drive/Kaggle - Squares in Squares/04_Submissions_Et_Solutions_Par_N");
                     a file is copied only when missing or different.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def list_drive_folder(folder_id: str) -> Dict[str, str]:
    proc = subprocess.run(
        ["gdrive", "readonly", "ls", folder_id, "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout or "[]")
    return {item["name"]: item["id"] for item in items}


import time


def upload_or_update_one(
    local_path: Path,
    folder_id: str,
    existing: Dict[str, str],
    max_retries: int = 4,
) -> Tuple[str, str, bool]:
    name = local_path.name
    if name in existing:
        cmd = ["gdrive", "mutate", "update", existing[name], str(local_path)]
        action = "updated"
    else:
        cmd = ["gdrive", "mutate", "upload", str(local_path), "--parent", folder_id]
        action = "uploaded"

    last_err = ""
    for attempt in range(max_retries):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return name, action, True
        last_err = proc.stderr.strip()
        time.sleep(0.6 * (2 ** attempt))
    return name, f"ERROR: {last_err}", False


def sync_files(files: List[Path], folder_id: str, workers: int = 8) -> Tuple[int, int]:
    existing = list_drive_folder(folder_id)
    ok = 0
    fail = 0
    total = len(files)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(upload_or_update_one, p, folder_id, existing) for p in files]
        for fut in concurrent.futures.as_completed(futs):
            name, msg, success = fut.result()
            if success:
                ok += 1
                if total >= 50 and ok % 100 == 0:
                    print(f"  [PROGRESS] {ok}/{total} synced...", flush=True)
            else:
                fail += 1
                print(f"  [FAIL] {name}: {msg}", file=sys.stderr, flush=True)
    return ok, fail


def sync_files_local(files: List[Path], dest_dir: Path) -> Tuple[int, int, int]:
    if not dest_dir.is_dir():
        raise SystemExit(f"Destination folder not found: {dest_dir}")
    copied = unchanged = fail = 0
    for p in files:
        dst = dest_dir / p.name
        try:
            if dst.exists() and filecmp.cmp(p, dst, shallow=False):
                unchanged += 1
                continue
            tmp = dest_dir / f".{p.name}.partial"
            shutil.copyfile(p, tmp)
            tmp.replace(dst)
            copied += 1
        except OSError as e:
            fail += 1
            print(f"  [FAIL] {p.name}: {e}", file=sys.stderr, flush=True)
    return copied, unchanged, fail


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload files to a Google Drive folder idempotently")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--folder-id", help="Drive folder id (gdrive CLI transport)")
    dest.add_argument("--local-dir", type=Path, help="Mounted Drive folder (Drive for desktop)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    resolved: List[Path] = []
    for p in args.files:
        if p.is_dir():
            resolved.extend(sorted(p.glob("n_*.json")))
        elif p.exists():
            resolved.append(p)

    if args.local_dir is not None:
        print(f"[SYNC] Copying {len(resolved)} files to {args.local_dir}...")
        copied, unchanged, fail = sync_files_local(resolved, args.local_dir)
        print(f"[SYNC DONE] Copied: {copied}, Unchanged: {unchanged}, Failed: {fail}")
        return 0 if fail == 0 else 1

    print(f"[SYNC] Syncing {len(resolved)} files to Drive folder {args.folder_id} (workers={args.workers})...")
    ok, fail = sync_files(resolved, args.folder_id, workers=args.workers)
    print(f"[SYNC DONE] Success: {ok}/{len(resolved)}, Failed: {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

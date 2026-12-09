#!/usr/bin/env python3
"""Recover interrupted range downloads, verify archives, and finalize the subset."""
import argparse
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from phase2_prepare import ROOT, digest, read, save


def main(wait):
    records = read(ROOT / "phase2/final-ranges.json")
    deadline = time.monotonic() + 1200
    while True:
        missing = []
        for row in records:
            original = ROOT / row["file"]
            if original.exists() and original.stat().st_size == row["total_bytes"]:
                continue
            for chunk in row["chunks"]:
                path = ROOT / chunk["path"]
                if not path.is_file() or path.stat().st_size != chunk["end"]-chunk["start"]+1:
                    missing.append(chunk["path"])
        if not missing:
            break
        save(ROOT / "phase2/data_preparation_status.json", {"stage": "waiting_for_ranges", "missing_ranges": len(missing)})
        if not wait or time.monotonic() > deadline:
            raise RuntimeError(f"{len(missing)} ranges are incomplete; finish the download before finalizing")
        print(f"Waiting for {len(missing)} remaining download ranges", flush=True)
        time.sleep(10)
    for row in records:
        original = ROOT / row["file"]
        if original.stat().st_size == row["total_bytes"] and digest(original) == row["sha256"]:
            continue
        if original.stat().st_size != row["prefix_bytes"]:
            raise ValueError(f"Unexpected original prefix length: {original}")
        with tempfile.NamedTemporaryFile(dir=original.parent, prefix=original.name+".assembled-", delete=False) as target:
            tmp = Path(target.name)
            with original.open("rb") as prefix:
                shutil.copyfileobj(prefix, target)
            for chunk in row["chunks"]:
                with (ROOT / chunk["path"]).open("rb") as source:
                    shutil.copyfileobj(source, target)
        if tmp.stat().st_size != row["total_bytes"] or digest(tmp) != row["sha256"]:
            tmp.unlink()
            raise ValueError(f"Assembled archive failed size/SHA-256 verification: {original}")
        tmp.replace(original)
        print(f"Assembled and verified {original.name}", flush=True)
    stages = [
        ("verify_and_unpack", ["phase2_unpack.py"]),
        ("audit", ["phase2_prepare.py", "audit"]),
        ("dataset_figures", ["phase2_plot_dataset.py"]),
        ("report", ["phase2_report.py"]),
    ]
    for stage, command in stages:
        save(ROOT / "phase2/data_preparation_status.json", {"stage": stage, "status": "running"})
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / command[0]), *command[1:]], cwd=ROOT, check=True)
    audit = read(ROOT / "phase2/dataset_audit.json")
    if audit["summary"]["ready"] != 360:
        raise RuntimeError("Final video audit is incomplete")
    save(ROOT / "phase2/data_preparation_status.json", {"status": "complete", "ready_videos": 360})
    print("Verified and prepared all 360 selected videos", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    with (ROOT / "phase2/.data-finalize.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.wait)

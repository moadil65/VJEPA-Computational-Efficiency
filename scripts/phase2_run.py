#!/usr/bin/env python3
"""Run the prepared Phase 2 experiment, resuming valid extraction tasks."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from phase2_prepare import ROOT, read, save


def main(args):
    import torch
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("This process has no visible MPS GPU. Run the prepared command from a regular macOS Terminal where the Phase 1 MPS benchmark succeeded.")
    manifest = read(ROOT / "phase2/subset.json")
    while True:
        missing = [r["video_id"] for r in manifest["videos"] if not (ROOT / r["video_path"]).is_file()]
        if not missing:
            break
        if not args.wait_for_data:
            raise RuntimeError(f"{len(missing)} selected clips are still missing; finish retrieval or add --wait-for-data")
        save(ROOT / "phase2/pipeline_status.json", {"status": "waiting_for_data", "device": args.device,
                                                   "present": 360-len(missing), "expected": 360})
        print(f"Waiting for retrieval: {360-len(missing)}/360 selected videos present", flush=True)
        time.sleep(15)
    scripts = ROOT / "scripts"
    extraction = ROOT / "phase2/results" / args.device
    # Early CPU checks used a partial media audit; keep them separate from a full run.
    smoke = ROOT / "phase2/results" / ("smoke-mps" if args.device == "mps" else "smoke-cpu-full")
    probes = ROOT / "phase2/results" / ("probes" if args.device == "mps" else "probes-cpu")
    stages = [
        ("environment", ["inspect_environment.py", "--output", "phase2/environment-terminal.json"]),
        ("audit", ["phase2_prepare.py", "audit"]),
        ("dataset_figures", ["phase2_plot_dataset.py"]),
        ("smoke", ["phase2_extract.py", "--device", args.device, "--smoke", "--output", str(smoke)]),
        ("extraction", ["phase2_extract.py", "--device", args.device, "--output", str(extraction)]),
        ("probes", ["phase2_probes.py", "--extraction", str(extraction), "--output", str(probes)]),
        ("analysis", ["phase2_analyze.py", "--probes", str(probes)]),
        ("report", ["phase2_report.py", "--extraction", str(extraction), "--probes", str(probes)]),
    ]
    for name, command in stages:
        save(ROOT / "phase2/pipeline_status.json", {"status": "running", "stage": name, "device": args.device,
                                                   "updated_local": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        print(f"\nPhase 2: {name}", flush=True)
        try:
            subprocess.run([sys.executable, "-u", str(scripts / command[0]), *command[1:]],
                           cwd=ROOT, env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"), check=True)
        except subprocess.CalledProcessError:
            save(ROOT / "phase2/pipeline_status.json", {"status": "failed", "stage": name, "device": args.device})
            subprocess.run([sys.executable, str(scripts / "phase2_report.py"), "--extraction", str(extraction), "--probes", str(probes)], cwd=ROOT)
            raise
    save(ROOT / "phase2/pipeline_status.json", {"status": "complete", "device": args.device})
    print("Phase 2 completed; see PHASE2_FINDINGS.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--wait-for-data", action="store_true")
    args = parser.parse_args()
    with (ROOT / "phase2/.pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)

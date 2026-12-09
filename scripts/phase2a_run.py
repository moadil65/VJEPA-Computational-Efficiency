#!/usr/bin/env python3
"""One-command isolated Phase 2A preparation or MPS experiment."""
import argparse
import fcntl
import subprocess
import sys
import time

from phase2a_common import BASE,ROOT,save,verify_original_files


def environment():
    import torch
    return {"mps_available":torch.backends.mps.is_available(),"mps_built":torch.backends.mps.is_built(),
            "torch":str(torch.__version__),"automatic_cpu_fallback":False,
            "observed_local":time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def run_stage(stage, script):
    save(BASE/"pipeline_status.json",{"status":"running","stage":stage})
    logs=BASE/"logs";logs.mkdir(exist_ok=True)
    with (logs/f"{stage}.log").open("a") as log:
        log.write(f"\nStarted {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n");log.flush()
        with subprocess.Popen([sys.executable,"-u",str(ROOT/"scripts"/script)],cwd=ROOT,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as process:
            for line in process.stdout:
                print(line,end="",flush=True);log.write(line);log.flush()
            result=process.wait()
        if result:raise RuntimeError(f"Stage {stage} failed (exit {result}); see {logs/f'{stage}.log'}")


def main(prepare_only=False):
    verify_original_files()
    try:
        run_stage("prepare","phase2a_prepare.py")
        observed=environment();save(BASE/"validation/environment.json",observed)
        if prepare_only:
            save(BASE/"pipeline_status.json",{"status":"prepared; GPU experiment not run"})
        else:
            if not observed["mps_available"]:
                raise RuntimeError("MPS unavailable in this process. No CPU fallback or accuracy results were produced. Run this same command in your GPU-enabled macOS Terminal.")
            for stage,script in (("extract_validate","phase2a_extract.py"),("probes_evaluate","phase2a_evaluate.py"),("failure_analysis","phase2a_analyze.py")):
                run_stage(stage,script)
            save(BASE/"pipeline_status.json",{"status":"complete"})
    except (Exception,KeyboardInterrupt) as exc:
        save(BASE/"pipeline_status.json",{"status":"interrupted" if isinstance(exc,KeyboardInterrupt) else "blocked or failed","error":repr(exc)})
        raise
    finally:
        from phase2a_report import write_report
        write_report()
        save(BASE/"validation/original_files_preserved.json",verify_original_files())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true",help="Prepare/validate the 90-video subset without GPU inference")
    args=parser.parse_args()
    BASE.mkdir(exist_ok=True)
    with (BASE/".run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.prepare)

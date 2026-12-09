#!/usr/bin/env python3
"""Write Phase 2A findings without turning estimates/software tests into results."""
from pathlib import Path
import time

from phase2a_common import BASE,BUDGETS,EXTRACTION,PROBES,ROOT,digest,pilot_inputs,read,verify_original_files


def optional(path, default=None):
    return read(path) if Path(path).is_file() else default


def write_report():
    manifest,audit=pilot_inputs()
    protected=verify_original_files()
    state=optional(BASE/"pipeline_status.json",{"status":"prepared; GPU experiment not run"})
    progress=optional(EXTRACTION/"progress.json",{"completed":0,"failed":0})
    valid=optional(EXTRACTION/"validation.json",{})
    result=optional(PROBES/"metrics.json")
    checks=optional(PROBES/"artifact_checks.json",{})
    if result and (result.get("evidence_kind")!="measured_mps" or not checks or
        any(not (PROBES/name).is_file() or digest(PROBES/name)!=sha for name,sha in checks.get("files",{}).items())):
        result=None
    analysis=optional(PROBES/"failure_analysis.json") if result else None
    if analysis and analysis.get("metrics_sha256")!=digest(PROBES/"metrics.json"):analysis=None
    environment=optional(BASE/"validation/environment.json",{})
    software=optional(BASE/"validation/software_checks.json",{})
    original_gpu = ROOT/"results-mps-terminal/summary.json"
    gpu_rows = read(original_gpu) if original_gpu.is_file() else read(ROOT/"evidence/phase1_mps.json")["measurements"]
    phase1={r["frames"]:r["median_forward_s"] for r in gpu_rows if r["status"]=="success"}
    class_rows="\n".join(f"| {c['label']} | {c['official_label']} | {c['template']} | 10 | 5 | 15 |" for c in manifest["protocol"]["classes"])
    repetitions={b:{"videos":sum(r["decoded_frames"]<b for r in audit["videos"]),
                    "positions":sum(max(0,b-r["decoded_frames"]) for r in audit["videos"])} for b in BUDGETS}
    repeat_rows="\n".join(f"| {b} | {repetitions[b]['videos']}/90 | {repetitions[b]['positions']} |" for b in BUDGETS)
    estimates="\n".join(f"| {b} | {phase1[b]:.3f} | {90*phase1[b]/60:.2f} |" for b in BUDGETS)
    measured_rows=[]
    for b in (64,32,16,8):
        if result:
            m=result["metrics"][str(b)];diff=result["comparisons_to_64"][str(b)]["accuracy_loss_pp"];peak=m["sampled_peak_memory"]
            measured_rows.append(f"| {b} | {m['correct']}/30 ({100*m['top1_accuracy']:.2f}%) | {diff:+.2f} pp | {m['encoder_s']['median']:.3f} | {m['measured_video_to_embedding_s']['mean']:.3f} | {m['estimated_video_to_class_mean_s']:.3f} | {peak['rss_bytes']/2**20:.1f} | {peak['mps_driver_bytes']/2**20:.1f} |")
        else:measured_rows.append(f"| {b} | Pending | {'Reference' if b==64 else 'Pending'} | Pending | Pending | Pending | Pending | Pending |")
    results_text="No Phase 2A action-recognition accuracy is claimed. Research embeddings, trained research probes and measured comparison plots await the local MPS run. Software fixtures are not research measurements."
    details="";figures="Accuracy plots and confusion matrices will be generated only from the 30 measured pilot-validation predictions per budget."
    failures="Preliminary failure analysis is implemented but awaits real predictions. No event-miss or accuracy-loss conclusion is inferred from frame counts alone."
    if result:
        results_text="All 360 embeddings were validated. Four independent heads were selected on training-only folds, frozen, and evaluated on the same 30 pilot-validation examples. The table contains measured encoder/video-to-embedding times; video-to-class time is explicitly an assembled estimate."
        details="\nPer-class measured accuracy (five validation videos each):\n\n| Class | 8 | 16 | 32 | 64 |\n| --- | ---: | ---: | ---: | ---: |\n"
        for c in range(6):details+=f"| {c} | "+" | ".join(f"{100*result['metrics'][str(b)]['per_class_accuracy'][c]:.1f}%" for b in BUDGETS)+" |\n"
        details+="\nTraining-only hyperparameters and uncertainty:\n\n"
        for b in BUDGETS:
            m=result["metrics"][str(b)];comp=result["comparisons_to_64"][str(b)]
            details+=f"- {b} frames: λ={m['selected_lambda']}; absolute-accuracy Wilson 95% interval {[round(100*v,2) for v in m['wilson_95_ci']]}; accuracy loss {comp['accuracy_loss_pp']:+.2f} pp, paired bootstrap interval {[round(v,2) for v in comp['paired_stratified_bootstrap_95_ci_pp']]} pp.\n"
        figures="\n\n".join(f"![{title}](phase2a/results/probes/{name})" for title,name in (
            ("Exploratory held-out accuracy","accuracy_by_frames.png"),("Accuracy and measured encoder cost","accuracy_efficiency.png"),
            ("Per-class accuracy","per_class_accuracy.png"),("Confusion matrices: five examples per true class","confusion_matrices.png")))
    if analysis:
        failures=""
        for b in (8,16,32):
            a=analysis["by_budget"][str(b)]
            ranked=sorted(a["per_class"],key=lambda r:r["accuracy_loss_pp"],reverse=True)
            failures+=f"- {b} frames: {a['lost_from_64']} examples correct at 64 became wrong; {a['gained_over_64']} wrong at 64 became correct. Largest signed class differences: "+"; ".join(f"{r['template']} ({r['accuracy_loss_pp']:+.1f} pp loss)" for r in ranked[:3])+".\n"
        failures+="\n`failure_analysis.json` includes length subgroups, confusions and exact sampling gaps. `failure_review.csv` and deterministic contact sheets queue paired regressions for qualitative review. A 64-frame prediction is a comparison, not ground truth. Gaps alone cannot establish that a critical event was missed; action-phase timestamps are absent. No reserved validation outcomes are used."
    complete=bool(result and analysis and valid.get("valid_embeddings")==360)
    text=f"""# Phase 2A — Exploratory action-recognition pilot

Updated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Status: **{'complete' if complete else state['status']}**.

The implementation is prepared for a local MPS run. This report separates measured preparation facts, historical timing estimates, software checks and actual experimental results.

## Preparation and isolation

The existing Phase 1/2 reports, README, scripts and frozen 360-video subset were reviewed before changes. The original files remain unchanged: {protected['protected_files']} pre-existing files pass the preservation snapshot. All new configuration, selection, reservations, caches, logs, embeddings, measurements and results are under `phase2a/`; this report is `PHASE2A_FINDINGS.md`. The original Phase 2 scripts/configuration/results were not edited.

Selection uses the existing Phase 2 IDs only, sorted numerically within class/split, then uniformly sampled without replacement with `random.Random(42)`. Class IDs follow the original six-class order; training is sampled before validation for each class. This fixes 60 training and 30 validation videos, 90 unique videos total. No ID is replaced based on length, availability or predictions.

| Pilot class | Official class | Action | Train | Pilot validation | Reserved validation |
| ---: | ---: | --- | ---: | ---: | ---: |
{class_rows}

The 90 unused validation IDs (15/class) are listed in `phase2a/reserved_validation.json`. They are disjoint from every pilot input and excluded from extraction, scoring, contact sheets and algorithm-development outcomes in this workflow. Unused training videos number 180. Parent metadata is referenced read-only. The unchanged full Phase 2 experiment still contains the reserved validation IDs; defer using those full-run outcomes until a later confirmatory protocol is frozen if their reserve status is to be retained.

## Measured dataset audit

All 90 pilot files decode and match the SHA-256 values in the parent audit. There are no exact-content duplicates crossing pilot splits. Actual decoded frame counts: {audit['summary']['frame_count_min']}–{audit['summary']['frame_count_max']}, median {audit['summary']['frame_count_median']:.1f}. These are data measurements, not action-recognition scores.

The original uniform rule is preserved independently at each budget: `np.linspace(0, N-1, B, dtype=np.int64)`, inclusive endpoints, integer flooring. Short clips repeat indices deterministically; empty clips fail. Exact indices, timestamps, unique counts and repeated counts are logged. There is no initial common padding to 64 frames.

| Budget | Videos requiring repeated indices | Total repeated positions |
| ---: | ---: | ---: |
{repeat_rows}

The 64-frame reference usually has fewer than 64 distinct observations. Nominal input length, distinct coverage and temporal spacing must be distinguished.

## Frozen model and execution

The exact existing `vjepa_common.py` encoder constructor, strict pretrained EMA load, official evaluation preprocessor and uniform sampler are reused. Model inputs and parameters remain FP32, batch size 1, 384×384. Encoder weights stay frozen in evaluation/inference mode. Final normalized tokens are copied to CPU and mean-pooled in FP32 into 768D vectors, matching Phase 1. CPU decoding, preprocessing, pooling and probe fitting are intentional; automatic CPU fallback for encoder operators is disabled.

MPS is mandatory; there is no CPU encoder mode in the pilot command. Most recent local preparation probe: MPS available `{environment.get('mps_available','not checked')}`. Phase 1 succeeded in the separate regular-Terminal context. If this process has no GPU, the run stops before creating research embeddings and leaves accuracy pending.

The first three training clips form a 12-task smoke gate; those valid vectors count toward the requested 360, avoiding duplicate research extraction. Every task uses atomic writes and retained per-attempt records. Reruns check video/embedding hashes, IDs, labels, official split, CV fold, code, checkpoint, protocol, runtime and device provenance. A changed fingerprint refuses incompatible caches. Invalid vectors are recomputed; fitting refuses partial extraction. Aligned bundles are four `[90,768]` arrays with IDs, labels, splits and folds. Genuine MPS evidence is required before evaluation.

## Linear probes and exploratory statistics

Four independent six-way softmax linear probes reuse the existing Phase 2 fitting and prediction functions. Five fixed stratified folds operate **only within the 60 training videos**: 48 fit / 12 inner validation per fold, or 8 / 2 per class. Fold assignments are generated anew for the pilot with seed 42. Normalization is fitted inside each fitting fold; final normalization uses the 60 training examples only.

Each budget selects λ from `[0.0001,0.001,0.01,0.1,1.0]` by total inner-CV correct predictions, with ties preferring larger λ. The objective, zero initialization, CPU float64 LBFGS optimizer, 300-iteration limit and tolerances match Phase 2. All four heads are selected and frozen before producing final pilot-validation predictions. Final outcomes never select normalization, regularization, iterations, checkpoints or frame sampling.

Top-1, per-class accuracy and true-row/predicted-column confusion matrices use exactly 30 pilot-validation videos, five per class. One video changes overall accuracy by 3.33 percentage points and its class accuracy by 20 points. Wilson intervals summarize absolute accuracy; 5,000 paired class-stratified bootstrap resamples (five examples per class, seed 42) summarize `accuracy64 - accuracyB`. Signed losses can be negative. With this sample size these intervals/comparisons are descriptive and exploratory, not robust significance or full-benchmark claims.

## Measured action results

{results_text}

Validated research embeddings: {valid.get('valid_embeddings',0)}/360. Extraction progress: {progress.get('completed',0)}/360; unresolved failures: {progress.get('failed',0)}.

| Frames | Measured top-1 | Loss vs 64 | Measured encoder median (s) | Measured video→embedding mean (s) | Estimated video→class mean (s) | Task RSS peak (MiB) | MPS driver peak (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(measured_rows)}
{details}

Encoder time is synchronized around one forward. Measured video→embedding latency includes independent decode, sampling, preprocessing, input transfer, encoder, output transfer, finite checks and pooling. Model startup, per-budget warmup and persistence are excluded. The CPU linear-head latency is measured separately in batch 1. Their mean sum is an **assembled estimate** of video→class latency, not a fused end-to-end stopwatch measurement.

RSS, MPS tensor allocation and driver allocation are sampled every 10 ms. Peaks include the task setup and first-use warmup where present; short spikes can be missed. Allocator caches persist across budgets, so dataset peaks do not isolate intrinsic per-budget memory. Unified-memory counters overlap and must not be added. Lifetime RSS is retained separately. Thermal state, power mode, filesystem cache and competing work are uncontrolled.

## Runtime estimate, not a Phase 2A measurement

| Frames | Historical Phase 1 MPS median (s/video) | Estimated encoder time for 90 videos (min) |
| ---: | ---: | ---: |
{estimates}

Estimated encoder-only total: **{sum(90*phase1[b] for b in BUDGETS)/60:.1f} minutes**. This extrapolates measured Phase 1 bowling-clip medians; it is not a measured pilot runtime and excludes decoding, warmup, probe fitting, I/O and sustained throttling.

## Graphs and preliminary failure analysis

{figures}

{failures}

The error review uses only pilot-validation outcomes and remains exploratory. Object/background shortcuts, final object states, center-crop exclusions, repeating short clips, mean pooling and refitting a separate probe at each budget can all affect results. Sampling gaps do not identify causal missed events. The reserved validation outcomes must not guide the proposed frame selector. No proposed sampling algorithm is implemented here.

## Implementation validation and command

Software-check status: `{software.get('status','pending')}`. Synthetic data, mocked operations and CPU software fixtures validate the implementation only; their scores never enter this report or research outputs. Parent preservation, exact subset membership, split/fold balance, reserved-ID exclusion, leakage controls, cache corruption handling and no-MPS failure behavior are checked separately from actual GPU execution.

From the VJEPA project directory, run this single command in the Terminal with MPS access:

```sh
.venv/bin/python scripts/phase2a_run.py
```

The command prepares/checks the frozen pilot, requires MPS, resumes and validates all 360 vectors, fits the four probes, evaluates 30 examples, creates correctly labeled figures/confusion matrices and the error-review queue, verifies preservation and updates this report. Progress: `phase2a/results/mps/progress.json`; stage status: `phase2a/pipeline_status.json`; retained logs: `phase2a/logs/`. Repeating the command resumes matching extraction and validated evaluation artifacts.
"""
    (ROOT/"PHASE2A_FINDINGS.md").write_text(text)
    print(ROOT/"PHASE2A_FINDINGS.md")


if __name__ == "__main__":
    write_report()

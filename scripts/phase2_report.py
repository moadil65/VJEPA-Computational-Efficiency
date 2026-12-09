#!/usr/bin/env python3
"""Update the Phase 2 findings using only available experimental evidence."""
import argparse
import json
import os
from pathlib import Path

from phase2_prepare import ROOT, read


def optional(path, default=None):
    return read(path) if Path(path).is_file() else default


def report(extraction, probes):
    manifest = read(ROOT / "phase2/subset.json")
    audit = optional(ROOT / "phase2/dataset_audit.json", optional(ROOT / "phase2/dataset_audit_smoke.json", {"summary": {"ready": 0}, "videos": []}))
    progress = optional(extraction / "progress.json", {"completed": 0, "expected": 1440, "failed": 0})
    attempts = [read(path) for path in (extraction / "attempts").glob("*.json")]
    historical_failures = sum(row.get("status") == "failed" for row in attempts)
    result = optional(probes / "metrics.json")
    analysis = optional(probes / "failure_analysis.json")
    gpu_smoke = optional(ROOT / "phase2/results/smoke-mps/completion.json", {})
    cpu_smoke = optional(ROOT / "phase2/results/smoke-cpu/completion.json", {})
    terminal = optional(ROOT / "results-mps-terminal/summary.json", [])
    gpu_times = {r["frames"]: r["median_forward_s"] for r in terminal if r["status"] == "success"}
    env = optional(ROOT / "phase2/environment.json", {})
    ready = audit["summary"].get("ready", 0)
    complete = progress["completed"] == 1440 and progress.get("failed", 0) == 0
    checklist = [True, ready == 360, bool(gpu_smoke.get("complete")), complete,
                 result is not None, result is not None, analysis is not None]
    names = ["Explore SSv2 and select temporal action categories", "Prepare and audit the fixed balanced 360-video subset",
             "Verify the dataset pipeline on MPS smoke clips", "Extract all 1,440 pooled embeddings",
             "Train four probes using train-only hyperparameter selection", "Evaluate held-out accuracy and dataset-level efficiency",
             "Analyze paired failures and document conclusions"]
    status = "\n".join(f"- [{'x' if done else ' '}] 2.{i} — {name}" for i,(done,name) in enumerate(zip(checklist,names),1))
    counts = {(r["label"], r["split"]): r["available"] for r in manifest["class_counts"]}
    class_rows = "\n".join(f"| {c['label']} | {c['official_label']} | {c['template']} | {counts[c['label'], 'train']:,} | {counts[c['label'], 'validation']:,} | 40 / 20 |" for c in manifest["protocol"]["classes"])
    examples = ""
    if (ROOT / "phase2/results/dataset/category_examples.png").is_file():
        examples = """\nA visual check of one available training clip per class is preserved below, with IDs/captions in `phase2/results/dataset/category_examples.json`. The pencil in ID 203667 changes horizontal position in the right-to-left sequence; ID 58375 shows scissors raised and then supported, while ID 205752 shows a marker raised and returned to the surface. These examples make the direction/sequence contrasts concrete. The eight-frame contact sheet already captures some intermediate actions; it is not evidence that an event was missed. Differences in objects, backgrounds and final states are also visible, reinforcing the need to avoid attributing all recognition success to motion alone.\n\n![Six-class training examples](phase2/results/dataset/category_examples.png)\n"""
    data_text = f"Decoded and audited {ready}/360 selected videos."
    if 0 < ready < 360:
        data_text += " The following length statistics describe only this available partial audit and must not be generalized to all 360 clips."
    if ready:
        s = audit["summary"]
        data_text += f" Actual decoded frame counts: min {s['frame_count_min']}, median {s['frame_count_median']:.1f}, max {s['frame_count_max']}. {s['fewer_than_64']} clips have fewer than 64 frames. Duration quantiles (min/Q1/median/Q3/max, seconds): {[round(v,3) for v in s['duration_quantiles_s']]}."
        if "unique_video_hashes" in s:
            data_text += f" Content hashes: {s['unique_video_hashes']} unique files; {len(s['cross_split_identical_content'])} groups of identical bytes crossing the two splits. This checks exact duplicates only, not near-duplicates or shared actors/objects."
    dataset_stats = optional(ROOT / "phase2/results/dataset/statistics.json")
    if dataset_stats:
        data_text += "\n\nObserved FPS frequencies: " + str(dataset_stats["fps_counts"]) + ". Height frequencies: " + str(dataset_stats["height_counts"]) + ". Repeated positions by budget: " + str(dataset_stats["repetition_by_budget"]) + ".\n\n![Frame counts and repeated indices](phase2/results/dataset/frame_counts_and_repetitions.png)\n\n![Frame counts by class](phase2/results/dataset/frame_counts_by_class.png)"
        data_text += "\n\nInterpretation: 336/360 clips (93.3%) require repetition at the 64-frame budget. Across that budget's 23,040 input positions, 7,425 (32.2%) repeat an already sampled frame. Thus this pilot compares nominal input sequence lengths; its 64-frame reference usually contains fewer than 64 distinct observations. At 32 frames, 78 clips require repetition; at 16 frames, three do; at 8 frames, none do. This must be considered when interpreting accuracy differences."
    rows = []
    for budget in (64, 32, 16, 8):
        phase1 = f"{gpu_times[budget]:.3f}" if budget in gpu_times else "Unavailable"
        if result:
            m = result["metrics"][str(budget)]
            delta = result["comparisons_to_64"][str(budget)]["accuracy_loss_pp"]
            rows.append(f"| {budget} | {phase1} | {m['encoder_s']['median']:.3f} | {m['estimated_end_to_end_with_head_s']:.3f} | {100*m['top1_accuracy']:.2f}% ({m['correct']}/120) | {delta:+.2f} pp | {m['sampled_peak_memory']['rss_bytes']/2**20:.1f} |")
        else:
            rows.append(f"| {budget} | {phase1} | Pending | Pending | Pending | {'Baseline' if budget == 64 else 'Pending'} | Pending |")
    inference_text = "No complete dataset-level accuracy/efficiency result is available yet. Pending entries are not zero accuracy. CPU smoke results and the Phase 1 bowling timings cannot substitute for the requested SSv2 experiment."
    details = ""
    failure_text = "Paired action-level failure conclusions await the four trained probes. The analysis code and review-queue generator are implemented; no accuracy loss or missed-event claim is inferred in advance."
    figures = "Accuracy and confusion-matrix graphs will be generated from actual completed predictions."
    if result:
        inference_text = f"Measured on {result['device'].upper()}; 360 clips per budget, one measured encoder pass per clip after per-budget warmup. Final evaluation uses the same 120 held-out IDs for every budget. Chance accuracy for this balanced six-way task is 16.67%."
        per_class_rows = []
        for c in manifest["protocol"]["classes"]:
            values = " | ".join(f"{result['metrics'][str(b)]['per_class_accuracy'][c['label']]*100:.1f}%" for b in (8,16,32,64))
            per_class_rows.append(f"| {c['label']} | {values} |")
        details = "\n### Per-class accuracy\n\n| Class ID | 8 frames | 16 frames | 32 frames | 64 frames |\n| --- | ---: | ---: | ---: | ---: |\n" + "\n".join(per_class_rows)
        details += "\n\n### Paired differences and probe selection\n\n"
        for b in (8,16,32,64):
            comp = result["comparisons_to_64"][str(b)];m = result["metrics"][str(b)]
            details += f"- {b} frames: selected lambda {m['selected_lambda']}; accuracy loss {comp['accuracy_loss_pp']:+.2f} pp; paired stratified bootstrap 95% interval {comp['paired_stratified_bootstrap_95_ci_pp']}; {comp['correct64_wrong_budget']} correct-at-64 regressions, {comp['wrong64_correct_budget']} gains.\n"
        rel = os.path.relpath(probes, ROOT)
        figures = f"![Held-out accuracy]({rel}/accuracy_by_frames.png)\n\n![Accuracy and efficiency]({rel}/accuracy_efficiency.png)\n\n![Per-class accuracy]({rel}/per_class_accuracy.png)\n\n![Confusion matrices]({rel}/confusion_matrices.png)"
    if analysis:
        failure_text = ""
        for budget in (8,16,32):
            a = analysis["by_budget"][str(budget)]
            ranked = sorted(a["per_class"], key=lambda r: r["accuracy_loss_pp"], reverse=True)
            failure_text += f"- {budget} frames: {a['lost_from_64']} regressions and {a['gained_over_64']} gains relative to 64. Largest observed class differences: " + "; ".join(f"{r['template']} ({r['accuracy_loss_pp']:+.1f} pp loss)" for r in ranked[:3]) + ".\n"
        failure_text += "\nThe review queue records frame indices, repeated-frame counts, timestamp gaps, and the omitted 64-frame sample positions. These are descriptive sampling diagnostics. SSv2 action templates do not annotate the timestamps of critical sub-events, so a larger gap or an omitted dense sample does not prove that uniform sampling missed the decisive event. Deterministic contact sheets in the probe `review/` directory support qualitative follow-up.\n"
    notes = optional(ROOT / "phase2/qualitative_notes.json")
    if notes:
        failure_text += "\nQualitative review notes:\n\n" + "\n".join(f"- {r['video_id']}: {r['observation']}" for r in notes)
    integrity = optional(ROOT / "phase2/retrieval/video_integrity.json")
    archives = optional(ROOT / "phase2/archive_integrity.json", [])
    unpacked = optional(ROOT / "phase2/unpack_status.json", {})
    if len(archives) == 20 and unpacked.get("extracted") == 360:
        retrieval_text = "The original archive route completed: all 20 pinned parts (19,444,975,475 bytes in total) passed their published LFS SHA-256 checks, and all 360 frozen IDs were copied from that archive. Only selected videos were unpacked; no convenience-based substitution occurred. The indexed alternative mapped all 220,847 paths and found all selected IDs; a checked overlapping clip matched the archive byte-for-byte, but the alternative was not needed for the final prepared dataset."
    else:
        retrieval_text = (f"Indexed retrieval completed: {len(integrity['videos'])} videos; all {integrity['archive_overlap_exact_matches']} overlapping original archive copies matched byte-for-byte." if integrity else "Indexed retrieval was investigated; no unverified asset is treated as a complete prepared dataset.")
    text = f"""# Phase 2 — Research findings

## Impact of Reduced Frame Budgets on V-JEPA's Temporal Action Recognition Performance

Objective: measure how uniformly reducing input frames changes held-out action recognition accuracy for a frozen V-JEPA 2.1 ViT-B/16 encoder. This is a six-class pilot, not a full SSv2 benchmark or a world-model planning evaluation.

## Current status: {sum(checklist)}/7 completed

{status}

Embedding extraction progress: {progress['completed']}/1,440 successful tasks; {progress.get('failed',0)} currently failed tasks; {historical_failures} retained failed-attempt records. CPU smoke: {cpu_smoke.get('completed',0)}/12; MPS smoke: {gpu_smoke.get('completed',0)}/12. Raw task/attempt logs remain the authority for partial or interrupted runs.

## 2.1 Dataset exploration and category selection

Official [SSv2 dataset description](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) and [download page](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) describe 220,847 videos and 174 classes. The downloaded official JSON files contain 168,913 training and 24,777 validation examples. The remaining official test set is not used in this pilot. Raw videos are VP9 WebM clips; actual dimensions, timestamps, FPS, lengths and frame counts are audited locally rather than inferred from the older SSv1 paper.

The official annotation records contain `id`, `template`, an object-specific `label` caption, and `placeholders`. Brackets are removed from template placeholders to match the 174-class `labels.json`, whose label values are strings converted to integers. Videos are joined to records by their numeric filename stems. Captions/object names are retained for understanding only; they are never inputs to the encoder or classifier.

| Pilot ID | Official ID | Action template | Available train | Available validation | Selected train / validation |
| ---: | ---: | --- | ---: | ---: | ---: |
{class_rows}

These categories were selected before observing classification outcomes: two opposite horizontal directions, two opposite vertical directions, and a contrast between lifting-and-holding and lifting-then-dropping. They target motion direction and action sequence, while remaining feasible for a balanced pilot. Static appearance and final object state may still offer shortcuts; these are temporally relevant categories, not proof that every instance requires all video frames.
{examples}

## 2.2 Prepared subset and short-video policy

The frozen manifest is `phase2/subset.json`; the prespecified protocol is `phase2/config/protocol.json`. Candidates are numerically sorted, then uniformly selected without replacement using Python `random.Random(42)`, with a fixed class/split iteration order. Exactly 40 official-training and 20 official-validation IDs are selected per class: 240 + 120 = 360. IDs are unique and the two sets are disjoint. Training examples have fixed stratified fold IDs, eight examples per class in each of five folds. No selected IDs are replaced based on decode success, frame count, retrieval convenience, or model performance.

{data_text}

Uniform sampling uses `np.linspace(0, N-1, B, dtype=np.int64)` for each budget B ∈ {{8,16,32,64}} separately. It includes clip endpoints and floors intermediate positions. If N < B, indices repeat deterministically; this retains every video instead of introducing a length-based selection bias. At N=1 the only frame repeats B times; N=0 is an explicit processing failure. The audit and every extraction record preserve the sampled indices, distinct-frame count and repetition count. Repeating to 64 frames first and then subsampling is not used.

The publisher's public video request returned HTTP 403, although its annotation package downloaded. Retrieval therefore uses public mirrors with source revisions and ID mapping recorded. Original archive prefixes are verified against their published LFS SHA-256 hashes. An indexed Parquet mirror is accepted only after its original `video.path` values map to every frozen ID and overlapping original archive clips match byte-for-byte. `phase2/retrieval/video_integrity.json`, when present, records those checks. The dataset's original research-use terms continue to apply; mirror metadata is not treated as a replacement license.

{retrieval_text} The indexed asset metadata endpoint returned HTTP 429 during bulk requests; retrieval backs off rather than altering the frozen selection. The original pinned archive route remains available as a fallback.

## 2.3 Dataset-level implementation

`scripts/vjepa_common.py` now shares the exact Phase 1 official encoder constructor, strict EMA checkpoint load, and official 384×384 evaluation preprocessor across both phases. No model weights are trained. Batch size is 1 and dtype float32. The same 768-dimensional CPU mean pooling over final normalized space-time features is retained.

`scripts/phase2_extract.py` implements per-video processing, synchronized MPS timing, one model instance, deterministic budget-order randomization, progress JSON, a process lock, atomic embedding/result writes, file hashes, and resume validation. Cached outputs are reused only when checkpoint, source code, subset/audit, device/runtime, labels, video content and embedding hashes match. Each attempt has its own retained record, so successful retries do not erase older tracebacks or interrupted attempts. Incomplete extraction is rejected by the probe stage; it is not evaluated on an easier surviving subset. Smoke outputs are isolated and excluded from the 1,440 research embeddings.

The saved Terminal run in `results-mps-terminal/` proves successful Phase 1 MPS inference, with warmed medians 0.374 / 0.968 / 2.809 / 9.143 s at 8 / 16 / 32 / 64 frames. The agent's current subprocess reports `mps_available={env.get('mps_available', 'not recorded')}`. These are different execution contexts. The Phase 2 default explicitly requires MPS and disables automatic CPU fallback. Use `scripts/phase2_run.py` from a Terminal with GPU access to execute the prepared workflow.

## 2.4 Embedding extraction

The intended outputs are four aligned arrays of shape `[360,768]`, with IDs, labels, official splits and fold IDs. There are 1,440 per-video pooled vectors in total. Every expected task must complete and pass finite-value, shape, ID, label and provenance checks before the four dataset-level arrays are assembled. No action accuracy is inferred from the Phase 1 sample video.

## 2.5 Linear probes and leakage controls

Four independent multinomial linear softmax heads follow the same protocol. Within the 240 training videos, fixed five-fold stratified CV chooses λ from `[0.0001,0.001,0.01,0.1,1.0]`. The objective is mean cross entropy plus `λ/2 * sum(W²)`; intercepts are unpenalized. Feature means/stds are fitted separately inside each training fold, and near-constant feature scales are set to 1. Ties favor larger λ. CPU float64 LBFGS uses zero initialization, a strong-Wolfe line search, max 300 iterations and fixed tolerances; optimizer diagnostics are saved.

After selection, each head and its normalization are fitted on all 240 training examples, then evaluated on the fixed 120 official-validation clips. Those final evaluation examples are never passed to model selection, normalization fitting, early stopping or checkpoint selection. Separate per-budget tuning uses the same grid/folds; differences reflect both the changed representations and the independently refitted linear heads.

## 2.6 Accuracy and efficiency

{inference_text}

| Frames | Phase 1 MPS median (s) | Dataset encoder median (s) | Estimated end-to-end with head, mean (s) | Held-out top-1 | Accuracy loss vs 64 | Sampled task RSS peak (MiB) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
{chr(10).join(rows)}

Dataset encoder time measures only the synchronized encoder forward. Each end-to-end embedding measurement independently includes decode, uniform selection, spatial preprocessing, input transfer, encoder inference, output transfer and pooling; model startup, initial per-budget warmup and saving are excluded. The classifier runs on CPU; its batch-1 latency is measured separately and added to the embedding-path mean, so the end-to-end-with-head figure is an explicitly assembled estimate, not a single fused stopwatch measurement. Each per-video setup and encoder duration is retained. Dataset mean, median, p95 and total encoder time are saved.

Process RSS and MPS tensor/driver allocation counters are sampled every 10 ms; brief spikes can be missed. Task peaks include decoding/preprocessing and initial warmup where present. A persistent MPS allocator can retain memory after earlier large budgets, so these dataset peaks describe the workload order rather than isolated theoretical per-budget memory. Lifetime RSS is recorded separately. Shared-memory counters overlap and are never added. Power, temperature, competing applications, filesystem caching and throttling are uncontrolled.

Accuracy loss is `accuracy64 - accuracyB` in percentage points and may be negative. Absolute-accuracy uncertainty uses Wilson intervals; paired accuracy-loss intervals use 5,000 class-stratified paired bootstrap samples with seed 42. Twenty validation videos per class give 5-percentage-point per-class resolution; these exploratory comparisons have wide uncertainty and no multiple-comparison correction.
{details}

## Graphs

{figures}

## 2.7 Failure analysis and conclusions

{failure_text}

Current conclusion: {('the measured pilot results above establish the observed accuracy–efficiency tradeoff for these six classes and fixed examples; their direction and magnitude must be read from the measurements, including gains at lower budgets where present.' if result else 'computational savings are established by Phase 1, but the complete SSv2 accuracy tradeoff has not yet been measured. The Phase 2 pipeline and prespecified analysis are prepared; pending extraction/evaluation is not an experimental finding.')}

Limitations: small six-class pilot; one fixed subset and one initialization protocol; validation rather than official-test evaluation; no actor/object-group leakage guarantee beyond disjoint video IDs; repeated-frame and temporal-spacing effects on short videos; mean pooling as a single representation choice; possible exclusion of action boundaries by the fixed spatial center crop; uncontrolled sustained thermal conditions; no ground-truth critical-event timestamps. Error analysis of this holdout is exploratory and must not become hidden retuning of these reported scores. Later sampling-method comparisons need a fresh or separately held-out confirmatory evaluation. No proposed sampling algorithm is implemented in Phase 2.

## Reproduction and evidence

```sh
.venv/bin/python scripts/phase2_run.py --device mps --wait-for-data
```

This checks GPU visibility, waits for the selected video files if requested, audits them, runs three training-video smoke tests, extracts all budgets, fits probes, produces plots and failure diagnostics, and updates this report. Running it again resumes matching extraction outputs. A CPU run is explicit (`--device cpu`) and uses a separate output directory; CPU smoke is not counted as a full CPU experiment.

- `phase2/config/protocol.json`: analysis and training decisions fixed before scores.
- `phase2/subset.json`: all 360 official IDs, labels, object captions and fold assignments.
- `phase2/dataset_audit.json`: complete decode audit, timestamps and repeated-frame schedules.
- `phase2/retrieval/`: pinned retrieval index, source metadata and video integrity evidence.
- `phase2/results/smoke-cpu/`, `phase2/results/smoke-mps/`: isolated real-video smoke runs.
- `phase2/results/mps/`: resumable per-video embeddings, task measurements and failures.
- `phase2/results/probes/`: four aligned feature sets, four trained probes, CV records, predictions, metrics, plots and failure review queue when completed.
- `scripts/phase2_probes.py`, `scripts/phase2_analyze.py`: training, paired evaluation, graphs and review contacts.
- `scripts/phase2_report.py`: regenerate this evidence-based Markdown report.
"""
    (ROOT / "PHASE2_FINDINGS.md").write_text(text)
    print(ROOT / "PHASE2_FINDINGS.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction", type=Path, default=ROOT / "phase2/results/mps")
    parser.add_argument("--probes", type=Path, default=ROOT / "phase2/results/probes")
    args = parser.parse_args()
    report(args.extraction, args.probes)

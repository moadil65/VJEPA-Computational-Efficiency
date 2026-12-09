# Phase 2 — Research findings

## Impact of Reduced Frame Budgets on V-JEPA's Temporal Action Recognition Performance

Objective: measure how uniformly reducing input frames changes held-out action recognition accuracy for a frozen V-JEPA 2.1 ViT-B/16 encoder. This is a six-class pilot, not a full SSv2 benchmark or a world-model planning evaluation.

## Current status: 2/7 completed

- [x] 2.1 — Explore SSv2 and select temporal action categories
- [x] 2.2 — Prepare and audit the fixed balanced 360-video subset
- [ ] 2.3 — Verify the dataset pipeline on MPS smoke clips
- [ ] 2.4 — Extract all 1,440 pooled embeddings
- [ ] 2.5 — Train four probes using train-only hyperparameter selection
- [ ] 2.6 — Evaluate held-out accuracy and dataset-level efficiency
- [ ] 2.7 — Analyze paired failures and document conclusions

Embedding extraction progress: 0/1,440 successful tasks; 0 currently failed tasks; 0 retained failed-attempt records. CPU smoke: 12/12; MPS smoke: 0/12. Raw task/attempt logs remain the authority for partial or interrupted runs.

## 2.1 Dataset exploration and category selection

Official [SSv2 dataset description](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) and [download page](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) describe 220,847 videos and 174 classes. The downloaded official JSON files contain 168,913 training and 24,777 validation examples. The remaining official test set is not used in this pilot. Raw videos are VP9 WebM clips; actual dimensions, timestamps, FPS, lengths and frame counts are audited locally rather than inferred from the older SSv1 paper.

The official annotation records contain `id`, `template`, an object-specific `label` caption, and `placeholders`. Brackets are removed from template placeholders to match the 174-class `labels.json`, whose label values are strings converted to integers. Videos are joined to records by their numeric filename stems. Captions/object names are retained for understanding only; they are never inputs to the encoder or classifier.

| Pilot ID | Official ID | Action template | Available train | Available validation | Selected train / validation |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 93 | Pushing something from left to right | 2,949 | 250 | 40 / 20 |
| 1 | 94 | Pushing something from right to left | 2,724 | 236 | 40 / 20 |
| 2 | 45 | Moving something up | 3,170 | 359 | 40 / 20 |
| 3 | 43 | Moving something down | 2,741 | 311 | 40 / 20 |
| 4 | 27 | Lifting something up completely without letting it drop down | 1,673 | 101 | 40 / 20 |
| 5 | 28 | Lifting something up completely, then letting it drop down | 1,593 | 110 | 40 / 20 |

These categories were selected before observing classification outcomes: two opposite horizontal directions, two opposite vertical directions, and a contrast between lifting-and-holding and lifting-then-dropping. They target motion direction and action sequence, while remaining feasible for a balanced pilot. Static appearance and final object state may still offer shortcuts; these are temporally relevant categories, not proof that every instance requires all video frames.

A visual check of one available training clip per class is preserved below, with IDs/captions in `phase2/results/dataset/category_examples.json`. The pencil in ID 203667 changes horizontal position in the right-to-left sequence; ID 58375 shows scissors raised and then supported, while ID 205752 shows a marker raised and returned to the surface. These examples make the direction/sequence contrasts concrete. The eight-frame contact sheet already captures some intermediate actions; it is not evidence that an event was missed. Differences in objects, backgrounds and final states are also visible, reinforcing the need to avoid attributing all recognition success to motion alone.

![Six-class training examples](phase2/results/dataset/category_examples.png)


## 2.2 Prepared subset and short-video policy

The frozen manifest is `phase2/subset.json`; the prespecified protocol is `phase2/config/protocol.json`. Candidates are numerically sorted, then uniformly selected without replacement using Python `random.Random(42)`, with a fixed class/split iteration order. Exactly 40 official-training and 20 official-validation IDs are selected per class: 240 + 120 = 360. IDs are unique and the two sets are disjoint. Training examples have fixed stratified fold IDs, eight examples per class in each of five folds. No selected IDs are replaced based on decode success, frame count, retrieval convenience, or model performance.

Decoded and audited 360/360 selected videos. Actual decoded frame counts: min 10, median 44.0, max 72. 336 clips have fewer than 64 frames. Duration quantiles (min/Q1/median/Q3/max, seconds): [0.833, 2.75, 3.666, 4.5, 6.0]. Content hashes: 360 unique files; 0 groups of identical bytes crossing the two splits. This checks exact duplicates only, not near-duplicates or shared actors/objects.

Observed FPS frequencies: {'12.0': 360}. Height frequencies: {'240': 360}. Repeated positions by budget: {'8': {'affected_videos': 0, 'total_repeated_positions': 0}, '16': {'affected_videos': 3, 'total_repeated_positions': 8}, '32': {'affected_videos': 78, 'total_repeated_positions': 481}, '64': {'affected_videos': 336, 'total_repeated_positions': 7425}}.

![Frame counts and repeated indices](phase2/results/dataset/frame_counts_and_repetitions.png)

![Frame counts by class](phase2/results/dataset/frame_counts_by_class.png)

Interpretation: 336/360 clips (93.3%) require repetition at the 64-frame budget. Across that budget's 23,040 input positions, 7,425 (32.2%) repeat an already sampled frame. Thus this pilot compares nominal input sequence lengths; its 64-frame reference usually contains fewer than 64 distinct observations. At 32 frames, 78 clips require repetition; at 16 frames, three do; at 8 frames, none do. This must be considered when interpreting accuracy differences.

Uniform sampling uses `np.linspace(0, N-1, B, dtype=np.int64)` for each budget B ∈ {8,16,32,64} separately. It includes clip endpoints and floors intermediate positions. If N < B, indices repeat deterministically; this retains every video instead of introducing a length-based selection bias. At N=1 the only frame repeats B times; N=0 is an explicit processing failure. The audit and every extraction record preserve the sampled indices, distinct-frame count and repetition count. Repeating to 64 frames first and then subsampling is not used.

The publisher's public video request returned HTTP 403, although its annotation package downloaded. Retrieval therefore uses public mirrors with source revisions and ID mapping recorded. Original archive prefixes are verified against their published LFS SHA-256 hashes. An indexed Parquet mirror is accepted only after its original `video.path` values map to every frozen ID and overlapping original archive clips match byte-for-byte. `phase2/retrieval/video_integrity.json`, when present, records those checks. The dataset's original research-use terms continue to apply; mirror metadata is not treated as a replacement license.

The original archive route completed: all 20 pinned parts (19,444,975,475 bytes in total) passed their published LFS SHA-256 checks, and all 360 frozen IDs were copied from that archive. Only selected videos were unpacked; no convenience-based substitution occurred. The indexed alternative mapped all 220,847 paths and found all selected IDs; a checked overlapping clip matched the archive byte-for-byte, but the alternative was not needed for the final prepared dataset. The indexed asset metadata endpoint returned HTTP 429 during bulk requests; retrieval backs off rather than altering the frozen selection. The original pinned archive route remains available as a fallback.

## 2.3 Dataset-level implementation

`scripts/vjepa_common.py` now shares the exact Phase 1 official encoder constructor, strict EMA checkpoint load, and official 384×384 evaluation preprocessor across both phases. No model weights are trained. Batch size is 1 and dtype float32. The same 768-dimensional CPU mean pooling over final normalized space-time features is retained.

`scripts/phase2_extract.py` implements per-video processing, synchronized MPS timing, one model instance, deterministic budget-order randomization, progress JSON, a process lock, atomic embedding/result writes, file hashes, and resume validation. Cached outputs are reused only when checkpoint, source code, subset/audit, device/runtime, labels, video content and embedding hashes match. Each attempt has its own retained record, so successful retries do not erase older tracebacks or interrupted attempts. Incomplete extraction is rejected by the probe stage; it is not evaluated on an easier surviving subset. Smoke outputs are isolated and excluded from the 1,440 research embeddings.

The saved Terminal run in `results-mps-terminal/` proves successful Phase 1 MPS inference, with warmed medians 0.374 / 0.968 / 2.809 / 9.143 s at 8 / 16 / 32 / 64 frames. The agent's current subprocess reports `mps_available=False`. These are different execution contexts. The Phase 2 default explicitly requires MPS and disables automatic CPU fallback. Use `scripts/phase2_run.py` from a Terminal with GPU access to execute the prepared workflow.

## 2.4 Embedding extraction

The intended outputs are four aligned arrays of shape `[360,768]`, with IDs, labels, official splits and fold IDs. There are 1,440 per-video pooled vectors in total. Every expected task must complete and pass finite-value, shape, ID, label and provenance checks before the four dataset-level arrays are assembled. No action accuracy is inferred from the Phase 1 sample video.

## 2.5 Linear probes and leakage controls

Four independent multinomial linear softmax heads follow the same protocol. Within the 240 training videos, fixed five-fold stratified CV chooses λ from `[0.0001,0.001,0.01,0.1,1.0]`. The objective is mean cross entropy plus `λ/2 * sum(W²)`; intercepts are unpenalized. Feature means/stds are fitted separately inside each training fold, and near-constant feature scales are set to 1. Ties favor larger λ. CPU float64 LBFGS uses zero initialization, a strong-Wolfe line search, max 300 iterations and fixed tolerances; optimizer diagnostics are saved.

After selection, each head and its normalization are fitted on all 240 training examples, then evaluated on the fixed 120 official-validation clips. Those final evaluation examples are never passed to model selection, normalization fitting, early stopping or checkpoint selection. Separate per-budget tuning uses the same grid/folds; differences reflect both the changed representations and the independently refitted linear heads.

## 2.6 Accuracy and efficiency

No complete dataset-level accuracy/efficiency result is available yet. Pending entries are not zero accuracy. CPU smoke results and the Phase 1 bowling timings cannot substitute for the requested SSv2 experiment.

| Frames | Phase 1 MPS median (s) | Dataset encoder median (s) | Estimated end-to-end with head, mean (s) | Held-out top-1 | Accuracy loss vs 64 | Sampled task RSS peak (MiB) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 64 | 9.143 | Pending | Pending | Pending | Baseline | Pending |
| 32 | 2.809 | Pending | Pending | Pending | Pending | Pending |
| 16 | 0.968 | Pending | Pending | Pending | Pending | Pending |
| 8 | 0.374 | Pending | Pending | Pending | Pending | Pending |

Dataset encoder time measures only the synchronized encoder forward. Each end-to-end embedding measurement independently includes decode, uniform selection, spatial preprocessing, input transfer, encoder inference, output transfer and pooling; model startup, initial per-budget warmup and saving are excluded. The classifier runs on CPU; its batch-1 latency is measured separately and added to the embedding-path mean, so the end-to-end-with-head figure is an explicitly assembled estimate, not a single fused stopwatch measurement. Each per-video setup and encoder duration is retained. Dataset mean, median, p95 and total encoder time are saved.

Process RSS and MPS tensor/driver allocation counters are sampled every 10 ms; brief spikes can be missed. Task peaks include decoding/preprocessing and initial warmup where present. A persistent MPS allocator can retain memory after earlier large budgets, so these dataset peaks describe the workload order rather than isolated theoretical per-budget memory. Lifetime RSS is recorded separately. Shared-memory counters overlap and are never added. Power, temperature, competing applications, filesystem caching and throttling are uncontrolled.

Accuracy loss is `accuracy64 - accuracyB` in percentage points and may be negative. Absolute-accuracy uncertainty uses Wilson intervals; paired accuracy-loss intervals use 5,000 class-stratified paired bootstrap samples with seed 42. Twenty validation videos per class give 5-percentage-point per-class resolution; these exploratory comparisons have wide uncertainty and no multiple-comparison correction.


## Graphs

Accuracy and confusion-matrix graphs will be generated from actual completed predictions.

## 2.7 Failure analysis and conclusions

Paired action-level failure conclusions await the four trained probes. The analysis code and review-queue generator are implemented; no accuracy loss or missed-event claim is inferred in advance.

Current conclusion: computational savings are established by Phase 1, but the complete SSv2 accuracy tradeoff has not yet been measured. The Phase 2 pipeline and prespecified analysis are prepared; pending extraction/evaluation is not an experimental finding.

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

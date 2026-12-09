#!/usr/bin/env python3
"""Build the sole published Markdown report from measured JSON evidence."""
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads((ROOT/path).read_text())
def save(path,data):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2)+"\n")
def sha(path):
    with (ROOT/path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def collect_evidence():
    keys=("device","frames","status","dtype","batch_size","resolution","torch_version","threads", "mps_built","mps_available","mps_fallback",
          "decoded_frames","source_fps","source_size","checkpoint_key","strict_load","missing_keys","unexpected_keys","parameters",
          "first_forward_s","warm_forward_s","median_forward_s","min_forward_s","max_forward_s","sampled_inference_peak",
          "process_peak_rss_bytes","token_shape","pooled_shape","embeddings_finite","pooled_l2_norm")
    for name,folder in (("cpu","results"),("mps","results-mps-terminal")):
        source=ROOT/folder/"summary.json"
        if not source.is_file():continue
        manifest=read(f"{folder}/manifest.json")
        rows=[{k:r[k] for k in keys if k in r} for r in read(f"{folder}/summary.json") if r["device"]==name]
        save(f"evidence/phase1_{name}.json",{"source_sha256":sha(f"{folder}/summary.json"),
            "recorded_local":manifest["created_local"],"checkpoint_sha256":manifest["checkpoint_sha256"],
            "video_sha256":manifest["video_sha256"],"upstream_commit":manifest["upstream_commit"],"measurements":rows})
    if (ROOT/"results-mps-terminal/cpu_agreement.json").exists():
        save("evidence/phase1_cpu_mps_agreement.json",read("results-mps-terminal/cpu_agreement.json"))
    tasks=ROOT/"phase2/results/smoke-cpu/tasks"
    if tasks.exists():
        records=[json.loads(p.read_text()) for p in sorted(tasks.glob("*.json"))]
        save("evidence/phase2_cpu_smoke.json",{"kind":"real-video CPU software smoke, not action accuracy",
             "tasks":len(records),"successful":sum(r["status"]=="success" for r in records),
             "video_ids":sorted({r["video_id"] for r in records}),"reserved_validation_used":False,
             "encoder_median_s":{str(b):statistics.median(r["encoder_s"] for r in records if r["budget"]==b) for b in (8,16,32,64)}})


def build():
    collect_evidence()
    cpu=read("evidence/phase1_cpu.json");gpu=read("evidence/phase1_mps.json")
    cm={r["frames"]:r for r in cpu["measurements"]};gm={r["frames"]:r for r in gpu["measurements"]}
    agreement=read("evidence/phase1_cpu_mps_agreement.json")
    p2=read("phase2/subset.json");a2=read("phase2/dataset_audit.json")
    p2a=read("phase2a/subset.json");a2a=read("phase2a/dataset_audit.json")
    checks=read("phase2a/validation/software_checks.json");smoke=read("evidence/phase2_cpu_smoke.json")
    rows=[]
    for b in (8,16,32,64):
        c,g=cm[b],gm[b]
        rows.append(f"| {b} | {c['median_forward_s']:.3f} | {g['median_forward_s']:.3f} | {c['median_forward_s']/g['median_forward_s']:.2f}× | {c['process_peak_rss_bytes']/2**20:,.1f} | {g['process_peak_rss_bytes']/2**20:,.1f} | {g['sampled_inference_peak']['mps_driver_bytes']/2**20:,.1f} |")
    classes="\n".join(f"| {c['label']} | {c['official_label']} | {c['template']} | 40 / 20 | 10 / 5 | 15 |" for c in p2["protocol"]["classes"])
    repetition="\n".join(f"| {b} | {sum(r['decoded_frames']<b for r in a2['videos'])}/360 | {sum(max(0,b-r['decoded_frames']) for r in a2['videos'])} | {sum(r['decoded_frames']<b for r in a2a['videos'])}/90 | {sum(max(0,b-r['decoded_frames']) for r in a2a['videos'])} |" for b in (8,16,32,64))
    estimate_cpu=sum(cm[b]["median_forward_s"]*360 for b in cm)/3600
    estimate_gpu=sum(gm[b]["median_forward_s"]*360 for b in gm)/3600
    estimate_pilot=sum(gm[b]["median_forward_s"]*90 for b in gm)/60
    metrics_path=ROOT/"phase2a/results/probes/metrics.json"
    metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    if metrics and metrics.get("evidence_kind")!="measured_mps":raise ValueError("Software fixtures cannot become published research scores")
    accuracy_rows=[]
    for b in (64,32,16,8):
        if metrics:
            m=metrics["metrics"][str(b)];loss=metrics["comparisons_to_64"][str(b)]["accuracy_loss_pp"]
            accuracy_rows.append(f"| {b} | {m['correct']}/30 ({m['top1_accuracy']*100:.2f}%) | {loss:+.2f} pp | {m['encoder_s']['median']:.3f} |")
        else:accuracy_rows.append(f"| {b} | Not run | {'Reference' if b==64 else 'Not measured'} | Not measured |")
    status="The implementation is prepared and software-validated. The full Phase 2 and Phase 2A action-recognition experiments have **not** been run; no action accuracy, trained research probes or accuracy-loss result is claimed."
    if metrics:status="Phase 2A has measured MPS results below; its scores are exploratory and cover only its 30 fixed validation examples."
    text=f"""# V-JEPA 2.1: frame budgets and temporal action recognition

**Research question:** How does reducing uniformly sampled input frames change the accuracy and computational cost of a frozen V-JEPA 2.1 video encoder?

This is the single consolidated project report, covering Phase 1, Phase 2 and Phase 2A, implementation decisions, measured results, data audits, limitations and reproduction. Last generated: {time.strftime('%Y-%m-%d %H:%M:%S %z')}.

## Current findings and completion status

{status}

| Workstream | Completed | Remaining |
| --- | --- | --- |
| Phase 1 — baseline | Environment; pretrained encoder; sample-video embeddings; 8/16/32/64-frame CPU and MPS benchmarks; timing/memory and numerical checks | No action-recognition claim follows from this sample test |
| Phase 2 — six-class study | 360 real SSv2 clips prepared and audited; fixed splits; repeat policy; resumable pipeline; 12 CPU smoke tasks | Full 1,440-vector extraction, four probes, accuracy/efficiency evaluation and paired failure analysis |
| Phase 2A — nested pilot | 90 real clips prepared; 60/30 split; 90 validation IDs reserved; five-fold train-only protocol; {checks['tests_run']} software/data checks passed | Local MPS extraction of 360 vectors, four probes and evaluation on 30 examples |

The main established findings are computational savings and a dataset-design issue: **336/360 Phase 2 clips and 87/90 Phase 2A clips have fewer than 64 decoded frames.** A 64-frame input therefore usually repeats source frames; it does not imply 64 distinct observations.

## 1. Baseline model, machine and environment

| Item | Implementation / observation |
| --- | --- |
| Computer | MacBook Air M3, Mac15,12, 8 CPU cores (4 performance + 4 efficiency), 8 GPU cores |
| Unified memory | 8 GiB |
| OS / Python | macOS 27.2.1; native arm64 Python 3.13.12 |
| Runtime | PyTorch 2.15.0; torchvision 0.29.2; timm 1.0.32; NumPy 2.5.5; PyAV 19.0.2; OpenCV headless 5.1.0.95 |
| Environment | Project-local `.venv`; exact dependency locks included |
| Model | Official pretrained V-JEPA 2.1 ViT-B/16, advertised as 80M; instantiated encoder has 86,833,152 parameters |
| Architecture | 12 blocks, 12 attention heads, 768D token width, 16×16 spatial patches, two-frame tubelets, rotary position embeddings |
| Input / execution | FP32, batch 1, 384×384; frozen weights, evaluation mode, inference mode |
| CPU threads | Four intra-op, one inter-op |
| Output | Final normalized token features; CPU FP32 mean pooling over space-time tokens gives one 768D vector |

The exact checkpoint is `vjepa2_1_vitb_dist_vitG_384.pt`, **1,664,223,428 bytes**, SHA-256 `{cpu['checkpoint_sha256']}`. It uses the `ema_encoder` entry with strict state-dictionary loading and no missing/unexpected keys. All 1,403 checkpoint ZIP entries passed internal CRC checks. Downloaded installation wheels were checked against PyPI hashes. The hash identifies the downloaded artifact; it is not presented as an independently supplied publisher checksum.

The official source revision is [`{cpu['upstream_commit']}`](https://github.com/facebookresearch/vjepa2/tree/{cpu['upstream_commit']}). Source and its original MIT license are retained in `vendor/vjepa2`. The inspected upstream Hub loader pointed to a localhost test server. We instantiated the official encoder directly and loaded the public checkpoint, avoiding that URL and the predictor, which embedding extraction does not require.

### Preprocessing and sampling

Frames decode as RGB. The official evaluation transform resizes the short side to 438 with bilinear interpolation, center-crops 384×384, scales pixels to [0,1], and applies ImageNet mean `(0.485,0.456,0.406)` / standard deviation `(0.229,0.224,0.225)`. There is no random flip or training augmentation.

For each budget B, indices are `np.linspace(0, N-1, B, dtype=np.int64)`: clip endpoints included, intermediate indices floored. Budgets are sampled independently across the same complete clip, so coverage is fixed while temporal density changes. If N < B, indices repeat deterministically. Empty clips fail. A common padded 64-frame sequence is not subsampled for the other budgets.

## 2. Phase 1 — measured CPU and Apple GPU results

The real sample is the bowling clip used by Meta's demo: 150 decoded frames, 480×270, nominal 15 FPS. Its SHA-256 is `{cpu['video_sha256']}`. Each device/budget used a fresh worker, one initial forward, then three warmed forwards on the same input. The table reports the median of those three forwards.

| Frames | CPU median (s) | MPS median (s) | CPU/MPS speedup | CPU worker RSS peak (MiB) | MPS worker RSS peak (MiB) | MPS driver peak (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

CPU run: {cpu['recorded_local']}. MPS run: {gpu['recorded_local']}. These are **measured sample-video encoder times**, not dataset throughput or action-recognition accuracy. GPU work was synchronized before/after timing. Automatic MPS CPU fallback was disabled. Decoder/preprocessor work, model loading, transfers, pooling, validation and saving were excluded from encoder timing.

The restricted agent process reported no visible Metal device. The subsequent ordinary-Terminal run succeeded at every budget with matching model/source/video hashes. That explains the different availability records; M3 hardware support is not the problem in the restricted process.

Memory was sampled every 10 ms during forwards; worker lifetime RSS was also recorded through the end of inference. Sampled counters may miss brief spikes, and lifetime peaks include setup. MPS driver allocations include framework/cache overhead. CPU RSS and MPS counters overlap in unified memory and must not be added. Power mode, temperature, competing work and sustained throttling were uncontrolled.

### Embedding verification

| Frames | Token shape | Pooled shape |
| ---: | --- | --- |
| 8 | `[1,2304,768]` | `[1,768]` |
| 16 | `[1,4608,768]` | `[1,768]` |
| 32 | `[1,9216,768]` | `[1,768]` |
| 64 | `[1,18432,768]` | `[1,768]` |

All output shapes matched `(T/2) × 24 × 24` tokens; outputs were finite and pooled vectors nonzero. Saved CPU arrays were independently reopened; pooled means agreed under `rtol=1e-5, atol=1e-5`, with maximum absolute reduction-order difference 0.00005722. CPU/MPS pooled cosine similarity exceeds 0.99999999999 at every budget; the maximum absolute feature difference is {max(r['max_abs_difference'] for r in agreement):.8f}. These checks establish extraction/runtime compatibility, not semantic action accuracy.

Portable measurement excerpts: [CPU](../evidence/phase1_cpu.json), [MPS](../evidence/phase1_mps.json), [CPU/MPS agreement](../evidence/phase1_cpu_mps_agreement.json). Original local embeddings and raw logs are not uploaded.

## 3. Phase 2 — SSv2 dataset and the 360-video study

The official [SSv2 description](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) and [download page](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) are the sources for dataset access. Official annotations loaded locally contain 168,913 training examples, 24,777 validation examples and 174 class templates. The official test split is not used here. Records contain video IDs, bracketed action templates, object-specific captions and placeholders. Model inputs never include the annotation text.

Six classes were chosen before observing classification outcomes: horizontal direction, vertical direction, and lift-then-hold versus lift-then-drop. The original subset uses 40 training and 20 validation videos per class, seed 42, sampled without replacement from numerically sorted IDs in the official splits. The 240 training and 120 validation IDs are unique and disjoint. No clips are replaced based on duration, decode convenience or model scores.

| Pilot label | Official label | Action template | Phase 2 train / validation | Phase 2A train / validation | Reserved validation |
| ---: | ---: | --- | ---: | ---: | ---: |
{classes}

The publisher's public video URL returned HTTP 403 while its annotation package downloaded. The original split-gzip video archive was retrieved from a pinned public mirror. All 20 parts, totaling 19,444,975,475 bytes, passed their LFS SHA-256 checks; only the selected 360 videos were unpacked. An alternative indexed mirror mapped all 220,847 filenames and one checked asset matched the archive byte-for-byte, but its metadata API returned HTTP 429 and it was not used to prepare the final subset. No videos or archive parts are redistributed in this repository.

### Measured lengths and repeated-frame exposure

All 360 selected files decoded, each at 12 FPS and height 240. Frame counts: **10–72, median 44**. Duration min/median/max: approximately **0.833 / 3.666 / 6.000 seconds**. All 360 content hashes are unique; no byte-identical files cross splits. These checks do not establish independence of actors, objects, backgrounds or near-duplicates.

| Input frames | Phase 2 clips requiring repeats | Phase 2 repeated positions | Phase 2A clips requiring repeats | Phase 2A repeated positions |
| ---: | ---: | ---: | ---: | ---: |
{repetition}

At 64 frames, Phase 2 repeats 7,425 of 23,040 input positions (32.2%). Frame-budget comparisons therefore change nominal sequence length, distinct observations and temporal spacing together. Repetition is documented, not hidden through dropping short clips.

![Decoded frame counts and repetition](../phase2/results/dataset/frame_counts_and_repetitions.png)

![Decoded frame counts by class](../phase2/results/dataset/frame_counts_by_class.png)

### Dataset-level pipeline and validation

The shared encoder/preprocessor remains unchanged. Dataset extraction keeps one model loaded, randomizes budget order deterministically, logs setup/encoder/pooling times, samples memory, writes vectors and records atomically, and retains attempts and tracebacks. Cached work is reused only after provenance/hash checks. Incomplete extraction is refused by fitting; scores are not computed on an easier surviving subset.

The real-video CPU smoke covered three training clips at every budget: **{smoke['successful']}/{smoke['tasks']} tasks passed**. Resume skipped model loading after checking the vectors. Median CPU encoder times across those three clips were {', '.join(f"{b}f={smoke['encoder_median_s'][str(b)]:.3f}s" for b in (8,16,32,64))}. These are software-smoke measurements, not the full dataset benchmark and not classification results. Attempt-journaling and corrupted-cache behavior were also checked.

The full Phase 2 design requests four `[360,768]` feature matrices and 1,440 vectors. Each of four independent multinomial linear softmax heads would select regularization within the 240 training clips using five fixed stratified folds (192 fit / 48 inner validation). Final evaluation would use 120 official-validation clips. That full run remains pending.

## 4. Phase 2A — prepared 90-video nested pilot

The smaller pilot reuses only the existing Phase 2 IDs: **10 training + 5 validation per class = 60 training + 30 validation = 90 videos**. Seed 42 and numeric candidate sorting make selection deterministic. Official split membership is preserved. All 90 files decode and match the parent hashes; frame counts are **21–71, median 44**. There are no exact duplicates across pilot splits. At 64 frames, 87/90 clips require repetition.

The other **90 validation IDs (15/class)** are reserved in `phase2a/reserved_validation.json`. Pilot extraction, fitting, scoring and review never use their outcomes. The unused training pool has 180 videos. The unchanged full Phase 2 experiment still contains those reserved validation IDs; using its outcomes for method development before confirmation would spend that holdout.

### Probe protocol and leakage controls

Five new stratified folds are appropriate to ten training examples per class: each fold fits **48 videos (8/class)** and holds out **12 training videos (2/class)**. The final 30 validation clips never select normalization, regularization, iterations or checkpoints. Standardization is fitted separately inside the fitting fold; the final normalizer uses only the 60 training clips.

The shared Phase 2 head objective is mean cross entropy plus `λ/2 × sum(W²)`, with unpenalized intercept. Every budget uses the same grid `[0.0001,0.001,0.01,0.1,1.0]`, zero initialization and CPU float64 LBFGS with strong-Wolfe search, max 300 iterations and fixed tolerances. Inner-CV ties prefer larger λ. All four heads are selected and frozen before final predictions.

Evaluation provides top-1 and per-class accuracy, 6×6 confusion matrices, measured encoder/video-to-embedding latency, sampled RSS/MPS memory, and signed accuracy differences `accuracy64 - accuracyB`. Wilson intervals summarize absolute accuracy; 5,000 paired class-stratified bootstrap samples summarize differences. With just 30 validation videos, one video changes overall accuracy by **3.33 percentage points** and class accuracy by **20 points**. Conclusions must remain exploratory; no full-SSv2 or world-model planning claim is supported.

### Actual action-recognition results

| Frames | Phase 2A top-1 | Accuracy loss vs 64 | Phase 2A encoder median (s) |
| ---: | --- | ---: | ---: |
{chr(10).join(accuracy_rows)}

The implementation can generate accuracy plots, confusion matrices and paired failure diagnostics. Their existence as code does not mean those experiments have been executed. Synthetic software-test scores are never published as research accuracy.

### Software validation

Phase 2A software/data status: **{checks['status']} — {checks['tests_run']} tests, {checks['failures']} failures, {checks['errors']} errors**. Checks cover deterministic nested selection, original-file preservation, split/reserve/fold balance, repeated-frame sampling, cache identity/device/corruption, MPS-unavailable failure before encoder creation, train-only normalization/CV/tie behavior, correct 30/5 denominators, signed differences and correctly labeled figures. Temporary synthetic fixtures validate implementation behavior only. The local MPS preparation probe is unavailable in the agent context; it is not evidence that the successful Terminal context stopped working.

## 5. Runtime estimates — not new measurements

| Proposed workload | Encoder-only estimate from measured Phase 1 medians |
| --- | ---: |
| Phase 2: 360 clips × four budgets, CPU | {estimate_cpu:.2f} hours |
| Phase 2: 360 clips × four budgets, MPS | {estimate_gpu:.2f} hours |
| Phase 2A: 90 clips × four budgets, MPS | {estimate_pilot:.1f} minutes |

These are extrapolations, excluding decoding, startup, initial warmup, I/O, classifier fitting and sustained thermal effects. In dataset runs, encoder timing is synchronized. Measured video→embedding time includes decode, sampling, preprocessing, transfers, finite checks and pooling. A separately measured CPU-head mean added to that path is labeled an **estimated** video→class latency, not a fused stopwatch measurement. Memory sampling and persistent allocator caches limit isolated per-budget comparisons.

## 6. What can and cannot be concluded

- **Established:** this pretrained encoder extracts valid 768D pooled features on this Mac; all four budgets work on CPU and in the measured Terminal MPS run; lower budgets save encoder time in the sample test; the chosen SSv2 subsets need explicit repeated-frame accounting.
- **Not established yet:** action-recognition accuracy, whether accuracy declines monotonically, which classes lose accuracy with fewer frames, or a causal claim that uniform sampling misses decisive events.
- **Sources of ambiguity:** tiny validation counts, appearance/object/background shortcuts, final-state cues, fixed center crops, mean pooling, separate probe refitting, repeated frames and temporal spacing, one subset/seed and uncontrolled thermal conditions.
- **Failure-analysis plan:** compare the same pilot-validation IDs across budgets, count regressions and gains relative to 64, inspect per-class confusions and length groups, and queue deterministic contact sheets with exact sampled indices/gaps. Missing action-phase timestamps prevent proving an event was missed from a gap alone. A 64-frame prediction is not ground truth.

Training examples were visually inspected to understand the direction and lift/hold/drop contrasts. They also showed appearance and final-state shortcuts; raw training-frame contact sheets are kept local and excluded from this upload. No proposed adaptive frame-selection algorithm has been implemented. Later phases should compare existing samplers, develop the proposed method using appropriate development data, and use the reserved validation set only for a frozen confirmatory protocol.

### Resolved setup issues and remaining integration limits

Initial pip and git network requests failed DNS resolution in the restricted execution context. Source and compatible arm64 wheels were retrieved with curl and installed locally; dependency checks passed. An interrupted model download was resumed with byte ranges, then checked by size/hash and archive CRC. These were transport/setup issues, not model failures.

The official evaluation preprocessor requires OpenCV and returns a list of views; the implementation uses its single center-crop view. Upstream code emits deprecation warnings for `timm.models.layers` and `torch.backends.cuda.sdp_kernel()`. PyAV and OpenCV also report duplicate Objective-C AVF receiver classes from bundled FFmpeg libraries. The measured forwards, file decoding and smoke checks completed despite those warnings; that does not establish arbitrary live audio/video-capture reliability. MPS availability still depends on the execution context, as documented above.

## 7. Reproduce and continue

### Environment and inputs

Use native arm64 Python 3.13 on a Mac with MPS for the GPU experiment. Install the exact tested environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-phase2-lock.txt
```

The repository includes code, frozen protocol/split manifests, audit metadata, portable measurement excerpts and aggregate plots. It excludes the local Python environment, package wheels, model weights, SSv2 videos/archives, full official annotation package, token arrays, raw logs and legacy reports. Obtain SSv2 through its publisher under its research terms. Place the selected source clips under `data/ssv2/videos/<ID>.webm`, matching the supplied audit hashes. The manifest/audit files identify the required IDs and preserve source provenance; this repository does not grant access to the dataset.

Download the official model and verify the hash above:

```sh
mkdir -p checkpoints
curl -L --fail --retry 3 https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt -o checkpoints/vjepa2_1_vitb_dist_vitG_384.pt
```

### Run the prepared pilot locally

Once the videos and checkpoint are present, run from the repository directory in the macOS Terminal where MPS is available:

```sh
.venv/bin/python scripts/phase2a_run.py
```

The command checks the nested selection, requires MPS with automatic CPU fallback disabled, uses the first three training clips as a 12-task smoke gate that counts toward the total, resumes all 360 vectors, validates four `[90,768]` bundles, trains four heads, evaluates the 30 pilot-validation clips, generates plots/failure review and verifies original-file preservation. Progress is `phase2a/results/mps/progress.json`; stage logs/status are under `phase2a/`. Repeating the command resumes compatible work. Code/checkpoint/data/runtime mismatches reject stale caches.

```sh
.venv/bin/python scripts/test_phase2a.py
.venv/bin/python scripts/build_research_report.py
```

The first command runs implementation checks; the second refreshes this consolidated published report from actual evidence. Historical per-phase reports may be generated locally by the existing workflows, but they are excluded from Git so this remains the repository's only Markdown document. Update the upload inventory with `scripts/prepare_github.py` when intentionally adding publishable code or evidence.

## 8. Project files and attribution

| Path | Purpose |
| --- | --- |
| `scripts/vjepa_common.py` | Shared official encoder construction, preprocessing and sampling |
| `scripts/benchmark.py` | Phase 1 isolated CPU/MPS benchmark |
| `scripts/phase2_*.py` | Original 360-video preparation, extraction, probes, analysis and reporting |
| `scripts/phase2a_*.py` | Isolated nested pilot, provenance, MPS extraction, evaluation and reporting |
| `phase2/`, `phase2a/` | Frozen manifests/protocols, selected audit metadata and validation records |
| `evidence/` | Small portable measured-result excerpts; no invented scores |
| `vendor/vjepa2/` | Pinned Meta source and its original MIT license |

Original model/source: [Meta V-JEPA 2 / 2.1](https://github.com/facebookresearch/vjepa2). Dataset: [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset). Third-party source retains its license in `vendor/vjepa2/LICENSE`. Dataset and model downloads remain separate from this source-only repository.
"""
    target=ROOT/".github/README.md";target.parent.mkdir(exist_ok=True);target.write_text(text)
    print(target)


if __name__=="__main__":build()

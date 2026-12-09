# Computationally Efficient V-JEPA through Temporal-Aware Frame Selection

**Author:** Moadil Rehman  
**Institution:** Forman Christian College University  
**Course:** Deep Learning — Undergraduate Research

## Project overview

This research investigates the computational cost of video representation extraction using pretrained V-JEPA 2.1 on resource-constrained hardware. The initial idea of developing a smaller V-JEPA model was revised after identifying existing distilled variants. The study instead focuses on the cost of processing fewer video frames without changing the encoder architecture or weights.

## Research problem and question

Video frames may contain redundant information, while processing larger numbers of frames increases computational demand. Reducing frame counts may also remove information needed to recognize temporal actions.

**Research question:** Can temporal-aware frame selection reduce V-JEPA inference cost while maintaining temporal action understanding?

The completed analysis addresses the computational part of this question using uniform sampling. Accuracy preservation and the proposed temporal-aware sampling method remain unverified; neither is claimed as a completed contribution.

## Main analysis — computational efficiency

The official pretrained V-JEPA 2.1 ViT-B/16 encoder was tested on a MacBook Air M3 with 8 GiB unified memory using both CPU and Apple GPU (MPS). The experiment uses the same 150-frame bowling clip, FP32 precision, 384 × 384 input resolution, batch size 1 and four CPU threads. Uniform sampling selects 8, 16, 32 or 64 frames across the same clip duration. These are **input frame budgets, not source FPS settings**.

The encoder has 86,833,152 instantiated parameters (advertised as 80M). All four budgets successfully produced token embeddings and 768-dimensional mean-pooled embeddings on both devices.

### Measured results

| Input frames | CPU latency (s) | MPS latency (s) | CPU inference peak RSS (MiB) | MPS tensor allocation peak (MiB) | Tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 25.847 | 9.143 | 1,439.4 | 929.7 | 18,432 |
| 32 | 7.198 | 2.809 | 1,143.0 | 630.9 | 9,216 |
| 16 | 2.449 | 0.968 | 1,050.0 | 471.7 | 4,608 |
| 8 | 0.915 | 0.374 | 835.5 | 430.7 | 2,304 |

Latency is the median of three warmed encoder forwards, excluding decoding, preprocessing and other pipeline overhead. Memory values are sampled peaks and the CPU and MPS columns represent different metrics, not directly comparable totals.

### Key findings

- Reducing 64 to 16 frames achieved approximately **9.45× GPU speedup** (89.4% lower encoder latency).
- Reducing 64 to 8 frames achieved approximately **24.47× GPU speedup** (95.9% lower encoder latency).
- Reducing 64 to 8 frames lowered CPU inference peak RSS by approximately 42% and sampled MPS tensor allocations by approximately 53.7%.
- Local inference succeeded without an expensive dedicated GPU. However, scaling to dataset-level evaluation remains challenging.

These are single-video measurements, not dataset-level accuracy or throughput results. Full CPU findings are in [PHASE1_FINDINGS.md](PHASE1_FINDINGS.md); the subsequent successful GPU run is recorded in `results-mps-terminal/summary.json`. The earlier report's MPS-unavailable status refers to its restricted execution environment, not the later regular Terminal run.

## Research limitations — dataset-level evaluation

The intended next experiment was to measure action recognition accuracy on a balanced six-class Something-Something V2 (SSv2) subset using the same frozen encoder and four linear probes.

| Item | Status |
| --- | --- |
| Dataset preparation | 360 videos audited; 240 training and 120 validation |
| Extraction and classification pipeline | Implemented |
| Preliminary CPU smoke tests | 12/12 passed |
| Full dataset extraction | Not completed |
| Reduced 90-video pilot | Attempted; unsuccessful (reported by researcher) |
| Classification accuracy and accuracy loss | Not established |
| Proposed sampling algorithm and comparisons | Not completed |

The original design required 1,440 embedding extractions. Phase 1 timings imply about 80 minutes of MPS encoder work alone (about 3.64 hours on CPU), excluding overhead and sustained workload effects. Computational demands and execution difficulties prevented completion; the exact cause of the latest failure is not established by the available logs. A more capable GPU-equipped system could improve experiment throughput, but GPU hardware is not a strict requirement for single-clip inference and has not been established as the sole cause of the failure.

The dataset audit also found that 336 of 360 clips (93.3%) contained fewer than 64 decoded frames. The documented uniform sampling policy repeats frame indices when necessary, so the 64-frame budget does not generally represent 64 distinct observations.

Additional limitations include the single-clip computational benchmark, three warmed repetitions, uncontrolled thermal conditions, incomplete full CPU/MPS embedding equivalence checks, and no measured total FLOPs. The six-class subset is a pilot, not a full SSv2 benchmark or a world-model planning evaluation.

See [PHASE2_FINDINGS.md](PHASE2_FINDINGS.md) and [the experimental protocol](phase2/config/protocol.json) for the prepared design and available evidence.

## Conclusion and future work

Reducing the input frame budget substantially decreases measured encoder latency and memory requirements on the tested laptop. This establishes preliminary computational feasibility, not improved recognition accuracy. Future work will complete the accuracy baseline, compare existing sampling strategies, and evaluate whether a temporal-aware approach preserves action understanding at reduced computational cost.

## Reproducing the completed computational analysis

The encoder implementation is vendored from [Meta's official V-JEPA 2 repository](https://github.com/facebookresearch/vjepa2); `vendor/vjepa2/UPSTREAM_COMMIT` records its revision. Retain the upstream license and attribution. The checkpoint and sample clip are retrieved from the official checkpoint URL and the video used by Meta's demo.

## Run the installed environment

```sh
source .venv/bin/activate
python scripts/inspect_environment.py
python scripts/benchmark.py
python scripts/validate_artifacts.py
python scripts/write_report.py
```

The benchmark uses float32, batch size 1, native 384×384 inputs, four CPU threads, one initial forward pass, and three timed warmed passes. It tests 8, 16, 32, and 64 distinct frames sampled uniformly across the same video. Each configuration runs in a separate process. MPS CPU fallback is disabled.

Token embeddings (`[1, T/2 * 576, 768]`) and mean-pooled video embeddings (`[1, 768]`) are saved to `results/*_tokens.npy` and `results/*_pooled.npy`. JSON files contain measurements, frame indices, status, and any errors; logs contain worker output. `results/manifest.json` records input hashes and provenance.

To retry Apple GPU inference from a regular macOS Terminal with GPU access, preserving the original measurements:

```sh
.venv/bin/python -c 'import torch; print(torch.backends.mps.is_available())'
.venv/bin/python scripts/benchmark.py --devices mps --output results-mps-terminal
```

To process another video, provide a file with at least 64 decodable frames:

```sh
.venv/bin/python scripts/benchmark.py --video /absolute/path/to/video.mp4 --output results-custom
```

## Recreate the environment

Use native arm64 Python 3.13 on macOS. For the versions actually tested:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip check
```

The downloaded wheels are retained locally. Offline installation is also possible:

```sh
.venv/bin/python -m pip install --no-index --find-links wheelhouse -r requirements-lock.txt
```

Retrieve the official checkpoint and sample if needed:

```sh
mkdir -p checkpoints data
curl -L --fail --retry 3 https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt -o checkpoints/vjepa2_1_vitb_dist_vitG_384.pt
curl -L --fail 'https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/bowling/-WH-lxmGJVY_000005_000015.mp4' -o data/sample_bowling.mp4
```

For code restoration, download the source archive at the revision in `vendor/vjepa2/UPSTREAM_COMMIT` from `https://github.com/facebookresearch/vjepa2/archive/<revision>.tar.gz`. Extract it into `vendor/vjepa2` and restore the revision marker. The vendored upstream code and its license are preserved; local benchmark code loads the EMA encoder directly and checks all checkpoint keys strictly. The predictor is unnecessary for embedding extraction.

Peak process RSS and MPS counters refer to overlapping unified memory and must not be added. Timing excludes video decoding, preprocessing, checkpoint loading, device transfers, validation, pooling, and writing embeddings. See the findings report for measurement details and limits.

## Reproducing the unfinished accuracy experiment

To attempt the original dataset-level evaluation in a regular macOS Terminal with GPU access:

```sh
.venv/bin/python scripts/phase2_run.py --device mps --wait-for-data
```

The command is designed to wait for selected data if requested, audit 360 clips, run a separate three-video smoke test, resume extraction of 1,440 vectors, fit four linear probes with train-only CV, evaluate held-out examples, create figures and a failure review queue, and update the report. These full-run outputs have not been obtained. Progress is in `phase2/results/mps/progress.json` and `phase2/pipeline_status.json`. Repeating the command resumes valid embeddings. CPU is an explicit option (`--device cpu`), with separate output directories. Estimated encoder-only workload from Phase 1 is 1.33 h MPS or 3.64 h CPU; decoding, thermal behavior and other overhead are extra.

For individual stages and independent checks:

```sh
.venv/bin/python scripts/phase2_prepare.py select
.venv/bin/python scripts/phase2_prepare.py audit
.venv/bin/python scripts/test_phase2.py
.venv/bin/python scripts/phase2_extract.py --device mps --smoke --output phase2/results/smoke-mps
.venv/bin/python scripts/phase2_extract.py --device mps --output phase2/results/mps
.venv/bin/python scripts/phase2_probes.py
.venv/bin/python scripts/phase2_analyze.py
.venv/bin/python scripts/phase2_report.py
```

`requirements-phase2-lock.txt` records the Phase 2 environment. Short videos remain in the subset and use documented repeated uniform indices. All retrieval, model, code, video and embedding provenance is checked before cached results are reused. Synthetic probe scores from `test_phase2.py` are software checks and never research results.


## Repository and data notes

Keep source scripts, pinned dependency files, research reports, small benchmark summaries, manifests and upstream license notices in the repository. Keep model checkpoints, virtual environments, downloaded wheels, raw videos, dataset archives and large generated embeddings local. Obtain SSv2 data under the publisher's applicable research-use terms; this repository is not intended to redistribute the dataset. Check logs and manifests for credentials and personal paths before publishing.

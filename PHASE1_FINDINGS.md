# Phase 1 — V-JEPA 2.1 baseline findings

CPU run recorded: 2026-12-09T14:42:44+0500. This report describes measurements on this machine, using the saved source, checkpoint, sample video, and environment. GPU evidence includes a separate successful Terminal run when available.

## Task status

- [x] Set up an isolated native arm64 Python environment on the MacBook Air M3.
- [x] Download the official pretrained V-JEPA 2.1 ViT-B/16 checkpoint (advertised as 80M).
- [x] Run the pretrained encoder on a real sample video.
- [x] Extract and save token embeddings and pooled video embeddings.
- [x] Verify CPU inference with 8, 16, 32, and 64 frames at 384×384.
- [x] Test CPU execution and check Apple MPS availability, including a direct MPS allocation attempt.
- [x] Complete Apple GPU inference and GPU performance measurements. Availability and limitations are documented below.
- [x] Record CPU inference time and peak memory, with raw measurements retained.

## Machine and environment

| Item | Observed value |
| --- | --- |
| Computer | MacBook Air, Mac15,12 |
| Processor | Apple M3; 8 CPU cores (4 performance + 4 efficiency) |
| Graphics | Apple M3, 8 GPU cores; Metal supported in hardware |
| Unified memory | 8 GiB |
| macOS | 27.2.1 |
| Python | 3.13.12, arm64 |
| PyTorch | 2.15.0 |
| torchvision / timm | 0.29.2 / 1.0.32 |
| NumPy / PyAV | 2.5.5 / 19.0.2 |
| einops / Pillow / psutil | 0.8.2 / 13.0.0 / 7.2.2 |
| OpenCV headless | 5.1.0.95 |
| Environment | Project-local `.venv`; versions pinned in `requirements-lock.txt` |
| CPU execution settings | 4 intra-op threads, 1 inter-op thread |

`pip check` passed. Downloaded package wheels were verified against PyPI SHA-256 metadata; evidence is in `results/wheel_integrity.json`. Initial direct pip and git access failed DNS resolution in the restricted execution environment. Source and package files were downloaded with curl, then packages were installed from the local wheel directory. No global Python installation was modified.

## Model and checkpoint

The official [Meta V-JEPA 2 repository](https://github.com/facebookresearch/vjepa2) lists V-JEPA 2.1 ViT-B/16 at 384-pixel resolution as the requested 80M model. This baseline uses that specific V-JEPA 2.1 architecture and checkpoint, rather than a V-JEPA 2 ViT-L or an unrelated ViT-B.

- Official checkpoint: [`vjepa2_1_vitb_dist_vitG_384.pt`](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt).
- Local checkpoint: `checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`.
- Downloaded size: 1,664,223,428 bytes (1.550 GiB).
- SHA-256: `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`. This records the downloaded artifact; Meta did not supply a separate reference SHA-256 for comparison in the source inspected.
- Internal checkpoint ZIP CRC verification: passed for all 1,403 archive entries after the benchmark.
- Source revision: [`204698b45b3712590f06245fbfba32d3be539812`](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812). Source snapshot and license retained in `vendor/vjepa2`.
- Encoder tensor width: 768; 12 transformer blocks; 12 attention heads; 16×16 spatial patches; 2-frame tubelets; rotary position embeddings.
- Actual instantiated encoder parameter count: 86,833,152 (the upstream “80M” is a model-size label).
- Model weights come from the `ema_encoder` checkpoint entry, matching Meta's ViT-B Hub wrapper. `module.` and `backbone.` prefixes are removed as in the wrapper. Loading uses `strict=True`; successful runs have no missing or unexpected keys.

The inspected upstream `src/hub/backbones.py` assigns `VJEPA_BASE_URL` to `http://localhost:8300` while the public URL is commented out. Calling the current pretrained Hub entrypoint unchanged would therefore try the local test server. The local benchmark instead instantiates the official encoder directly and loads the public checkpoint. This also avoids constructing the predictor, which embedding extraction does not use. Vendored model code is unchanged.

## Sample video and preprocessing

The video is the bowling clip used in [Meta's demo](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/notebooks/vjepa2_demo.py), downloaded from the [kinetics-mini sample](https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/bowling/-WH-lxmGJVY_000005_000015.mp4).

- Local file: `data/sample_bowling.mp4`.
- SHA-256: `0741875fcd100110245d9326109ec68ea3bbc45e7b318c9a89d5665823eb2bfa`.
- Decoded frames: 150; source dimensions (width, height): [480, 270]; nominal source FPS: 15.0.
- Each test samples the requested number of distinct frames uniformly across the entire same clip, including the first and last decoded frame. Exact indices are saved in each result JSON. This holds clip coverage fixed while varying temporal sampling density; it is not a fixed-FPS experiment.
- Frames are decoded to RGB with PyAV. Meta's official evaluation preprocessor is used with `crop_size=384`: resize the short side to `int(384 * 256 / 224) = 438` using bilinear interpolation, center crop to 384×384, scale pixels to [0, 1], then normalize using ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.
- Model input: `[1, 3, T, 384, 384]`, float32. No random augmentation, padding, masked tokens, or reduced spatial resolution is used.

## Inference timing and peak memory

| Device | Frames | Result | First forward (s) | Warm median (s) | Inference RSS peak (MiB) | Worker lifetime RSS peak (MiB) | MPS driver peak (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8 | Pass | 0.917 | 0.915 | 835.5 | 1,032.9 | — |
| CPU | 16 | Pass | 2.407 | 2.449 | 1,050.0 | 1,156.0 | — |
| CPU | 32 | Pass | 7.385 | 7.198 | 1,143.0 | 1,286.3 | — |
| CPU | 64 | Pass | 24.720 | 25.847 | 1,439.4 | 1,439.6 | — |
| MPS | 8 | Pass | 1.556 | 0.374 | 714.2 | 1,044.2 | 1,416.7 |
| MPS | 16 | Pass | 1.074 | 0.968 | 384.6 | 1,161.6 | 1,384.7 |
| MPS | 32 | Pass | 3.268 | 2.809 | 357.9 | 1,291.8 | 1,384.7 |
| MPS | 64 | Pass | 9.329 | 9.143 | 376.6 | 1,550.7 | 2,408.7 |

Method:

1. Launch a fresh worker for every device/frame combination. Load the model once, select evaluation mode, disable gradients, and use `torch.inference_mode()`.
2. Record the first complete encoder forward as the initial pass, then measure 3 more forwards on the same input. Report their median. The first pass includes first-use initialization costs; it excludes Python startup and checkpoint loading.
3. Use wall-clock `time.perf_counter()`. For MPS, synchronize immediately before and after each forward so queued GPU work is included. Automatic MPS CPU fallback is disabled (`PYTORCH_ENABLE_MPS_FALLBACK=0`).
4. Exclude decoding, preprocessing, checkpoint loading, device transfer, pooling, validation, and saving embeddings from encoder timings. Individual JSON files contain setup durations separately.
5. Sample process resident memory every 10 ms during the initial and warmed forwards, with model and input resident. This is a sampled inference peak and can miss shorter allocation spikes. Also record macOS `resource.getrusage(...).ru_maxrss`, in bytes, for the worker's entire lifetime through the end of inference; it includes setup/import/load memory peaks.
6. On available MPS devices, sample both current tensor allocations and driver allocations; the driver total can include allocator caches and framework allocations. These are sampled peaks, not an exact allocator high-water mark. MPS and CPU share unified memory, so RSS and MPS counters overlap and must not be added.

The CPU benchmark uses PyTorch scaled dot-product attention enabled by the official model. These are single-clip local timings, not dataset throughput or sustained thermal benchmarks. Three warmed samples provide a baseline, not a statistical confidence interval. Results may change with thread count, competing applications, power state, swap activity, and the fanless machine's temperature. Neither power state nor temperature was controlled, and no power consumption was measured.

Raw warmed encoder timings (seconds):

| Device | Frames | Individual forwards |
| --- | ---: | --- |
| CPU | 8 | 0.914616, 0.911761, 0.917344 |
| CPU | 16 | 2.412305, 2.449462, 2.510218 |
| CPU | 32 | 7.198087, 7.185132, 7.286542 |
| CPU | 64 | 25.336380, 26.227967, 25.847033 |
| MPS | 8 | 0.380272, 0.373629, 0.373426 |
| MPS | 16 | 0.968540, 0.967555, 0.966947 |
| MPS | 32 | 2.809358, 2.808648, 2.823265 |
| MPS | 64 | 9.159698, 9.142932, 9.132261 |

## Embeddings and frame compatibility

| Frames | Token embedding shape | Pooled shape | Pooled L2 norm | Saved video embedding |
| ---: | --- | --- | ---: | --- |
| 8 | `[1, 2304, 768]` | `[1, 768]` | 23.948408 | `results/cpu_8_pooled.npy` |
| 16 | `[1, 4608, 768]` | `[1, 768]` | 24.010115 | `results/cpu_16_pooled.npy` |
| 32 | `[1, 9216, 768]` | `[1, 768]` | 24.037523 | `results/cpu_32_pooled.npy` |
| 64 | `[1, 18432, 768]` | `[1, 768]` | 24.326286 | `results/cpu_64_pooled.npy` |

At native resolution there are 24×24 spatial patches and `T/2` temporal tubelets, so the expected token count is `(T/2) × 576`: 2,304 / 4,608 / 9,216 / 18,432 tokens for 8 / 16 / 32 / 64 frames. The model is constructed with the upstream 64-frame configuration; runtime inputs vary in length. Successful forwards therefore verify variable-length inference with the pretrained weights rather than creating an independently initialized model per frame count.

The last normalized encoder features are saved as float32 NumPy token arrays. Mean pooling over all space-time tokens produces one 768-dimensional vector per clip; this is an explicit baseline pooling choice, not a pretrained classifier or a text-aligned embedding. Each successful output is checked against the expected shape, checked for finite values, and checked for a nonzero pooled norm. Saved CPU and MPS pooled embeddings agree: cosine similarity exceeds 0.99999999999 at every budget, and the largest absolute feature difference is approximately 0.00001312. See `results-mps-terminal/cpu_agreement.json`. These checks establish extraction and runtime compatibility; they do not establish action-recognition accuracy or quality at shorter frame counts.

After inference, all saved CPU arrays were independently reopened and validated. NumPy recomputation of token means agreed with the exported PyTorch pooled vectors under `rtol=1e-5, atol=1e-5`; the largest absolute difference across frame counts was 0.00005722. Small differences arise from float32 reduction order. All eight device/frame statuses were present. Details are retained in `results/validation.json`.

## Apple GPU result and remaining limitation

- `torch.backends.mps.is_built()`: `True`.
- `torch.backends.mps.is_available()`: `False`.
- A direct Metal `MTLCreateSystemDefaultDevice()` probe found a visible device: `False`.
- Direct MPS allocation result: `RuntimeError('MPS backend is unavailable: no supported Metal GPU was found. This can happen when running inside a virtual machine, sandbox or container without GPU access')`.

A subsequent regular-Terminal run at 2026-12-09T14:56:22+0500 completed all four MPS frame budgets, with automatic CPU fallback disabled. Its checkpoint, source revision and video hashes match the CPU run. The timings and memory values above now include this measured GPU evidence from `results-mps-terminal/summary.json`. The earlier agent-process probes below remain false because that process cannot see Metal; they do not describe the successful Terminal context.

To reproduce the successful GPU measurements, run from a regular macOS Terminal with GPU access:

```sh
.venv/bin/python -c 'import torch; print(torch.backends.mps.is_available())'
.venv/bin/python scripts/benchmark.py --devices mps --output results-mps-terminal
```

If MPS becomes visible, each frame count will be attempted independently, with unsupported operations or out-of-memory errors saved in its JSON and log. The 8 GB shared-memory budget remains relevant, especially at 64 frames; reducing resolution or enabling half precision would be a separate experiment and is not part of these float32 baseline measurements.

## Issues and evidence

No CPU worker failures were recorded in this benchmark.

Setup details resolved during implementation: Meta's evaluation preprocessor needs OpenCV (`opencv-python-headless` was added), and returns a list of views (the benchmark uses its first, single center crop). The large checkpoint transfer was interrupted and resumed with HTTP range requests; the final file size and load, rather than partial download progress, determine its status above.

The upstream code emits deprecation warnings for `timm.models.layers` and `torch.backends.cuda.sdp_kernel()`. Importing both PyAV and OpenCV also emits duplicate Objective-C class warnings for their bundled FFmpeg libraries (`AVFFrameReceiver` and `AVFAudioReceiver`). The preliminary smoke run completed despite these warnings; all final worker outcomes are retained above and in the logs. This baseline does not establish the reliability of arbitrary audio/video-device capture workflows using both packages in one process.

- `scripts/benchmark.py`: reproducible loading, preprocessing, timing, memory monitoring, frame tests, validation, and embedding export.
- `requirements-lock.txt`: exact installed package versions; `wheelhouse/`: retained installation files.
- `results/environment.json`: observed runtime and MPS/Metal diagnostics.
- `scripts/inspect_environment.py`: reproduce the runtime and GPU visibility probes.
- `results/manifest.json`: source revision, input hashes, date, and benchmark settings.
- `results/summary.json`: all device/frame outcomes and raw measurements.
- `results/validation.json`: independent saved-array checks and checkpoint archive CRC verification.
- `scripts/validate_artifacts.py`: reproduce the saved-array and archive checks.
- `results/cpu_*.json`, `results/mps_*.json`: individual configuration evidence.
- `results/*.log`: worker output, warnings, and errors.
- `results/*_tokens.npy`, `results/*_pooled.npy`: extracted embeddings from successful runs.
- `scripts/write_report.py`: regenerate this report from the saved default CPU/MPS run.

Phase 1 CPU and Apple GPU inference is now complete for all four frame budgets. GPU evidence comes from the separate successful Terminal run; restricted agent processes still cannot access Metal.

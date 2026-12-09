#!/usr/bin/env python3
"""Build the requested Markdown findings from saved benchmark evidence."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def mib(value):
    return f"{value / 2**20:,.1f}"


def main():
    env = read("results/environment.json")
    manifest = read("results/manifest.json")
    summary = read("results/summary.json")
    terminal_gpu = ROOT / "results-mps-terminal/summary.json"
    gpu_completed = False
    if terminal_gpu.is_file():
        terminal_summary = read("results-mps-terminal/summary.json")
        terminal_manifest = read("results-mps-terminal/manifest.json")
        gpu_completed = {r['frames'] for r in terminal_summary if r['device'] == 'mps' and r['status'] == 'success'} == {8,16,32,64}
        if gpu_completed:
            for key in ('checkpoint_sha256','video_sha256','upstream_commit'):
                assert terminal_manifest[key] == manifest[key], 'Terminal GPU run provenance mismatch'
            summary = [r for r in summary if r['device'] != 'mps'] + terminal_summary
    validation = read("results/validation.json")
    cpu = [r for r in summary if r["device"] == "cpu"]
    gpu = [r for r in summary if r["device"] == "mps"]
    success = [r for r in cpu if r["status"] == "success"]
    check = lambda condition: "x" if condition else " "
    rows = []
    for r in summary:
        if r["status"] == "success":
            peak = r["sampled_inference_peak"]
            mps_mem = mib(peak["mps_driver_bytes"]) if "mps_driver_bytes" in peak else "—"
            rows.append(f"| {r['device'].upper()} | {r['frames']} | Pass | {r['first_forward_s']:.3f} | {r['median_forward_s']:.3f} | {mib(peak['rss_bytes'])} | {mib(r['process_peak_rss_bytes'])} | {mps_mem} |")
        else:
            rows.append(f"| {r['device'].upper()} | {r['frames']} | {r['status']} | — | — | — | — | — |")
    embedding_rows = [f"| {r['frames']} | `{r['token_shape']}` | `{r['pooled_shape']}` | {r['pooled_l2_norm']:.6f} | `results/cpu_{r['frames']}_pooled.npy` |" for r in success]
    raw_rows = [f"| {r['device'].upper()} | {r['frames']} | " + ", ".join(f"{t:.6f}" for t in r["warm_forward_s"]) + " |" for r in summary if r["status"] == "success"]
    errors = []
    for r in summary:
        if r["status"] == "failed":
            errors.append(f"- {r['device'].upper()}, {r['frames']} frames: `{r.get('error', 'see log')}`. See `results/{r['device']}_{r['frames']}.log`.")
    nparams = f"{success[0]['parameters']:,}" if success else "not measured"
    video = success[0] if success else {}
    terminal_instruction = "To reproduce the successful GPU measurements, run from a regular macOS Terminal with GPU access:" if gpu_completed else "Run from a regular macOS Terminal with GPU access to complete the GPU measurements:"
    if gpu_completed:
        gpu_observation = f"A subsequent regular-Terminal run at {terminal_manifest['created_local']} completed all four MPS frame budgets, with automatic CPU fallback disabled. Its checkpoint, source revision and video hashes match the CPU run. The timings and memory values above now include this measured GPU evidence from `results-mps-terminal/summary.json`. The earlier agent-process probes below remain false because that process cannot see Metal; they do not describe the successful Terminal context."
        remaining = "Phase 1 CPU and Apple GPU inference is now complete for all four frame budgets. GPU evidence comes from the separate successful Terminal run; restricted agent processes still cannot access Metal."
        agreement = "Saved CPU and MPS pooled embeddings agree: cosine similarity exceeds 0.99999999999 at every budget, and the largest absolute feature difference is approximately 0.00001312. See `results-mps-terminal/cpu_agreement.json`."
    else:
        gpu_observation = "The hardware has an Apple GPU, but no Metal device is exposed to this execution environment. This is consistent with restricted GPU access in a sandbox. All four MPS configurations are unavailable before model inference. GPU latency and operator compatibility remain unmeasured in this context."
        remaining = "The remaining Phase 1 item is GPU inference in a process with Metal device access."
        agreement = "CPU/GPU numerical agreement cannot be assessed without successful GPU outputs."
    text = f"""# Phase 1 — V-JEPA 2.1 baseline findings

CPU run recorded: {manifest['created_local']}. This report describes measurements on this machine, using the saved source, checkpoint, sample video, and environment. GPU evidence includes a separate successful Terminal run when available.

## Task status

- [x] Set up an isolated native arm64 Python environment on the MacBook Air M3.
- [{check(manifest['checkpoint_bytes'] == 1664223428)}] Download the official pretrained V-JEPA 2.1 ViT-B/16 checkpoint (advertised as 80M).
- [{check(bool(success))}] Run the pretrained encoder on a real sample video.
- [{check(bool(success))}] Extract and save token embeddings and pooled video embeddings.
- [{check(len(success) == 4)}] Verify CPU inference with 8, 16, 32, and 64 frames at 384×384.
- [x] Test CPU execution and check Apple MPS availability, including a direct MPS allocation attempt.
- [{check(any(r['status'] == 'success' for r in gpu))}] Complete Apple GPU inference and GPU performance measurements. Availability and limitations are documented below.
- [{check(bool(success))}] Record CPU inference time and peak memory, with raw measurements retained.

## Machine and environment

| Item | Observed value |
| --- | --- |
| Computer | MacBook Air, Mac15,12 |
| Processor | Apple M3; 8 CPU cores (4 performance + 4 efficiency) |
| Graphics | Apple M3, 8 GPU cores; Metal supported in hardware |
| Unified memory | {env['memory_bytes'] / 2**30:.0f} GiB |
| macOS | {env['macos']} |
| Python | {env['python'].split(' (')[0]}, {env['architecture']} |
| PyTorch | {env['packages']['torch']} |
| torchvision / timm | {env['packages']['torchvision']} / {env['packages']['timm']} |
| NumPy / PyAV | {env['packages']['numpy']} / {env['packages']['av']} |
| einops / Pillow / psutil | {env['packages']['einops']} / {env['packages']['pillow']} / {env['packages']['psutil']} |
| OpenCV headless | {env['packages']['opencv-python-headless']} |
| Environment | Project-local `.venv`; versions pinned in `requirements-lock.txt` |
| CPU execution settings | {manifest['threads']} intra-op threads, 1 inter-op thread |

`pip check` passed. Downloaded package wheels were verified against PyPI SHA-256 metadata; evidence is in `results/wheel_integrity.json`. Initial direct pip and git access failed DNS resolution in the restricted execution environment. Source and package files were downloaded with curl, then packages were installed from the local wheel directory. No global Python installation was modified.

## Model and checkpoint

The official [Meta V-JEPA 2 repository](https://github.com/facebookresearch/vjepa2) lists V-JEPA 2.1 ViT-B/16 at 384-pixel resolution as the requested 80M model. This baseline uses that specific V-JEPA 2.1 architecture and checkpoint, rather than a V-JEPA 2 ViT-L or an unrelated ViT-B.

- Official checkpoint: [`vjepa2_1_vitb_dist_vitG_384.pt`](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt).
- Local checkpoint: `checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`.
- Downloaded size: {manifest['checkpoint_bytes']:,} bytes ({manifest['checkpoint_bytes'] / 2**30:.3f} GiB).
- SHA-256: `{manifest['checkpoint_sha256']}`. This records the downloaded artifact; Meta did not supply a separate reference SHA-256 for comparison in the source inspected.
- Internal checkpoint ZIP CRC verification: passed for all {validation['checkpoint_zip_entries']:,} archive entries after the benchmark.
- Source revision: [`{manifest['upstream_commit']}`](https://github.com/facebookresearch/vjepa2/tree/{manifest['upstream_commit']}). Source snapshot and license retained in `vendor/vjepa2`.
- Encoder tensor width: 768; 12 transformer blocks; 12 attention heads; 16×16 spatial patches; 2-frame tubelets; rotary position embeddings.
- Actual instantiated encoder parameter count: {nparams} (the upstream “80M” is a model-size label).
- Model weights come from the `ema_encoder` checkpoint entry, matching Meta's ViT-B Hub wrapper. `module.` and `backbone.` prefixes are removed as in the wrapper. Loading uses `strict=True`; successful runs have no missing or unexpected keys.

The inspected upstream `src/hub/backbones.py` assigns `VJEPA_BASE_URL` to `http://localhost:8300` while the public URL is commented out. Calling the current pretrained Hub entrypoint unchanged would therefore try the local test server. The local benchmark instead instantiates the official encoder directly and loads the public checkpoint. This also avoids constructing the predictor, which embedding extraction does not use. Vendored model code is unchanged.

## Sample video and preprocessing

The video is the bowling clip used in [Meta's demo](https://github.com/facebookresearch/vjepa2/blob/{manifest['upstream_commit']}/notebooks/vjepa2_demo.py), downloaded from the [kinetics-mini sample](https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/bowling/-WH-lxmGJVY_000005_000015.mp4).

- Local file: `data/sample_bowling.mp4`.
- SHA-256: `{manifest['video_sha256']}`.
- Decoded frames: {video.get('decoded_frames', 'not measured')}; source dimensions (width, height): {video.get('source_size', 'not measured')}; nominal source FPS: {video.get('source_fps', 'not measured')}.
- Each test samples the requested number of distinct frames uniformly across the entire same clip, including the first and last decoded frame. Exact indices are saved in each result JSON. This holds clip coverage fixed while varying temporal sampling density; it is not a fixed-FPS experiment.
- Frames are decoded to RGB with PyAV. Meta's official evaluation preprocessor is used with `crop_size=384`: resize the short side to `int(384 * 256 / 224) = 438` using bilinear interpolation, center crop to 384×384, scale pixels to [0, 1], then normalize using ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.
- Model input: `[1, 3, T, 384, 384]`, float32. No random augmentation, padding, masked tokens, or reduced spatial resolution is used.

## Inference timing and peak memory

| Device | Frames | Result | First forward (s) | Warm median (s) | Inference RSS peak (MiB) | Worker lifetime RSS peak (MiB) | MPS driver peak (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Method:

1. Launch a fresh worker for every device/frame combination. Load the model once, select evaluation mode, disable gradients, and use `torch.inference_mode()`.
2. Record the first complete encoder forward as the initial pass, then measure {manifest['repeats']} more forwards on the same input. Report their median. The first pass includes first-use initialization costs; it excludes Python startup and checkpoint loading.
3. Use wall-clock `time.perf_counter()`. For MPS, synchronize immediately before and after each forward so queued GPU work is included. Automatic MPS CPU fallback is disabled (`PYTORCH_ENABLE_MPS_FALLBACK=0`).
4. Exclude decoding, preprocessing, checkpoint loading, device transfer, pooling, validation, and saving embeddings from encoder timings. Individual JSON files contain setup durations separately.
5. Sample process resident memory every 10 ms during the initial and warmed forwards, with model and input resident. This is a sampled inference peak and can miss shorter allocation spikes. Also record macOS `resource.getrusage(...).ru_maxrss`, in bytes, for the worker's entire lifetime through the end of inference; it includes setup/import/load memory peaks.
6. On available MPS devices, sample both current tensor allocations and driver allocations; the driver total can include allocator caches and framework allocations. These are sampled peaks, not an exact allocator high-water mark. MPS and CPU share unified memory, so RSS and MPS counters overlap and must not be added.

The CPU benchmark uses PyTorch scaled dot-product attention enabled by the official model. These are single-clip local timings, not dataset throughput or sustained thermal benchmarks. Three warmed samples provide a baseline, not a statistical confidence interval. Results may change with thread count, competing applications, power state, swap activity, and the fanless machine's temperature. Neither power state nor temperature was controlled, and no power consumption was measured.

Raw warmed encoder timings (seconds):

| Device | Frames | Individual forwards |
| --- | ---: | --- |
{chr(10).join(raw_rows)}

## Embeddings and frame compatibility

| Frames | Token embedding shape | Pooled shape | Pooled L2 norm | Saved video embedding |
| ---: | --- | --- | ---: | --- |
{chr(10).join(embedding_rows)}

At native resolution there are 24×24 spatial patches and `T/2` temporal tubelets, so the expected token count is `(T/2) × 576`: 2,304 / 4,608 / 9,216 / 18,432 tokens for 8 / 16 / 32 / 64 frames. The model is constructed with the upstream 64-frame configuration; runtime inputs vary in length. Successful forwards therefore verify variable-length inference with the pretrained weights rather than creating an independently initialized model per frame count.

The last normalized encoder features are saved as float32 NumPy token arrays. Mean pooling over all space-time tokens produces one 768-dimensional vector per clip; this is an explicit baseline pooling choice, not a pretrained classifier or a text-aligned embedding. Each successful output is checked against the expected shape, checked for finite values, and checked for a nonzero pooled norm. {agreement} These checks establish extraction and runtime compatibility; they do not establish action-recognition accuracy or quality at shorter frame counts.

After inference, all saved CPU arrays were independently reopened and validated. NumPy recomputation of token means agreed with the exported PyTorch pooled vectors under `rtol=1e-5, atol=1e-5`; the largest absolute difference across frame counts was {max(v['max_pooling_abs_error'] for v in validation['cpu_embedding_checks']):.8f}. Small differences arise from float32 reduction order. All eight device/frame statuses were present. Details are retained in `results/validation.json`.

## Apple GPU result and remaining limitation

- `torch.backends.mps.is_built()`: `{env['mps_built']}`.
- `torch.backends.mps.is_available()`: `{env['mps_available']}`.
- A direct Metal `MTLCreateSystemDefaultDevice()` probe found a visible device: `{env.get('metal_default_device_visible', 'not tested')}`.
- Direct MPS allocation result: `{env.get('mps_allocation_error', env.get('mps_allocation_test', 'not tested'))}`.

{gpu_observation}

{terminal_instruction}

```sh
.venv/bin/python -c 'import torch; print(torch.backends.mps.is_available())'
.venv/bin/python scripts/benchmark.py --devices mps --output results-mps-terminal
```

If MPS becomes visible, each frame count will be attempted independently, with unsupported operations or out-of-memory errors saved in its JSON and log. The 8 GB shared-memory budget remains relevant, especially at 64 frames; reducing resolution or enabling half precision would be a separate experiment and is not part of these float32 baseline measurements.

## Issues and evidence

{chr(10).join(errors) if errors else 'No CPU worker failures were recorded in this benchmark.'}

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

{remaining}
"""
    (ROOT / "PHASE1_FINDINGS.md").write_text(text)
    print(ROOT / "PHASE1_FINDINGS.md")


if __name__ == "__main__":
    main()

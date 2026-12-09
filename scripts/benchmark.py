#!/usr/bin/env python3
"""Benchmark the official V-JEPA 2.1 ViT-B encoder in isolated workers."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import threading
import time
import traceback
from vjepa_common import load_encoder, preprocess_frames

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def worker(args):
    import av
    import numpy as np
    import psutil
    import torch

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    result = {
        "device": args.device, "frames": args.frames, "status": "started",
        "dtype": "float32", "batch_size": 1, "resolution": [384, 384],
        "torch_version": torch.__version__, "threads": torch.get_num_threads(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
    }
    out_dir = ROOT / args.output
    out_path = out_dir / f"{args.device}_{args.frames}.json"
    write_json(out_path, result)
    if args.device == "mps" and not torch.backends.mps.is_available():
        result.update(status="unavailable", reason="torch.backends.mps.is_available() is False")
        write_json(out_path, result)
        print(json.dumps(result), flush=True)
        return

    try:
        start = time.perf_counter()
        # Two passes avoid retaining every decoded full-resolution video frame.
        with av.open(str(args.video)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else None
            source_size = [stream.codec_context.width, stream.codec_context.height]
            frame_count = sum(1 for _ in container.decode(video=0))
        if frame_count < args.frames:
            raise ValueError(f"Need {args.frames} distinct frames; video has {frame_count}")
        indices = np.linspace(0, frame_count - 1, args.frames, dtype=np.int64)
        selected = set(indices.tolist())
        frames = []
        with av.open(str(args.video)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in selected:
                    frames.append(frame.to_ndarray(format="rgb24"))
        x = preprocess_frames(frames)
        result.update(
            video=str(args.video), decoded_frames=frame_count, source_fps=fps,
            source_size=source_size,
            sampled_indices=indices.tolist(), input_shape=list(x.shape),
            preprocess_s=time.perf_counter() - start,
        )
        del frames
        gc.collect()

        start = time.perf_counter()
        model, model_details = load_encoder(args.checkpoint)
        result.update(model_details)
        result["model_load_s"] = time.perf_counter() - start

        device = torch.device(args.device)
        start = time.perf_counter()
        model = model.to(device)
        x = x.to(device)

        def sync():
            if device.type == "mps":
                torch.mps.synchronize()

        sync()
        result["device_transfer_s"] = time.perf_counter() - start
        process = psutil.Process()
        result["rss_before_inference_bytes"] = process.memory_info().rss
        peak = {"rss_bytes": result["rss_before_inference_bytes"]}
        if device.type == "mps":
            peak.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                        mps_driver_bytes=torch.mps.driver_allocated_memory())
            result["mps_recommended_max_bytes"] = torch.mps.recommended_max_memory()
        stop = threading.Event()

        def sample_memory():
            while not stop.is_set():
                peak["rss_bytes"] = max(peak["rss_bytes"], process.memory_info().rss)
                if device.type == "mps":
                    peak["mps_allocated_bytes"] = max(
                        peak["mps_allocated_bytes"], torch.mps.current_allocated_memory())
                    peak["mps_driver_bytes"] = max(
                        peak["mps_driver_bytes"], torch.mps.driver_allocated_memory())
                stop.wait(0.01)

        monitor = threading.Thread(target=sample_memory, daemon=True)
        monitor.start()
        timings = []
        try:
            with torch.inference_mode():
                for iteration in range(args.repeats + 1):
                    sync()
                    start = time.perf_counter()
                    tokens = model(x)
                    sync()
                    elapsed = time.perf_counter() - start
                    if iteration == 0:
                        result["first_forward_s"] = elapsed
                    else:
                        timings.append(elapsed)
                    print(f"{args.device} {args.frames} frames iteration {iteration}: {elapsed:.4f}s", flush=True)
                    if iteration < args.repeats:
                        del tokens
        finally:
            stop.set()
            monitor.join()
            result.update(
                sampled_inference_peak=peak,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                memory_sample_interval_s=0.01,
            )
        # Save and validate outside the encoder timing and inference memory window.
        tokens_cpu = tokens.float().cpu()
        expected_shape = (1, (args.frames // 2) * 24 * 24, 768)
        assert tuple(tokens_cpu.shape) == expected_shape, (tokens_cpu.shape, expected_shape)
        assert torch.isfinite(tokens_cpu).all().item(), "Nonfinite token embeddings"
        pooled = tokens_cpu.mean(dim=1)
        assert pooled.norm().item() > 0, "Zero pooled embedding"
        np.save(out_dir / f"{args.device}_{args.frames}_tokens.npy", tokens_cpu.numpy())
        np.save(out_dir / f"{args.device}_{args.frames}_pooled.npy", pooled.numpy())
        result.update(
            status="success", token_shape=list(tokens_cpu.shape), pooled_shape=list(pooled.shape),
            embeddings_finite=True, pooled_l2_norm=pooled.norm().item(),
            warm_forward_s=timings, median_forward_s=statistics.median(timings),
            min_forward_s=min(timings), max_forward_s=max(timings),
        )
    except Exception as exc:
        result.update(status="failed", error=repr(exc), traceback=traceback.format_exc(),
                      process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        traceback.print_exc()
    write_json(out_path, result)
    print(json.dumps(result), flush=True)
    if result["status"] == "failed":
        raise SystemExit(1)


def main(args):
    if args.worker:
        worker(args)
        return
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version, "executable": sys.executable,
        "checkpoint": str(args.checkpoint), "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_sha256": sha256(args.checkpoint), "video_sha256": sha256(args.video),
        "upstream_commit": (ROOT / "vendor/vjepa2/UPSTREAM_COMMIT").read_text().strip(),
        "repeats": args.repeats, "warmup": 1, "threads": args.threads,
        "memory_note": "ru_maxrss is bytes on macOS; inference peaks sampled every 10ms. Unified CPU/GPU memory counters overlap; do not add them.",
    }
    write_json(out / "manifest.json", manifest)
    summaries = []
    write_json(out / "summary.json", summaries)
    for device in args.devices:
        for frames in [8, 16, 32, 64]:
            path = out / f"{device}_{frames}.json"
            path.unlink(missing_ok=True)
            for kind in ("tokens", "pooled"):
                (out / f"{device}_{frames}_{kind}.npy").unlink(missing_ok=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", device,
                   "--frames", str(frames), "--repeats", str(args.repeats),
                   "--threads", str(args.threads), "--video", str(args.video),
                   "--checkpoint", str(args.checkpoint), "--output", args.output]
            env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
            print(f"Starting {device} {frames} frames", flush=True)
            with open(out / f"{device}_{frames}.log", "w") as log:
                try:
                    proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          cwd=ROOT, timeout=args.timeout)
                    returncode = proc.returncode
                except subprocess.TimeoutExpired:
                    returncode = "timeout"
            result = json.loads(path.read_text()) if path.exists() else {"device": device, "frames": frames}
            result["returncode"] = returncode
            if result.get("status") in (None, "started"):
                result.update(status="failed", error=f"Worker exited with {returncode}; see log")
            write_json(path, result)
            summaries.append(result)
            write_json(out / "summary.json", summaries)
            print(f"Finished {device} {frames}: {result['status']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--devices", nargs="+", choices=["cpu", "mps"], default=["cpu", "mps"])
    parser.add_argument("--frames", type=int, choices=[8, 16, 32, 64], default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900, help="Seconds allowed for each worker")
    parser.add_argument("--output", default="results")
    parser.add_argument("--video", type=Path, default=ROOT / "data/sample_bowling.mp4")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/vjepa2_1_vitb_dist_vitG_384.pt")
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    main(args)

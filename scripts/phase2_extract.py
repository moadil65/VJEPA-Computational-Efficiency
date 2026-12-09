#!/usr/bin/env python3
"""Resumable frozen-encoder SSv2 extraction with explicit device and provenance."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import statistics
import sys
import threading
import time
import traceback
import uuid

# Set before importing torch. Unsupported MPS ops must fail visibly.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from phase2_prepare import ROOT, digest, read, save
from vjepa_common import load_encoder, preprocess_frames, uniform_indices


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class MemoryMonitor:
    def __init__(self, device):
        import psutil
        self.device = device
        self.process = psutil.Process()
        self.peak = {"rss_bytes": 0}
        self.stop = threading.Event()
        self.errors = []

    def sample(self):
        import torch
        self.peak["rss_bytes"] = max(self.peak["rss_bytes"], self.process.memory_info().rss)
        if self.device == "mps":
            for key, value in (("mps_allocated_bytes", torch.mps.current_allocated_memory()),
                               ("mps_driver_bytes", torch.mps.driver_allocated_memory())):
                self.peak[key] = max(self.peak.get(key, 0), value)

    def loop(self):
        try:
            while not self.stop.wait(.01):
                self.sample()
        except Exception as exc:
            self.errors.append(repr(exc))

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()


def decode(path):
    import av
    frames, timestamps = [], []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            timestamps.append(float(frame.time) if frame.time is not None else None)
    if not frames:
        raise ValueError("No decodable video frames")
    return frames, timestamps


def task_paths(output, video_id, budget):
    return output / "tasks" / f"{video_id}_{budget}.json", output / "embeddings" / f"{video_id}_{budget}.npy"


def valid_cached(output, row, budget, signature):
    import numpy as np
    meta, embedding = task_paths(output, row["video_id"], budget)
    if not meta.exists():
        return None
    item = read(meta)
    if item.get("signature") != signature:
        raise ValueError(f"Provenance changed for cached task {meta}; use another output directory")
    if item.get("status") != "success" or not embedding.is_file():
        return None
    if item["embedding_sha256"] != digest(embedding):
        return None
    array = np.load(embedding, allow_pickle=False)
    if array.shape != (768,) or array.dtype != np.float32 or not np.isfinite(array).all():
        return None
    if item["label"] != row["label"] or item["video_sha256"] != row["video_sha256"]:
        raise ValueError("Cached label/video mismatch")
    return item


def progress(output, rows, budgets, signature, started):
    records = []
    for row in rows:
        for budget in budgets:
            path, _ = task_paths(output, row["video_id"], budget)
            if path.exists():
                record = read(path)
                if record.get("signature") == signature:
                    records.append(record)
    success = [r for r in records if r["status"] == "success"]
    value = {
        "updated_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "expected": len(rows) * len(budgets), "completed": len(success),
        "failed": sum(r["status"] == "failed" for r in records),
        "session_elapsed_s": time.perf_counter() - started,
        "encoder_total_s": sum(r["encoder_s"] for r in success),
        "by_budget": {str(b): sum(r["budget"] == b for r in success) for b in budgets},
    }
    if success:
        value["remaining_encoder_estimate_s"] = max(0, value["expected"] - len(success)) * statistics.mean(r["encoder_s"] for r in success)
    save(output / "progress.json", value)
    return value


def extract(args):
    import numpy as np
    import torch
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("tasks", "embeddings", "attempts"):
        (args.output / name).mkdir(exist_ok=True)
    started = time.perf_counter()
    audit = read(args.audit)
    manifest = read(args.manifest)
    if audit["manifest_sha256"] != digest(args.manifest):
        raise ValueError("Dataset audit does not match the frozen subset")
    rows = audit["videos"]
    if args.smoke:
        # Use only training clips, one from each conceptual contrast; no final-eval peeking.
        rows = [next(r for r in rows if r["split"] == "train" and r["label"] == label and r["status"] == "ready") for label in (0, 2, 4)]
    elif len(rows) != 360 or audit["summary"]["ready"] != 360:
        raise ValueError("Complete extraction requires all 360 selected videos to pass the audit")
    if any(r["status"] != "ready" for r in rows):
        raise ValueError("Selected smoke videos are not all available and decodable")
    budgets = manifest["protocol"]["frame_budgets"]
    if args.budgets:
        budgets = args.budgets
    runtime = {
        "device": args.device, "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(), "torch": torch.__version__,
        "python": sys.version, "mps_cpu_fallback": False,
    }
    if args.device == "mps" and not runtime["mps_available"]:
        save(args.output / "device_status.json", dict(runtime, status="unavailable", reason="No Metal device visible to this process; no CPU fallback was used"))
        raise RuntimeError("MPS unavailable in this process. Run this exact command in a macOS Terminal with GPU access, or explicitly choose --device cpu into a separate output directory.")
    torch.manual_seed(manifest["protocol"]["seed"])
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    provenance = {
        "subset_sha256": digest(args.manifest), "audit_sha256": digest(args.audit),
        "checkpoint_sha256": digest(args.checkpoint),
        "upstream_commit": (ROOT / "vendor/vjepa2/UPSTREAM_COMMIT").read_text().strip(),
        "shared_code_sha256": digest(ROOT / "scripts/vjepa_common.py"),
        "extractor_sha256": digest(Path(__file__)),
        "runtime": runtime, "dtype": "float32", "resolution": 384,
        "pooling": manifest["protocol"]["pooling"], "budgets": budgets,
        "video_ids": [r["video_id"] for r in rows],
    }
    signature = canonical_hash(provenance)
    run_path = args.output / "run.json"
    if run_path.exists() and read(run_path)["signature"] != signature:
        raise ValueError("Run provenance differs from this directory; use a new --output")
    save(run_path, {"signature": signature, "provenance": provenance,
                    "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    # Verify media bytes even when resuming; renamed/replaced videos cannot reuse stale embeddings.
    for row in rows:
        if digest(ROOT / row["video_path"]) != row["video_sha256"]:
            raise ValueError(f"Video changed after audit: {row['video_id']}")
    pending = [(row, b) for row in rows for b in budgets if not valid_cached(args.output, row, b, signature)]
    if not pending:
        print("All requested embeddings already valid; encoder loading skipped", flush=True)
        state = progress(args.output, rows, budgets, signature, started)
        save(args.output / "completion.json", dict(state, complete=True))
        return
    load_start = time.perf_counter()
    model, details = load_encoder(args.checkpoint)
    model.to(args.device)

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    sync()
    save(args.output / "model.json", dict(details, load_and_transfer_s=time.perf_counter() - load_start))
    warmed = set()
    for row in rows:
        order = list(budgets)
        random.Random(42 + int(row["video_id"])).shuffle(order)
        for budget in order:
            if valid_cached(args.output, row, budget, signature):
                continue
            meta_path, embedding_path = task_paths(args.output, row["video_id"], budget)
            record = {
                "signature": signature, "video_id": row["video_id"], "label": row["label"],
                "official_label": row["official_label"], "split": row["split"],
                "inner_fold": row["inner_fold"], "video_sha256": row["video_sha256"],
                "budget": budget, "device": args.device, "status": "started",
                "attempt_id": uuid.uuid4().hex,
                "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            save(meta_path, record)
            attempt_path = args.output / "attempts" / f"{row['video_id']}_{budget}_{record['attempt_id']}.json"
            save(attempt_path, record)
            x = tokens = tokens_cpu = warm_tokens = None
            try:
                with MemoryMonitor(args.device) as monitor:
                    end_to_end_start = time.perf_counter()
                    stage = time.perf_counter()
                    frames, timestamps = decode(ROOT / row["video_path"])
                    record["decode_s"] = time.perf_counter() - stage
                    if len(frames) != row["decoded_frames"]:
                        raise ValueError("Decoded frame count changed after audit")
                    indices = uniform_indices(len(frames), budget)
                    record.update(decoded_frames=len(frames), indices=indices.tolist(),
                                  sampled_timestamps_s=[timestamps[i] for i in indices],
                                  unique_frames=int(len(np.unique(indices))), repeated_frames=budget - len(np.unique(indices)))
                    stage = time.perf_counter()
                    x = preprocess_frames([frames[i] for i in indices])
                    record["preprocess_s"] = time.perf_counter() - stage
                    del frames
                    stage = time.perf_counter()
                    x = x.to(args.device)
                    sync()
                    record["input_transfer_s"] = time.perf_counter() - stage
                    warmup_s = 0.0
                    with torch.inference_mode():
                        if budget not in warmed:
                            stage = time.perf_counter()
                            warm_tokens = model(x)
                            sync()
                            del warm_tokens
                            warmup_s = time.perf_counter() - stage
                            warmed.add(budget)
                        sync()
                        stage = time.perf_counter()
                        tokens = model(x)
                        sync()
                        record["encoder_s"] = time.perf_counter() - stage
                        if tuple(tokens.shape) != (1, budget // 2 * 576, 768):
                            raise ValueError(f"Unexpected token shape: {tokens.shape}")
                        stage = time.perf_counter()
                        tokens_cpu = tokens.float().cpu()
                        embedding = tokens_cpu.mean(dim=1).squeeze(0).numpy().copy()
                        record["output_transfer_and_pool_s"] = time.perf_counter() - stage
                        record["embedding_inference_s"] = time.perf_counter() - end_to_end_start - warmup_s
                    record["warmup_s_excluded"] = warmup_s
                    record["sampled_peak_memory"] = monitor.peak
                    del tokens_cpu, tokens, x
                record["sampled_peak_memory"] = monitor.peak
                record["memory_monitor_errors"] = monitor.errors
                if not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
                    raise ValueError("Invalid pooled embedding")
                stage = time.perf_counter()
                tmp = embedding_path.with_suffix(".npy.tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, embedding, allow_pickle=False)
                tmp.replace(embedding_path)
                record.update(status="success", save_s=time.perf_counter() - stage,
                              pooled_shape=[768], dtype="float32", embedding_sha256=digest(embedding_path),
                              process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            except Exception as exc:
                record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
                print(record["traceback"], file=sys.stderr, flush=True)
                x = tokens = tokens_cpu = warm_tokens = None
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
            record["finished_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            save(attempt_path, record)
            save(meta_path, record)
            state = progress(args.output, rows, budgets, signature, started)
            print(f"{state['completed']}/{state['expected']} complete; {state['failed']} failed | {row['video_id']} {budget}f: {record['status']}", flush=True)
    state = progress(args.output, rows, budgets, signature, started)
    save(args.output / "completion.json", dict(state, complete=state["completed"] == state["expected"]))
    if state["completed"] != state["expected"]:
        raise RuntimeError("Extraction incomplete; inspect task errors and resume with the same command")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--smoke", action="store_true", help="Only three training videos, in a separate output directory")
    parser.add_argument("--budgets", type=int, nargs="+", choices=[8, 16, 32, 64])
    parser.add_argument("--manifest", type=Path, default=ROOT / "phase2/subset.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "phase2/dataset_audit.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/vjepa2_1_vitb_dist_vitG_384.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "phase2/results/mps")
    args = parser.parse_args()
    if args.smoke and args.output == ROOT / "phase2/results/mps":
        parser.error("Smoke tests need a separate --output, e.g. phase2/results/smoke-mps")
    # A process-level file lock prevents concurrent writers from corrupting task state.
    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extract(args)

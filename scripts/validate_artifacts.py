#!/usr/bin/env python3
"""Independently validate saved baseline arrays and the checkpoint archive."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=ROOT / "results")
args = parser.parse_args()
summary = json.loads((args.results / "summary.json").read_text())
manifest = json.loads((args.results / "manifest.json").read_text())
checks = {"cpu": [], "mps": []}
devices = {row["device"] for row in summary}
assert devices, "No device results"
assert {(row["device"], row["frames"]) for row in summary} == {
    (device, frames) for device in devices for frames in (8, 16, 32, 64)
}, "Missing or unexpected device/frame cases"
assert len(summary) == len(devices) * 4, "Duplicate cases"
for row in summary:
    device, frames = row["device"], row["frames"]
    if row["status"] == "unavailable":
        assert device == "mps" and row["mps_available"] is False
        continue
    assert row["status"] == "success" and row["returncode"] == 0, row
    assert row["strict_load"] and not row["missing_keys"] and not row["unexpected_keys"]
    tokens = np.load(args.results / f"{device}_{frames}_tokens.npy", mmap_mode="r")
    pooled = np.load(args.results / f"{device}_{frames}_pooled.npy")
    assert tokens.shape == (1, (frames // 2) * 576, 768)
    assert pooled.shape == (1, 768) and tokens.dtype == pooled.dtype == np.float32
    assert np.isfinite(tokens).all() and np.isfinite(pooled).all()
    assert np.linalg.norm(pooled) > 0
    mean = tokens.mean(axis=1)
    delta = float(np.max(np.abs(mean - pooled)))
    np.testing.assert_allclose(mean, pooled, rtol=1e-5, atol=1e-5)
    checks[device].append({
        "frames": frames, "tokens_shape": list(tokens.shape),
        "pooled_shape": list(pooled.shape), "finite": True,
        "max_pooling_abs_error": delta,
    })
with zipfile.ZipFile(manifest["checkpoint"]) as archive:
    count = len(archive.infolist())
    bad = archive.testzip()
    assert bad is None, bad
validation = {
    "cpu_embedding_checks": checks["cpu"], "mps_embedding_checks": checks["mps"],
    "checkpoint_zip_crc_passed": True, "checkpoint_zip_entries": count,
    "all_requested_cases_recorded": True, "recorded_cases": len(summary),
    "mps_inference": "success" if checks["mps"] else "unavailable; no GPU outputs",
}
(args.results / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
print(json.dumps(validation, indent=2))

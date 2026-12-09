#!/usr/bin/env python3
"""Record Python, hardware, package, and actual Metal/MPS visibility."""
import argparse
import ctypes
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import sys

import psutil
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results/environment.json")
args = parser.parse_args()
result = {
    "python": sys.version, "architecture": platform.machine(),
    "macos": platform.mac_ver()[0], "platform": platform.platform(),
    "logical_cpus": os.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
    "memory_bytes": psutil.virtual_memory().total,
    "mps_built": torch.backends.mps.is_built(),
    "mps_available": torch.backends.mps.is_available(),
    "packages": {name: metadata.version(name) for name in [
        "torch", "torchvision", "timm", "einops", "numpy", "av", "pillow",
        "psutil", "opencv-python-headless",
    ]},
}
try:
    tensor = torch.ones((2, 2), device="mps")
    output = tensor @ tensor
    torch.mps.synchronize()
    result["mps_allocation_test"] = "success"
    result["mps_smoke_result"] = output.cpu().tolist()
except Exception as exc:
    result["mps_allocation_error"] = repr(exc)
if sys.platform == "darwin":
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        result["metal_default_device_visible"] = bool(metal.MTLCreateSystemDefaultDevice())
    except Exception as exc:
        result["metal_probe_error"] = repr(exc)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))

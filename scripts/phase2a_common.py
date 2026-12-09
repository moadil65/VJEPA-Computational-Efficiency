"""Phase 2A paths, isolation, provenance and validation helpers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "phase2a"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["MPLCONFIGDIR"] = str(BASE / "cache/matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

# These existing helpers perform reads only until explicitly given an output path.
from phase2_prepare import digest, read
from phase2_extract import canonical_hash, valid_cached, task_paths

BUDGETS = (8, 16, 32, 64)
EXTRACTION = BASE / "results/mps"
PROBES = BASE / "results/probes"
CHECKPOINT = ROOT / "checkpoints/vjepa2_1_vitb_dist_vitG_384.pt"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name+".", delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen Phase 2A artifact differs: {path}. Preserve this experiment and use a new experiment for changes.")
    else:
        save(path, value)


def verify_original_files():
    reference = BASE / "provenance/original_files.json"
    snapshot = read(reference)["files"]
    # A source-only GitHub distribution intentionally omits local logs, caches
    # and legacy Markdown. Present originals remain strictly checked locally.
    scope_path = BASE / "provenance/publication_scope.json"
    optional_missing = set()
    if scope_path.is_file():
        scope = read(scope_path)
        if scope["original_snapshot_sha256"] != digest(reference):
            raise ValueError("Publication scope does not match the preservation snapshot")
        optional_missing = set(scope["excluded_original_paths"])
        if not optional_missing.issubset(snapshot):
            raise ValueError("Publication scope contains unknown original files")
    changed = [name for name, expected in snapshot.items()
               if (not (ROOT / name).is_file() and name not in optional_missing)
               or ((ROOT / name).is_file() and digest(ROOT / name) != expected)]
    original_phase2 = {name for name in snapshot if name.startswith("phase2/")}
    current_phase2 = {str(path.relative_to(ROOT)) for path in (ROOT / "phase2").rglob("*") if path.is_file()}
    added = sorted(current_phase2 - original_phase2)
    if changed or added:
        raise ValueError(f"Original Phase 2 files changed since preparation: changed={changed}, added={added}")
    return {"protected_files": len(snapshot), "unchanged": True,
            "verified_present": sum((ROOT/name).is_file() for name in snapshot),
            "omitted_from_distribution": sum(not (ROOT/name).is_file() for name in optional_missing)}


def code_hashes():
    paths = sorted((ROOT / "scripts").glob("phase2a_*.py"))
    paths += [ROOT / "scripts" / name for name in (
        "vjepa_common.py", "phase2_prepare.py", "phase2_extract.py", "phase2_probes.py", "phase2_analyze.py")]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def pilot_inputs():
    manifest = read(BASE / "subset.json")
    audit = read(BASE / "dataset_audit.json")
    reservation = read(BASE / "reserved_validation.json")
    if audit["manifest_sha256"] != digest(BASE / "subset.json"):
        raise ValueError("Pilot audit does not match its frozen manifest")
    selected = {r["video_id"] for r in manifest["videos"]}
    reserved = {r["video_id"] for r in reservation["videos"]}
    if len(selected) != 90 or len(reserved) != 90 or selected & reserved:
        raise ValueError("Pilot/reserved ID separation failed")
    if {r["video_id"] for r in audit["videos"]} != selected or audit["summary"]["ready"] != 90:
        raise ValueError("All 90 selected clips must pass the decode audit")
    for split, n in (("train", 10), ("validation", 5)):
        rows = [r for r in manifest["videos"] if r["split"] == split]
        if len(rows) != 6*n or any(sum(r["label"] == c for r in rows) != n for c in range(6)):
            raise ValueError("Pilot split/class counts differ from the protocol")
    return manifest, audit


def cached(output, row, budget, signature):
    result = valid_cached(output, row, budget, signature)
    if result is None:
        return None
    expected = {"video_id": row["video_id"], "label": row["label"], "budget": budget,
                "split": row["split"], "inner_fold": row["inner_fold"],
                "device": "mps", "dtype": "float32", "evidence_kind": "measured_mps"}
    if any(result.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Cached task identity/device/fold mismatch: {row['video_id']}, {budget}")
    if result.get("monitor_errors"):
        raise ValueError("A cached task has an invalid memory measurement")
    return result

#!/usr/bin/env python3
"""Strict MPS-only extraction for the isolated 90-video Phase 2A pilot."""
import gc
import importlib.metadata
import os
import random
import platform
import resource
import sys
import time
import traceback
import uuid

from phase2a_common import (BASE, ROOT, BUDGETS, CHECKPOINT, EXTRACTION, cached,
    canonical_hash, code_hashes, digest, freeze, pilot_inputs, read, save,
    task_paths, verify_original_files)
from phase2_extract import MemoryMonitor, decode, progress
from vjepa_common import load_encoder, preprocess_frames, uniform_indices


def provenance(runtime):
    reference = ROOT / "results/manifest.json"
    expected = read(reference if reference.is_file() else ROOT / "evidence/phase1_cpu.json")
    checkpoint_sha = digest(CHECKPOINT)
    if checkpoint_sha != expected["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the pretrained Phase 1 model")
    relevant = {name: sha for name, sha in code_hashes().items() if name.rsplit("/",1)[-1] in {
        "phase2a_common.py", "phase2a_extract.py", "phase2_prepare.py", "phase2_extract.py", "vjepa_common.py"}}
    return {
        "experiment":"Phase2A", "evidence_kind":"measured_mps", "runtime":runtime,
        "subset_sha256":digest(BASE / "subset.json"), "audit_sha256":digest(BASE / "dataset_audit.json"),
        "reserved_validation_sha256":digest(BASE / "reserved_validation.json"),
        "checkpoint_sha256":checkpoint_sha, "upstream_commit":expected["upstream_commit"],
        "encoder_code_sha256":relevant, "dtype":"float32", "resolution":384,
        "batch_size":1,"budgets":list(BUDGETS), "pooling":"Phase 1 CPU float32 mean of final normalized tokens",
    }


def validate_embeddings(output=EXTRACTION):
    import numpy as np
    manifest, audit = pilot_inputs()
    run = read(output / "run.json")
    if run["signature"] != canonical_hash(run["provenance"]):
        raise ValueError("Extraction run signature is invalid")
    if canonical_hash(provenance(run["provenance"]["runtime"])) != run["signature"]:
        raise ValueError("Checkpoint, reserved ledger, or encoder implementation changed")
    if run["provenance"]["evidence_kind"] != "measured_mps" or run["provenance"]["runtime"]["device"] != "mps":
        raise ValueError("Research results require genuine MPS extraction")
    if run["provenance"]["subset_sha256"] != digest(BASE / "subset.json") or run["provenance"]["audit_sha256"] != digest(BASE / "dataset_audit.json"):
        raise ValueError("Extraction belongs to a different pilot/audit")
    rows = sorted(audit["videos"],key=lambda r:(r["split"],r["label"],int(r["video_id"])))
    for row in rows:
        if digest(ROOT/row["video_path"]) != row["video_sha256"]:
            raise ValueError(f"Pilot media changed: {row['video_id']}")
    records = {}
    for budget in BUDGETS:
        arrays, measurements = [], []
        for row in rows:
            record = cached(output,row,budget,run["signature"])
            if not record:
                raise ValueError(f"Missing/invalid research embedding: {row['video_id']}, {budget}")
            arrays.append(np.load(task_paths(output,row["video_id"],budget)[1],allow_pickle=False))
            measurements.append(record)
        records[budget] = measurements
        array = np.stack(arrays)
        if array.shape != (90,768) or not np.isfinite(array).all():
            raise ValueError("Aligned feature validation failed")
        target = output / f"features_{budget}.npz"
        fields = dict(embeddings=array,
                video_ids=np.array([r["video_id"] for r in rows]), labels=np.array([r["label"] for r in rows]),
                splits=np.array([r["split"] for r in rows]),
                inner_folds=np.array([r["inner_fold"] if r["inner_fold"] is not None else -1 for r in rows]))
        unchanged = False
        if target.is_file():
            try:
                with np.load(target,allow_pickle=False) as previous:
                    unchanged = set(previous.files)==set(fields) and all(np.array_equal(previous[k],v) for k,v in fields.items())
            except (ValueError,OSError):
                unchanged = False
        if not unchanged:
            temporary = target.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:np.savez_compressed(stream,**fields)
            temporary.replace(target)
    expected_names = {f"{r['video_id']}_{b}.npy" for r in rows for b in BUDGETS}
    if {p.name for p in (output/"embeddings").glob("*.npy")} != expected_names:
        raise ValueError("Unexpected embedding files, possibly including non-pilot IDs")
    save(output / "validation.json", {"evidence_kind":"measured_mps", "signature":run["signature"],
        "valid_embeddings":360, "videos":90, "feature_shapes":{str(b):[90,768] for b in BUDGETS},
        "feature_sha256":{str(b):digest(output/f"features_{b}.npz") for b in BUDGETS},
        "ids_labels_splits_folds_hashes_finite_verified":True,"reserved_validation_processed":False})
    return rows, records, run


def extract():
    import numpy as np
    import torch
    verify_original_files()
    manifest, audit = pilot_inputs()
    runtime = {"device":"mps", "torch":str(torch.__version__), "python":sys.version,
               "mps_built":torch.backends.mps.is_built(), "mps_available":torch.backends.mps.is_available(),
               "mps_fallback":False, "threads":4,"interop_threads":1,"macos":platform.mac_ver()[0],
               "packages":{name:importlib.metadata.version(name) for name in ("numpy","av","torchvision","timm","einops","opencv-python-headless")}}
    save(BASE / "validation/mps_preflight.json", runtime)
    if not runtime["mps_available"]:
        raise RuntimeError("MPS is unavailable in this process. No CPU fallback or research embeddings were produced. Run the command in the Terminal where Phase 1 MPS succeeded.")
    torch.manual_seed(42);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    for directory in ("tasks","embeddings","attempts"):
        (EXTRACTION/directory).mkdir(parents=True,exist_ok=True)
    source = provenance(runtime)
    signature = canonical_hash(source)
    freeze(EXTRACTION / "run.json", {"signature":signature,"provenance":source})
    rows = audit["videos"]
    for row in rows:
        if digest(ROOT/row["video_path"]) != row["video_sha256"]:
            raise ValueError(f"Pilot media changed after audit: {row['video_id']}")
    smoke = [next(r for r in rows if r["split"]=="train" and r["label"]==label) for label in (0,2,4)]
    smoke_ids = {r["video_id"] for r in smoke}
    ordered = smoke + [r for r in rows if r["video_id"] not in smoke_ids]
    started = time.perf_counter()
    pending = [(r,b) for r in ordered for b in BUDGETS if not cached(EXTRACTION,r,b,signature)]
    if not pending:
        validate_embeddings()
        progress(EXTRACTION,rows,BUDGETS,signature,started)
        save(EXTRACTION/"completion.json",{"complete":True,"expected":360,"completed":360})
        print("All 360 embeddings validated; encoder loading skipped",flush=True)
        return
    start = time.perf_counter()
    model, details = load_encoder(CHECKPOINT)
    if model.training or any(p.requires_grad or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Encoder must remain frozen, in evaluation mode and FP32")
    model.to("mps");torch.mps.synchronize()
    save(EXTRACTION/"model.json",dict(details,load_and_transfer_s=time.perf_counter()-start))
    warmed = set()
    for row_index,row in enumerate(ordered):
        budgets = list(BUDGETS);random.Random(42+int(row["video_id"])).shuffle(budgets)
        for budget in budgets:
            if cached(EXTRACTION,row,budget,signature):
                continue
            meta,path = task_paths(EXTRACTION,row["video_id"],budget)
            record = {key:row[key] for key in ("video_id","label","official_label","split","inner_fold","video_sha256")}
            record.update(signature=signature,budget=budget,device="mps",dtype="float32",evidence_kind="measured_mps",
                          status="started",attempt_id=uuid.uuid4().hex,started_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            attempt=EXTRACTION/"attempts"/f"{row['video_id']}_{budget}_{record['attempt_id']}.json"
            save(meta,record);save(attempt,record)
            x=tokens=tokens_cpu=warm_tokens=None
            try:
                with MemoryMonitor("mps") as monitor:
                    total_start=time.perf_counter();stage=time.perf_counter()
                    frames,timestamps=decode(ROOT/row["video_path"])
                    record["decode_s"]=time.perf_counter()-stage
                    if len(frames)!=row["decoded_frames"]:raise ValueError("Decode count changed")
                    indices=uniform_indices(len(frames),budget)
                    record.update(indices=indices.tolist(),decoded_frames=len(frames),
                        sampled_timestamps_s=[timestamps[i] for i in indices],unique_frames=len(np.unique(indices)),
                        repeated_frames=budget-len(np.unique(indices)))
                    stage=time.perf_counter();x=preprocess_frames([frames[i] for i in indices]);del frames
                    record["preprocess_s"]=time.perf_counter()-stage
                    if x.dtype!=torch.float32 or tuple(x.shape)!=(1,3,budget,384,384):raise ValueError("Input contract mismatch")
                    stage=time.perf_counter();x=x.to("mps");torch.mps.synchronize()
                    record["input_transfer_s"]=time.perf_counter()-stage
                    warmup_s=0.0
                    with torch.inference_mode():
                        if budget not in warmed:
                            stage=time.perf_counter();warm_tokens=model(x);torch.mps.synchronize();del warm_tokens
                            warmup_s=time.perf_counter()-stage;warmed.add(budget)
                        torch.mps.synchronize();stage=time.perf_counter();tokens=model(x);torch.mps.synchronize()
                        record["encoder_s"]=time.perf_counter()-stage
                        if tuple(tokens.shape)!=(1,budget//2*576,768) or tokens.dtype!=torch.float32:raise ValueError("Output contract mismatch")
                        stage=time.perf_counter();tokens_cpu=tokens.float().cpu()
                        if not torch.isfinite(tokens_cpu).all().item():raise ValueError("Nonfinite encoder output")
                        embedding=tokens_cpu.mean(dim=1).squeeze(0).numpy().copy()
                        record["output_transfer_validate_pool_s"]=time.perf_counter()-stage
                        record["embedding_inference_s"]=time.perf_counter()-total_start-warmup_s
                    del x,tokens,tokens_cpu
                if monitor.errors:raise RuntimeError(f"Memory sampling failed: {monitor.errors}")
                if embedding.shape!=(768,) or not np.isfinite(embedding).all() or np.linalg.norm(embedding)==0:raise ValueError("Invalid pooled vector")
                temporary=path.with_suffix(".npy.tmp")
                with temporary.open("wb") as stream:np.save(stream,embedding,allow_pickle=False)
                temporary.replace(path)
                record.update(status="success",pooled_shape=[768],embedding_sha256=digest(path),
                    sampled_peak_memory=monitor.peak,monitor_errors=monitor.errors,warmup_s_excluded=warmup_s,
                    process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            except Exception as exc:
                record.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
                x=tokens=tokens_cpu=warm_tokens=None;gc.collect();torch.mps.empty_cache()
            record["finished_local"]=time.strftime("%Y-%m-%dT%H:%M:%S%z")
            save(attempt,record);save(meta,record)
            state=progress(EXTRACTION,rows,BUDGETS,signature,started)
            print(f"Phase 2A {state['completed']}/360; {row['video_id']} {budget}f: {record['status']}",flush=True)
            if record["status"]!="success":raise RuntimeError(f"Task failed; traceback retained in {attempt}. Rerun the same command to resume.")
        if row_index==2:
            save(EXTRACTION/"smoke_validation.json",{"success":all(cached(EXTRACTION,r,b,signature) is not None for r in smoke for b in BUDGETS),
                 "video_ids":sorted(smoke_ids),"validated_tasks":12,"counts_toward_360":True})
    del model;gc.collect();torch.mps.empty_cache()
    validate_embeddings()
    save(EXTRACTION/"completion.json",{"complete":True,"expected":360,"completed":360,"session_elapsed_s":time.perf_counter()-started})
    verify_original_files()


if __name__ == "__main__":
    extract()

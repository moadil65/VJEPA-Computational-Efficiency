#!/usr/bin/env python3
"""Select a reproducible nested 60/30 pilot without modifying Phase 2."""
import copy
import random
from types import SimpleNamespace

from phase2a_common import BASE, ROOT, BUDGETS, digest, freeze, read, save, verify_original_files
from phase2_prepare import audit


def selection(parent):
    rng = random.Random(42)
    rows = []
    for cls in parent["protocol"]["classes"]:
        for split, n in (("train", 10), ("validation", 5)):
            candidates = sorted((r for r in parent["videos"] if r["label"] == cls["label"] and r["split"] == split),
                                key=lambda r: int(r["video_id"]))
            chosen = [copy.deepcopy(r) for r in rng.sample(candidates, n)]
            folds = list(range(n))
            random.Random(42+cls["label"]).shuffle(folds)
            fold_for = {index: rank % 5 for rank, index in enumerate(folds)}
            for i, row in enumerate(chosen):
                row["parent_inner_fold"] = row["inner_fold"]
                row["inner_fold"] = fold_for[i] if split == "train" else None
                rows.append(row)
    random.Random(42).shuffle(rows)
    return rows


def prepare():
    verify_original_files()
    parent = read(ROOT / "phase2/subset.json")
    parent_audit = read(ROOT / "phase2/dataset_audit.json")
    if parent_audit["manifest_sha256"] != digest(ROOT / "phase2/subset.json"):
        raise ValueError("Parent subset and audit disagree")
    protocol = copy.deepcopy(parent["protocol"])
    protocol.update(experiment="Phase 2A", train_per_class=10, validation_per_class=5,
                    expected_videos=90, expected_embeddings=360, device="mps",
                    selection="Nested uniform sample without replacement from the frozen Phase 2 subset; seed 42; numeric ID order; class then train/validation order",
                    confirmation_policy="Unused 90 official-validation IDs are reserved: no pilot embedding extraction, predictions, metrics, qualitative review or sampling-algorithm development uses their outcomes.")
    protocol["probe"].update(inner_folds=5,
        fold_sizes={"fit_total":48,"holdout_total":12,"fit_per_class":8,"holdout_per_class":2},
        standardization="Fit normalization only on each fitting fold; final normalization uses 60 training examples only.",
        final_evaluation="30 pilot-validation examples (5/class), after all four probes are selected and frozen; no final-set tuning")
    protocol["analysis"]["scope"] = "Exploratory 90-video nested pilot; 30 validation examples; unused validation reserved for later confirmation. No proposed sampling method."
    freeze(BASE / "config/protocol.json", protocol)
    rows = selection(parent)
    manifest = {"protocol": protocol, "protocol_sha256": digest(BASE / "config/protocol.json"),
                "parent_subset_sha256": digest(ROOT / "phase2/subset.json"),
                "parent_audit_sha256": digest(ROOT / "phase2/dataset_audit.json"), "videos": rows}
    freeze(BASE / "subset.json", manifest)
    selected = {r["video_id"] for r in rows}
    reserved = [{"video_id":r["video_id"],"label":r["label"],"official_label":r["official_label"],"split":"validation"}
                for r in parent["videos"] if r["split"] == "validation" and r["video_id"] not in selected]
    reserved.sort(key=lambda r:(r["label"],int(r["video_id"])))
    freeze(BASE / "reserved_validation.json", {"purpose":"Later confirmation only; do not use outcomes to develop sampling methods",
                                               "parent_subset_sha256":manifest["parent_subset_sha256"],"videos":reserved})
    audit(SimpleNamespace(manifest=BASE / "subset.json", audit=BASE / "dataset_audit.json"))
    current = read(BASE / "dataset_audit.json")
    parent_media = {r["video_id"]:r for r in parent_audit["videos"]}
    for row in current["videos"]:
        if row["status"] != "ready" or row["video_sha256"] != parent_media[row["video_id"]]["video_sha256"]:
            raise ValueError(f"Pilot media differs from parent audit: {row['video_id']}")
    if current["summary"]["cross_split_identical_content"]:
        raise ValueError("Exact duplicate content crosses pilot splits")
    for cls in range(6):
        for fold in range(5):
            if sum(r["split"] == "train" and r["label"] == cls and r["inner_fold"] == fold for r in rows) != 2:
                raise ValueError("Unbalanced pilot CV folds")
    save(BASE / "validation/preparation.json", {"selected":90,"training":60,"validation":30,
         "reserved_validation":90,"nested_parent_membership":True,"five_folds_balanced":True,
         "media_matches_parent":True,"original_files":verify_original_files()})
    print("Phase 2A prepared: 60 train + 30 validation; 90 validation IDs reserved", flush=True)


if __name__ == "__main__":
    prepare()

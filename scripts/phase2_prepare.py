#!/usr/bin/env python3
"""Freeze a balanced SSv2 pilot from official splits, then audit its videos."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def normalize(template):
    return template.replace("[", "").replace("]", "")


def select(args):
    config = read(args.protocol)
    annotations = Path(args.annotations)
    labels = read(annotations / "labels.json")
    source = {s: read(annotations / f"{s}.json") for s in ("train", "validation")}
    ids = {s: {str(r["id"]) for r in source[s]} for s in source}
    assert all(len(ids[s]) == len(source[s]) for s in source), "Duplicate official IDs"
    assert not ids["train"] & ids["validation"], "Official split overlap"
    rng = random.Random(config["seed"])
    rows, counts = [], []
    for cls in config["classes"]:
        assert int(labels[cls["template"]]) == cls["official_label"]
        for split in ("train", "validation"):
            candidates = sorted(
                (r for r in source[split] if normalize(r["template"]) == cls["template"]),
                key=lambda r: int(r["id"]),
            )
            number = config[f"{split}_per_class"]
            assert len(candidates) >= number, (cls, split, len(candidates))
            chosen = rng.sample(candidates, number)
            fold_order = list(range(number))
            random.Random(config["seed"] + cls["label"]).shuffle(fold_order)
            fold_for = {i: rank % config["probe"]["inner_folds"] for rank, i in enumerate(fold_order)}
            counts.append({"label": cls["label"], "template": cls["template"], "split": split,
                           "available": len(candidates), "selected": number})
            for i, row in enumerate(chosen):
                rows.append({
                    "video_id": str(row["id"]), "split": split, "label": cls["label"],
                    "official_label": cls["official_label"], "template": cls["template"],
                    "caption": row["label"], "placeholders": row.get("placeholders", []),
                    "inner_fold": fold_for[i] if split == "train" else None,
                    "video_path": f"data/ssv2/videos/{row['id']}.webm",
                })
    random.Random(config["seed"]).shuffle(rows)
    assert len(rows) == 360 and len({r["video_id"] for r in rows}) == 360
    manifest = {
        "protocol": config, "protocol_sha256": digest(args.protocol),
        "annotation_sha256": {f"{s}.json": digest(annotations / f"{s}.json") for s in ("train", "validation", "labels")},
        "official_split_sizes": {s: len(source[s]) for s in source},
        "official_classes": len(labels), "class_counts": counts, "videos": rows,
    }
    path = Path(args.manifest)
    if path.exists() and read(path) != manifest:
        raise ValueError("Existing frozen selection differs; use a new manifest path")
    save(path, manifest)
    print(json.dumps({"manifest": str(path), "videos": len(rows), "class_counts": counts}, indent=2))


def audit(args):
    import av
    import numpy as np
    manifest = read(args.manifest)
    rows = []
    for item in manifest["videos"]:
        row = dict(item)
        path = ROOT / row["video_path"]
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                fps = float(stream.average_rate) if stream.average_rate else None
                pts = [float(f.time) if f.time is not None else None for f in container.decode(video=0)]
                n = len(pts)
                if n == 0:
                    raise ValueError("Empty decoded video")
                row.update(status="ready", decoded_frames=n, fps=fps,
                           width=stream.codec_context.width, height=stream.codec_context.height,
                           codec=stream.codec_context.name, timestamps_s=pts,
                           duration_s=(pts[-1] - pts[0] + (1 / fps if fps else 0)) if all(p is not None for p in pts) else None,
                           video_sha256=digest(path), bytes=path.stat().st_size,
                           sampling={str(b): {"indices": np.linspace(0, n - 1, b, dtype=np.int64).tolist(),
                                              "unique_frames": min(n, b), "repeated_frames": max(0, b - n)}
                                     for b in manifest["protocol"]["frame_budgets"]})
        except Exception as exc:
            row.update(status="missing" if not path.exists() else "failed", error=repr(exc))
        rows.append(row)
    ready = [r for r in rows if r["status"] == "ready"]
    summary = {"selected": len(rows), "ready": len(ready), "missing_or_failed": len(rows) - len(ready)}
    if ready:
        counts = np.array([r["decoded_frames"] for r in ready])
        durations = [r["duration_s"] for r in ready if r["duration_s"] is not None]
        summary.update(frame_count_min=int(counts.min()), frame_count_median=float(np.median(counts)),
                       frame_count_max=int(counts.max()), frame_count_quantiles=np.quantile(counts, [0, .25, .5, .75, 1]).tolist(),
                       fewer_than_64=int((counts < 64).sum()),
                       duration_quantiles_s=np.quantile(durations, [0, .25, .5, .75, 1]).tolist() if durations else [])
        content = collections.defaultdict(list)
        for row in ready:
            content[row["video_sha256"]].append({"video_id": row["video_id"], "split": row["split"]})
        summary["unique_video_hashes"] = len(content)
        summary["duplicate_content_groups"] = [group for group in content.values() if len(group) > 1]
        summary["cross_split_identical_content"] = [group for group in content.values() if len({r["split"] for r in group}) > 1]
    value = {"manifest_sha256": digest(args.manifest), "summary": summary, "videos": rows}
    if Path(args.audit).exists():
        existing = read(args.audit)
        if all(existing.get(key) == item for key, item in value.items()):
            print("Audit unchanged; retained its existing provenance hash", flush=True)
            print(json.dumps(summary, indent=2))
            return
    save(args.audit, dict(created_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **value))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["select", "audit"])
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/ssv2/annotations")
    parser.add_argument("--protocol", type=Path, default=ROOT / "phase2/config/protocol.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "phase2/subset.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "phase2/dataset_audit.json")
    args = parser.parse_args()
    (select if args.command == "select" else audit)(args)

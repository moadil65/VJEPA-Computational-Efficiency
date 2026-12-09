#!/usr/bin/env python3
"""Train four linear probes with train-only CV; evaluate the frozen held-out set."""
import argparse
import collections
import csv
import json
import math
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "phase2/.matplotlib"))
import numpy as np

from phase2_prepare import ROOT, digest, read, save
from phase2_extract import canonical_hash, valid_cached


def fit_probe(features, labels, regularization, config):
    import torch
    # Only the supplied fitting partition contributes normalization statistics.
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = torch.from_numpy((features - mean) / scale)
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    weights = torch.zeros((features.shape[1], 6), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=config["max_iter"],
        tolerance_grad=config["tolerance_grad"], tolerance_change=config["tolerance_change"],
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        objective = torch.nn.functional.cross_entropy(x @ weights + bias, y) + regularization / 2 * weights.square().sum()
        objective.backward()
        return objective

    optimizer.step(closure)
    final_objective = float(closure().detach())
    gradient_max = max(float(weights.grad.abs().max()), float(bias.grad.abs().max()))
    iterations = optimizer.state[weights].get("n_iter", 0)
    return {
        "weights": weights.detach().numpy().copy(), "bias": bias.detach().numpy().copy(),
        "mean": mean, "scale": scale, "regularization": regularization,
        "optimizer_info": {"iterations": iterations, "objective": final_objective,
                           "max_abs_gradient": gradient_max, "iteration_limit_reached": iterations >= config["max_iter"]},
    }


def predict(probe, features):
    scores = ((np.asarray(features, dtype=np.float64) - probe["mean"]) / probe["scale"]) @ probe["weights"] + probe["bias"]
    return scores.argmax(axis=-1)


def cross_validate(features, labels, folds, config):
    candidates = []
    for regularization in config["lambda_grid"]:
        scores, fits, correct_counts = [], [], []
        for fold in range(config["inner_folds"]):
            fit = folds != fold
            holdout = folds == fold
            assert fit.sum() == 192 and holdout.sum() == 48
            probe = fit_probe(features[fit], labels[fit], regularization, config)
            correct = int((predict(probe, features[holdout]) == labels[holdout]).sum())
            correct_counts.append(correct)
            scores.append(correct / int(holdout.sum()))
            fits.append(probe["optimizer_info"])
        candidates.append({"lambda": regularization, "fold_accuracy": scores,
                           "mean_accuracy": sum(correct_counts) / len(labels), "optimizer_info": fits})
    best = max(candidates, key=lambda result: (result["mean_accuracy"], result["lambda"]))
    return best["lambda"], candidates


def wilson(correct, total):
    z = 1.959963984540054
    p = correct / total
    center = (p + z*z / (2*total)) / (1 + z*z / total)
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return [center-half, center+half]


def load_features(extraction, manifest, audit):
    run = read(extraction / "run.json")
    if run["provenance"]["subset_sha256"] != digest(ROOT / "phase2/subset.json"):
        raise ValueError("Extraction and current frozen subset differ")
    if run["provenance"]["audit_sha256"] != digest(ROOT / "phase2/dataset_audit.json"):
        raise ValueError("Extraction and current video audit differ")
    if len(run["provenance"]["video_ids"]) != 360:
        raise ValueError("Smoke outputs cannot be used for research probe evaluation")
    rows = sorted(manifest["videos"], key=lambda row: (row["split"], row["label"], int(row["video_id"])))
    media = {row["video_id"]: row for row in audit["videos"]}
    features, records = {}, {}
    for budget in (8, 16, 32, 64):
        arrays, measurements = [], []
        for row in rows:
            record = valid_cached(extraction, media[row["video_id"]], budget, run["signature"])
            if not record:
                raise ValueError(f"Missing/invalid embedding: {row['video_id']} at {budget} frames")
            arrays.append(np.load(extraction / "embeddings" / f"{row['video_id']}_{budget}.npy", allow_pickle=False))
            measurements.append(record)
        features[budget] = np.stack(arrays)
        records[budget] = measurements
    return rows, features, records, run


def train_and_evaluate(args):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    manifest = read(ROOT / "phase2/subset.json")
    audit = read(ROOT / "phase2/dataset_audit.json")
    config = manifest["protocol"]["probe"]
    rows, features, records, run = load_features(args.extraction, manifest, audit)
    args.output.mkdir(parents=True, exist_ok=True)
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    ids = np.array([row["video_id"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    folds = np.array([row["inner_fold"] if row["inner_fold"] is not None else -1 for row in rows])
    train, test = splits == "train", splits == "validation"
    assert train.sum() == 240 and test.sum() == 120
    assert not set(ids[train]) & set(ids[test])
    for label in range(6):
        assert sum(train & (labels == label)) == 40 and sum(test & (labels == label)) == 20
        for fold in range(5):
            assert sum(train & (labels == label) & (folds == fold)) == 8
    predictions, results = {}, {}
    for budget in (8, 16, 32, 64):
        x = features[budget]
        np.savez_compressed(args.output / f"features_{budget}.npz", embeddings=x, video_ids=ids,
                            labels=labels, splits=splits, inner_folds=folds)
        # Validation features and labels are never passed to the model-selection function.
        start = time.perf_counter()
        regularization, cv_results = cross_validate(x[train], labels[train], folds[train], config)
        probe = fit_probe(x[train], labels[train], regularization, config)
        training_s = time.perf_counter() - start
        np.savez(args.output / f"probe_{budget}.npz", **{key: probe[key] for key in ("weights", "bias", "mean", "scale", "regularization")})
        pred = predict(probe, x[test])
        predictions[budget] = pred
        confusion = np.zeros((6, 6), dtype=np.int64)
        np.add.at(confusion, (labels[test], pred), 1)
        correct = int((pred == labels[test]).sum())
        # Time individual batch-1 linear heads after fitting, including standardization.
        head_times = []
        for vector in x[test]:
            start = time.perf_counter()
            for _ in range(100):
                predict(probe, vector)
            head_times.append((time.perf_counter() - start) / 100)
        encoder_times = [row["encoder_s"] for row in records[budget]]
        extraction_times = [row["embedding_inference_s"] for row in records[budget]]
        inference_peaks = {key: max(row["sampled_peak_memory"].get(key, 0) for row in records[budget])
                           for key in {key for row in records[budget] for key in row["sampled_peak_memory"]}}
        results[str(budget)] = {
            "top1_accuracy": correct / 120, "correct": correct, "total": 120,
            "wilson_95_ci": wilson(correct, 120), "confusion_matrix": confusion.tolist(),
            "per_class_accuracy": (confusion.diagonal() / confusion.sum(axis=1)).tolist(),
            "selected_lambda": regularization, "cv_results": cv_results,
            "final_fit_optimizer": probe["optimizer_info"], "training_and_cv_s": training_s,
            "train_accuracy_descriptive": float((predict(probe, x[train]) == labels[train]).mean()),
            "encoder_s": {"mean": statistics.mean(encoder_times), "median": statistics.median(encoder_times),
                          "p95": float(np.quantile(encoder_times, .95)), "total": sum(encoder_times)},
            "embedding_inference_s": {"mean": statistics.mean(extraction_times), "median": statistics.median(extraction_times),
                                      "p95": float(np.quantile(extraction_times, .95))},
            "probe_batch1_s": {"mean": statistics.mean(head_times), "median": statistics.median(head_times)},
            "estimated_end_to_end_with_head_s": statistics.mean(extraction_times) + statistics.mean(head_times),
            "sampled_peak_memory": inference_peaks,
        }
        save(args.output / "interim_metrics.json", results)
        print(f"{budget} frames: accuracy {correct}/120 = {correct/120:.2%}; lambda {regularization}", flush=True)
    rng = np.random.default_rng(42)
    y = labels[test]
    bootstrap = np.concatenate([rng.choice(np.flatnonzero(y == label), size=(5000, 20), replace=True) for label in range(6)], axis=1)
    reference = predictions[64] == y
    comparisons, failures = {}, []
    test_rows = [row for row in rows if row["split"] == "validation"]
    for budget in (8, 16, 32, 64):
        correct = predictions[budget] == y
        difference = reference.astype(float) - correct.astype(float)
        loss = float(difference.mean())
        comparisons[str(budget)] = {
            "accuracy_loss_pp": 100 * loss,
            "paired_stratified_bootstrap_95_ci_pp": (100 * np.quantile(difference[bootstrap].mean(axis=1), [.025, .975])).tolist(),
            "correct64_wrong_budget": int((reference & ~correct).sum()),
            "wrong64_correct_budget": int((~reference & correct).sum()),
            "both_wrong": int((~reference & ~correct).sum()),
        }
        for i, row in enumerate(test_rows):
            failures.append(dict(video_id=row["video_id"], label=row["label"], template=row["template"],
                                 budget=budget, prediction=int(predictions[budget][i]),
                                 prediction64=int(predictions[64][i]), correct=bool(correct[i]),
                                 correct64=bool(reference[i]), decoded_frames=media_count(audit, row["video_id"])))
    metrics = {
        "extraction_signature": run["signature"], "protocol_sha256": manifest["protocol_sha256"],
        "probe_code_sha256": digest(Path(__file__)), "torch_version": torch.__version__, "numpy_version": np.__version__,
        "device": run["provenance"]["runtime"]["device"], "validation_video_ids": ids[test].tolist(),
        "metrics": results, "comparisons_to_64": comparisons,
        "evaluation_scope": "6 classes, 120 fixed official-validation videos; no final-set hyperparameter selection",
    }
    save(args.output / "metrics.json", metrics)
    save(args.output / "predictions.json", failures)
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(failures[0]))
        writer.writeheader()
        writer.writerows(failures)
    draw_figures(metrics, manifest["protocol"]["classes"], args.output)


def media_count(audit, video_id):
    return next(row["decoded_frames"] for row in audit["videos"] if row["video_id"] == video_id)


def draw_figures(metrics, classes, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = [8, 16, 32, 64]
    accuracy = np.array([metrics["metrics"][str(b)]["top1_accuracy"] * 100 for b in frames])
    intervals = np.array([metrics["metrics"][str(b)]["wilson_95_ci"] for b in frames]) * 100
    times = [metrics["metrics"][str(b)]["encoder_s"]["median"] for b in frames]
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(frames, accuracy, yerr=np.vstack((accuracy - intervals[:, 0], intervals[:, 1] - accuracy)),
                marker="o", capsize=4, color="#255c99")
    ax.axhline(100/6, linestyle="--", color="gray", label="Uniform chance (16.7%)")
    ax.set(xticks=frames, xlabel="Uniformly sampled input frames", ylabel="Held-out top-1 accuracy (%)",
           ylim=(0, 100), title="SSv2 six-class pilot · 120 held-out videos")
    ax.legend(loc="lower right"); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output / "accuracy_by_frames.png"); fig.savefig(output / "accuracy_by_frames.svg"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(times, accuracy, marker="o", color="#19756b")
    for x, y, b in zip(times, accuracy, frames):
        ax.annotate(f"{b} frames", (x, y), xytext=(7, 7), textcoords="offset points")
    ax.set(xlabel=f"Median encoder latency on {metrics['device'].upper()} (s/video)", ylabel="Held-out top-1 accuracy (%)",
           ylim=(0, 100), title="Accuracy and encoder cost · batch 1, float32, 384×384")
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output / "accuracy_efficiency.png"); plt.close(fig)
    names = ["Push left → right", "Push right → left", "Move up", "Move down", "Lift then hold", "Lift then drop"]
    per_class = np.array([metrics["metrics"][str(b)]["per_class_accuracy"] for b in frames]).T * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(per_class, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax.set(xticks=range(4), xticklabels=frames, yticks=range(6), yticklabels=names,
           xlabel="Input frames", title="Per-class held-out accuracy (%) · 20 videos/class")
    for i in range(6):
        for j in range(4):
            ax.text(j, i, f"{per_class[i,j]:.0f}", ha="center", va="center", color="white" if per_class[i,j] > 55 else "black")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(output / "per_class_accuracy.png"); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, b in zip(axes.flat, frames):
        cm = np.array(metrics["metrics"][str(b)]["confusion_matrix"])
        ax.imshow(cm, vmin=0, vmax=20, cmap="Blues")
        ax.set(xticks=range(6), yticks=range(6), xticklabels=range(6), yticklabels=range(6),
               xlabel="Predicted class ID", ylabel="True class ID", title=f"{b} frames")
        for i in range(6):
            for j in range(6):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i,j] > 10 else "black")
    fig.suptitle("Confusion matrices · class IDs follow the frozen protocol")
    fig.tight_layout(); fig.savefig(output / "confusion_matrices.png"); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction", type=Path, default=ROOT / "phase2/results/mps")
    parser.add_argument("--output", type=Path, default=ROOT / "phase2/results/probes")
    args = parser.parse_args()
    train_and_evaluate(args)

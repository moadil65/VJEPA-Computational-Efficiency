#!/usr/bin/env python3
"""Analyze paired prediction failures and make a deterministic review queue."""
import argparse
import collections
import csv
from pathlib import Path

import numpy as np

from phase2_prepare import ROOT, read, save


def analyze(probes):
    predictions = read(probes / "predictions.json")
    metrics = read(probes / "metrics.json")
    audit = read(ROOT / "phase2/dataset_audit.json")
    media = {r["video_id"]: r for r in audit["videos"]}
    classes = read(ROOT / "phase2/subset.json")["protocol"]["classes"]
    summaries, review = {}, []
    for budget in (8, 16, 32):
        rows = [r for r in predictions if r["budget"] == budget]
        lost = [r for r in rows if r["correct64"] and not r["correct"]]
        gained = [r for r in rows if not r["correct64"] and r["correct"]]
        groups = {}
        for group, rule in (("shorter_than_64", lambda r: r["decoded_frames"] < 64),
                            ("at_least_64", lambda r: r["decoded_frames"] >= 64)):
            subset = [r for r in rows if rule(r)]
            groups[group] = {"n": len(subset),
                             "accuracy": sum(r["correct"] for r in subset) / len(subset) if subset else None,
                             "accuracy64": sum(r["correct64"] for r in subset) / len(subset) if subset else None}
        confusion = collections.Counter((r["label"], r["prediction"]) for r in rows if not r["correct"])
        per_class = []
        for cls in classes:
            sub = [r for r in rows if r["label"] == cls["label"]]
            per_class.append({"label": cls["label"], "template": cls["template"],
                              "accuracy_loss_pp": 100 * (sum(r["correct64"] for r in sub) - sum(r["correct"] for r in sub)) / len(sub),
                              "correct64_wrong_budget": sum(r["correct64"] and not r["correct"] for r in sub),
                              "wrong64_correct_budget": sum(not r["correct64"] and r["correct"] for r in sub)})
        summaries[str(budget)] = {"lost_from_64": len(lost), "gained_over_64": len(gained),
                                  "per_class": per_class, "length_groups": groups,
                                  "most_common_confusions": [{"true": a, "predicted": b, "count": n} for (a,b),n in confusion.most_common(10)]}
        for row in sorted(lost, key=lambda r: int(r["video_id"])):
            data = media[row["video_id"]]
            selected = data["sampling"][str(budget)]["indices"]
            dense = data["sampling"]["64"]["indices"]
            times = [data["timestamps_s"][i] for i in selected]
            gaps = np.diff(times) if all(t is not None for t in times) else []
            review.append(dict(row, sampled_indices=selected,
                               repeated_frames=data["sampling"][str(budget)]["repeated_frames"],
                               max_sample_gap_s=float(max(gaps)) if len(gaps) else None,
                               reference64_unique_indices_not_in_lower=len(set(dense) - set(selected)),
                               causal_event_missed="not established; action-phase timestamps are not annotated"))
    save(probes / "failure_analysis.json", {"by_budget": summaries, "review_queue": review,
                                             "limitations": ["64-frame predictions are a comparison, not ground truth", "Separate probes are retrained per budget", "Missing an event cannot be inferred solely from sampling gaps"]})
    if review:
        with (probes / "failure_review.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(review[0]))
            writer.writeheader(); writer.writerows(review)
    make_contacts(review, media, probes)
    print(f"Analyzed paired predictions; {len(review)} lower-budget regression cases queued for review", flush=True)


def make_contacts(review, media, output):
    from PIL import Image, ImageDraw, ImageFont
    from phase2_extract import decode
    directory = output / "review"
    directory.mkdir(exist_ok=True)
    # The first six 8-frame regressions by numeric video ID; no subjective case cherry-picking.
    rows = [r for r in review if r["budget"] == 8][:6]
    for row in rows:
        data = media[row["video_id"]]
        frames, times = decode(ROOT / data["video_path"])
        width, height, margin = 144, 106, 10
        sheet = Image.new("RGB", (8 * width + 2 * margin, 9 * height + 90), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((margin, 8), f"SSv2 ID {row['video_id']} | true class {row['label']} | 8-frame prediction {row['prediction']} | 64-frame prediction {row['prediction64']}", fill="black")
        draw.text((margin, 28), "Top row: 8 uniform samples. Remaining rows: 64 uniform samples. Frame index and time shown.", fill="black")
        for line, budget in ((0, 8), (1, 64)):
            indices = data["sampling"][str(budget)]["indices"]
            for j, index in enumerate(indices):
                image = Image.fromarray(frames[index]); image.thumbnail((width - 4, height - 24))
                x = margin + (j % 8) * width
                y = 62 + (line + j // 8) * height
                sheet.paste(image, (x, y))
                stamp = f"{times[index]:.2f}s" if times[index] is not None else "time n/a"
                draw.text((x, y + height - 22), f"frame {index} | {stamp}", fill="black")
        sheet.save(directory / f"{row['video_id']}_8_vs_64.jpg", quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, default=ROOT / "phase2/results/probes")
    analyze(parser.parse_args().probes)

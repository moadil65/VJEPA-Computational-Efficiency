#!/usr/bin/env python3
"""Plot decoded frame counts and repeated-frame exposure for the fixed subset."""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "phase2/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2_prepare import ROOT, read, save

audit = read(ROOT / "phase2/dataset_audit.json")
assert audit["summary"]["ready"] == 360, "Dataset figures require all selected videos"
rows = audit["videos"]
output = ROOT / "phase2/results/dataset"
output.mkdir(parents=True, exist_ok=True)
counts = np.array([r["decoded_frames"] for r in rows])
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].hist(counts, bins="auto", color="#255c99", edgecolor="white")
for b, color in ((8,"#888888"),(16,"#3e8f77"),(32,"#ce8b18"),(64,"#b04242")):
    axes[0].axvline(b, linestyle="--", color=color, label=f"{b} frames")
axes[0].set(xlabel="Actual decoded frames per video", ylabel="Videos", title="Frozen SSv2 subset · 360 videos")
axes[0].legend(fontsize=8)
budgets = (8,16,32,64)
affected = [int((counts < b).sum()) for b in budgets]
bars = axes[1].bar([str(b) for b in budgets], affected, color="#6a837b")
axes[1].bar_label(bars, labels=[str(n) for n in affected])
axes[1].set(xlabel="Frame budget", ylabel="Videos requiring repeated indices", ylim=(0,380), title="Short-video exposure under the fixed policy")
fig.tight_layout(); fig.savefig(output / "frame_counts_and_repetitions.png"); plt.close(fig)
names = ["Push L→R","Push R→L","Move up","Move down","Lift/hold","Lift/drop"]
fig, ax = plt.subplots(figsize=(9,4.5))
ax.boxplot([[r["decoded_frames"] for r in rows if r["label"]==label] for label in range(6)], tick_labels=names)
ax.axhline(64, linestyle="--", color="#b04242", label="64-frame budget")
ax.set(ylabel="Actual decoded frames", title="Clip length by class · 60 fixed examples per class")
ax.legend(); fig.tight_layout(); fig.savefig(output / "frame_counts_by_class.png"); plt.close(fig)
save(output / "statistics.json", {
    "fps_counts": {str(fps): sum(r["fps"]==fps for r in rows) for fps in sorted({r["fps"] for r in rows},key=str)},
    "height_counts": {str(h): sum(r["height"]==h for r in rows) for h in sorted({r["height"] for r in rows})},
    "repetition_by_budget": {str(b): {"affected_videos": int((counts<b).sum()),
                                     "total_repeated_positions": int(np.maximum(0,b-counts).sum())} for b in budgets},
})
print(output)

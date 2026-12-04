"""Render the Worker comparison from a published measurement file."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bank_comparison(datasets):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained", sharey=True)
    styles = (("#0b6671", "o", "-"), ("#aa4b23", "s", "--"))
    for axis, metric, title in zip(axes, ("trial_span_seconds", "wall_seconds"), ("Trial window", "End-to-end")):
        for data, (color, marker, line) in zip(datasets, styles):
            label = "MatPool CPU" if data["cloud"] else "Local CPU"
            counts = sorted({run["workers"] for run in data["runs"]})
            values = [[run[metric] for run in data["runs"] if run["workers"] == count] for count in counts]
            axis.plot(counts, [median(group) for group in values], label=label, marker=marker, color=color, linestyle=line)
            for count, group in zip(counts, values):
                axis.scatter([count] * len(group), group, marker=marker, color=color, s=14, zorder=3)
        axis.set(xlabel="Workers", title=title, xticks=[1, 2, 4, 8])
        axis.grid(axis="y", color="#e2e8ec")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Elapsed time (s)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper right")
    figure.suptitle("Bank Marketing · 16 fixed XGBoost trials per run", fontsize=13)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare-with", type=Path, help="Additional Bank benchmark measurements")
    args = parser.parse_args()
    samples = json.loads(args.measurements.read_text(encoding="utf-8"))["results"]
    matplotlib.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    if isinstance(samples, dict):
        datasets = [samples]
        if args.compare_with:
            datasets.append(json.loads(args.compare_with.read_text(encoding="utf-8"))["results"])
        if not samples["fixed_parameters"] or any(
            data[key] != samples[key] for data in datasets for key in ("dataset_sha256", "trials", "fixed_parameters")
        ):
            parser.error("Bank charts require the same dataset and fixed workload in both files.")
        figure = bank_comparison(datasets)
        with args.output.open("xb") as output:
            figure.savefig(output, format="png", dpi=200, facecolor="white")
        return
    counts = (1, 2, 4, 8)
    times = [[row["seconds"] for row in samples if row["mode"] == "fixed" and row["workers"] == count] for count in counts]
    centers = [median(group) for group in times]
    speedups = [centers[0] / center for center in centers]
    figure, (latency, efficiency) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    positions = range(len(counts))
    latency.bar(positions, centers, color="#9dcdd4", width=.56, label="Median")
    for position, group in zip(positions, times):
        offsets = [(i - (len(group) - 1) / 2) * .13 for i in range(len(group))]
        latency.scatter([position + offset for offset in offsets], group, color="#173b55", zorder=3,
                        label="Individual runs" if position == 0 else None)
    latency.set_ylabel("End-to-end time (s)")
    latency.legend(frameon=False)
    efficiency.plot(positions, speedups, color="#0b7883", marker="o", label="Observed speedup")
    efficiency.plot(positions, counts, color="#77818b", linestyle="--", label="Ideal linear speedup")
    for position, value in zip(positions, speedups):
        efficiency.annotate(f"{value:.2f}×", (position, value), xytext=(5, 10), textcoords="offset points")
    efficiency.set_ylabel("Speedup relative to 1 Worker")
    efficiency.legend(frameon=False)
    for axis in (latency, efficiency):
        axis.set_xticks(list(positions), labels=counts)
        axis.set_xlabel("Training Worker processes")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce2e6", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
    with args.output.open("xb") as output:
        figure.savefig(output, format="png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()

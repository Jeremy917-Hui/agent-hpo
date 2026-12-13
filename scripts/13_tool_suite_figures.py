"""Render EXP-01 outcomes from a completed tool-suite journal."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.journal.read_text(encoding="utf-8").splitlines()]
    groups = "ABCD"
    families = {"normal": "Normal", "constraint": "Constraints", "discovery": "Discovery", "recovery": "Recovery"}
    matched = {(row["case"], row["repeat"]) for row in rows if row["group"] == "A"}
    assert len(rows) == len(matched) * len(groups)
    assert all({(r["case"], r["repeat"]) for r in rows if r["group"] == group} == matched for group in groups)

    matplotlib.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    figure, axes = plt.subplots(1, 3, figsize=(12.7, 4.2), layout="constrained", width_ratios=[1.35, 1, 1.22])
    colors = ("#1b6170", "#b05c21", "#547b34", "#64539a")
    markers = ("o", "s", "^", "D")
    for index, (group, color, marker) in enumerate(zip(groups, colors, markers)):
        selected = [row for row in rows if row["group"] == group]
        ratios = []
        for family in families:
            subset = [row for row in selected if row["kind"] == family]
            ratios.append(100 * sum(r["passed"] for r in subset) / len(subset))
        positions = [family + (index - 1.5) * .16 for family in range(len(families))]
        axes[0].scatter(positions, ratios, label=group, marker=marker, color=color, s=42, zorder=3)
        times = [row["planning_ms"] / 1000 for row in selected]
        axes[1].boxplot(times, positions=[index], widths=.56, patch_artist=True,
                        boxprops={"facecolor": color, "alpha": .72}, medianprops={"color": "black"},
                        flierprops={"marker": marker, "markersize": 3, "markeredgecolor": color})
        counts = Counter(call["error"] for row in selected for call in row["calls"]
                         if not call["fixture"] and not call["ok"])
        shown_errors = ("PLAN_EVIDENCE_REQUIRED", "MODEL_ROW_LIMIT", "UNSUPPORTED_METRIC", "MODEL_NOT_FOUND")
        values = [counts[name] for name in shown_errors]
        axes[2].bar([position + (index - 1.5) * .18 for position in range(5)],
                    [*values, sum(counts.values()) - sum(values)], width=.17, color=color,
                    hatch=("", "//", "..", "xx")[index], edgecolor="white", linewidth=.3)

    axes[0].set(title="Task success by family", ylabel="Passed (%)", ylim=(0, 105),
                xticks=range(4), xticklabels=list(families.values()))
    axes[0].legend(title="Group", frameon=False, ncol=4, loc="lower center")
    axes[1].set(title="Planning time", xlabel="Group", ylabel="Seconds", xticks=range(4), xticklabels=list(groups))
    axes[1].set_ylim(bottom=0)
    axes[2].set(title="Agent-selected tool errors", ylabel="Calls", xticks=range(5),
                xticklabels=["Plan\nevidence", "Row\nlimit", "Metric", "Unknown\nmodel", "Other"])
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e7ea")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"EXP-01 · Bank Marketing · {len(matched)} paired task runs per group")
    with args.output.open("xb") as handle:
        figure.savefig(handle, format="png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

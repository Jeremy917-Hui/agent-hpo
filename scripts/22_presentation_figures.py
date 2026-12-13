"""Create the RUC presentation figures from retained experimental evidence.

Use --evidence to point to a retained experiment directory. Outputs default
to a new local directory under tmp/. Existing outputs are backed up.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "02_期末大作业_FinalProject" / "evidence"
if not EVIDENCE.is_dir():
    EVIDENCE = ROOT / "docs" / "evidence"
OUTPUT = ROOT / "tmp" / ("presentation-figures-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
BLUE = "#213F99"
TEAL = "#16807B"
RED = "#A43C32"
GRAY = "#5B6679"
LIGHT = "#E9EDF5"

SOURCE_FILES = {
    "planning": EVIDENCE / "exp01-bank-main-20261204" / "measurements.json",
    "latency": EVIDENCE / "exp01-transport-20261204.json",
    "bank_scaling": EVIDENCE / "bank-matpool-2155530-repeats-20261204.json",
    "santander_scaling": EVIDENCE / "cloud-scaling-satisfaction-20261205-r2" / "summary.json",
    "recovery": EVIDENCE / "bank-cloud-tuning-recovery-20261204.json",
}


def read_evidence(key):
    return json.loads(SOURCE_FILES[key].read_text(encoding="utf-8-sig"))


def prepare_outputs():
    names = ("planning", "latency", "scaling", "cloud-recovery")
    candidates = [OUTPUT / (name + suffix) for name in names for suffix in (".pdf", ".png")]
    candidates.extend((OUTPUT / "figure-data.json", OUTPUT / "README.md"))
    existing = [path for path in candidates if path.exists()]
    if existing:
        backup = ROOT / "tmp" / ("presentation-figure-backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        backup.mkdir(parents=True)
        for path in existing:
            shutil.copy2(path, backup / path.name)
        print("Prior outputs backed up to", backup)
    OUTPUT.mkdir(parents=True, exist_ok=True)


def style():
    font_manager.findfont("SimSun", fallback_to_default=False)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "text.color": "#172D46",
        "axes.labelcolor": "#172D46",
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A4AEBD",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save_figure(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", facecolor="white")
    fig.savefig(OUTPUT / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def planning_figure(data):
    summary = read_evidence("planning")["summary"]
    groups = list("ABCD")
    passed = [summary[group]["passed"] for group in groups]
    totals = [summary[group]["total"] for group in groups]
    assert passed == [67, 68, 68, 72] and totals == [72] * 4
    failed = [total - good for total, good in zip(totals, passed)]
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    fig.subplots_adjust(left=.13, right=.92, bottom=.20, top=.84)
    y = list(range(4))
    ax.barh(y, passed, height=.54, color=BLUE, label="通过")
    ax.barh(y, failed, left=passed, height=.54, color=RED, hatch="//",
            edgecolor="white", linewidth=.3, label="未通过")
    for row, (good, bad) in enumerate(zip(passed, failed)):
        ax.text(good - 2, row, str(good), ha="right", va="center", color="white", fontweight="bold")
        if bad:
            ax.text(good + bad / 2, row, str(bad), ha="center", va="center", color="white", fontsize=11)
        ax.text(73.5, row, f"{good}/72", ha="left", va="center", fontsize=12, fontweight="bold")
    ax.set(yticks=y, yticklabels=groups, xlim=(0, 81), xticks=[0, 18, 36, 54, 72],
           xlabel="规划执行次数")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, linewidth=.7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, frameon=False,
              borderaxespad=0, handlelength=1.3, columnspacing=1.4)
    data["planning"] = {"groups": groups, "passed": passed, "failed": failed, "total": totals}
    save_figure(fig, "planning")


def latency_figure(data):
    source = read_evidence("latency")
    samples = source["samples"]
    rows = []
    paths = ("python", "stdio", "http")
    names = ("Python 直调", "MCP stdio", "MCP HTTP")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=.18, right=.965, bottom=.24, top=.82, wspace=.50)
    for ax, tool, title in zip(axes, ("list_models", "get_model_spec"), ("查询模型目录", "查询模型参数")):
        for i, (path, color) in enumerate(zip(paths, (GRAY, BLUE, TEAL))):
            values = sorted(sample["ms"] for sample in samples if sample["tool"] == tool and sample["path"] == path)
            p50 = statistics.median(values)
            # Use the benchmark's linear-interpolation quantile definition.
            lower = int((len(values) - 1) * .95)
            fraction = (len(values) - 1) * .95 - lower
            p95 = values[lower] * (1 - fraction) + values[lower + 1] * fraction
            frozen = source["summary"][tool][path]
            assert len(values) == 200
            assert abs(p50 - frozen["p50_ms"]) < 1e-10
            assert abs(p95 - frozen["p95_ms"]) < 1e-10
            ax.hlines(i, p50, p95, color=color, linewidth=2)
            ax.plot(p50, i, marker="o", markersize=7, color=color)
            ax.plot(p95, i, marker="|", markersize=12, color=color, markeredgewidth=1.5)
            ax.text(p50, i - .19, f"{p50:.2f}", ha="center", color=color, fontsize=11)
            rows.append({"tool": tool, "path": path, "n": 200, "p50_ms": p50, "p95_ms": p95})
        ax.set(title=title, xlim=(0, 10), xticks=[0, 2, 4, 6, 8, 10], yticks=range(3),
               yticklabels=names, ylim=(2.48, -.58), xlabel="调用耗时（ms）")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, linewidth=.7)
        ax.tick_params(axis="y", length=0)
    axes[1].tick_params(labelleft=True)
    data["latency"] = rows
    save_figure(fig, "latency")


def scaling_figure(data):
    bank = read_evidence("bank_scaling")["results"]["runs"]
    santander = read_evidence("santander_scaling")["records"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7), sharey=False)
    fig.subplots_adjust(left=.09, right=.98, top=.79, bottom=.24, wspace=.29)
    source = []
    for ax, name, records, repeats, color in zip(
        axes, ("Bank Marketing", "Santander 满意度"), (bank, santander), (3, 10), (BLUE, TEAL)
    ):
        medians = []
        for position, workers in enumerate((1, 2, 4, 8)):
            runs = sorted((record for record in records if record["workers"] == workers), key=lambda row: row["block"])
            values = [record["wall_seconds"] for record in runs]
            assert len(values) == repeats
            assert all(record.get("failed", 0) == 0 for record in runs)
            median = statistics.median(values)
            medians.append(median)
            offsets = [(i - (repeats - 1) / 2) * .025 for i in range(repeats)]
            ax.scatter([position + offset for offset in offsets], values, s=24, color=color,
                       alpha=.45, linewidths=.3, edgecolors="white", zorder=3)
            source.append({"task": name, "workers": workers, "wall_seconds": values, "median": median})
        ax.plot(range(4), medians, color=color, marker="D", markersize=5, linewidth=1.6, zorder=4)
        for x, median in enumerate(medians):
            ax.annotate(f"{median:.2f}", (x, median), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=11, color=color, fontweight="bold")
        ax.set(title=f"{name}（每档 {repeats} 次）", xticks=range(4), xticklabels=[1, 2, 4, 8],
               xlim=(-.25, 3.25), xlabel="Worker 数", ylabel="全流程耗时（秒）")
        ax.set_ylim(0, max(record["wall_seconds"] for record in records) * 1.28)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, linewidth=.7)
    data["scaling"] = source
    save_figure(fig, "scaling")


def recovery_figure(data):
    record = next(run for run in read_evidence("recovery")["runs"] if run["phase"] == "ssh_disconnect")
    trials = record["trials"]
    assert len(trials) == 90 and record["complete"] == 89 and record["failed"] == 1
    starts = {trial["worker_id"]: datetime.fromisoformat(trial["started_at"]).timestamp()
              for trial in reversed(trials)}
    worker_ids = sorted(starts, key=starts.get)
    first_time = min(starts.values())
    affected = record["injection"]["worker_id"]
    replacement = worker_ids[-1]
    assert replacement != affected
    rows = {worker: index for index, worker in enumerate(worker_ids)}
    labels = [f"Worker {index + 1}" for index in range(len(worker_ids))]
    labels[-1] = "替补 Worker"
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.subplots_adjust(left=.17, right=.98, bottom=.27, top=.96)
    exported = []
    for trial in trials:
        start = datetime.fromisoformat(trial["started_at"]).timestamp() - first_time
        end = datetime.fromisoformat(trial["finished_at"]).timestamp() - first_time
        color = TEAL if trial["worker_id"] == replacement else BLUE
        if trial["state"] == "FAIL":
            color = RED
        ax.broken_barh([(start, end - start)], (rows[trial["worker_id"]] - .28, .56),
                       facecolors=color, edgecolors="white", linewidth=.4)
        exported.append({"number": trial["number"], "state": trial["state"],
                         "worker": labels[rows[trial["worker_id"]]], "start_seconds": start,
                         "end_seconds": end})
        if trial["number"] == 31:
            assert trial["state"] == "FAIL"
            ax.plot(end, rows[trial["worker_id"]], marker="x", color=RED, markersize=8, markeredgewidth=1.7)
            ax.annotate("第 31 号登记失败", (end, rows[trial["worker_id"]]), xytext=(8, -18),
                        textcoords="offset points", color=RED, fontsize=11,
                        arrowprops={"arrowstyle": "-", "color": RED, "lw": .8})
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="自首个 Trial 开始后的时间（秒）",
           xlim=(0, max(row["end_seconds"] for row in exported) + 2), ylim=(-.65, len(labels) - .35))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, linewidth=.7)
    ax.tick_params(axis="y", length=0)
    data["recovery"] = {"run_id": record["run_id"], "trials": exported,
                        "failed_trial": 31, "complete": 89, "failed": 1,
                        "injection_absolute_time_recorded": False,
                        "first_progress_seconds_after_injection": record["injection"]["first_progress_seconds"]}
    save_figure(fig, "cloud-recovery")


def main():
    global OUTPUT, SOURCE_FILES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE, help="Directory with the five retained measurement inputs.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination for generated charts (default: a new tmp directory).")
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    SOURCE_FILES = {key: args.evidence.resolve() / path.relative_to(EVIDENCE) for key, path in SOURCE_FILES.items()}
    missing = [str(path) for path in SOURCE_FILES.values() if not path.is_file()]
    if missing:
        parser.error("Pass --evidence with the required input files: " + ", ".join(missing))
    prepare_outputs()
    style()
    data = {"sources": {key: {"path": path.relative_to(args.evidence.resolve()).as_posix(),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for key, path in SOURCE_FILES.items()},
            "matplotlib": matplotlib.__version__}
    planning_figure(data)
    latency_figure(data)
    scaling_figure(data)
    recovery_figure(data)
    (OUTPUT / "figure-data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "README.md").write_text(
        "# 汇报图表\n\n"
        "图表由 scripts/22_presentation_figures.py 从正式证据绘制。图中数量和时间的来源、校验值与实际显示数据见 figure-data.json。\n\n"
        "- planning.pdf 为四组规划通过与未通过次数，横轴从零起。\n"
        "- latency.pdf 为两种只读工具的 P50/P95，分位数从各 200 条原始调用记录重算。\n"
        "- scaling.pdf 为四档 Worker 的逐轮全流程耗时与中位数。Bank 每档 3 轮，Santander 每档 10 轮。\n"
        "- cloud-recovery.pdf 为云端断连 Run 的本机 Trial 记录区间。精确注入时刻未保存，因此仅标注第 31 号 Trial 登记失败的位置。横线包含通信和结果登记，不能读作远端拟合区间。\n\n"
        "制作参考了 Scientific Agent Skills 的科学绘图流程。Kassis, Agarwal, He, Patel, and Brueckner (2026), "
        "Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. "
        "https://doi.org/10.48550/arXiv.2609.00065\n",
        encoding="utf-8",
    )
    print("Figures written to", OUTPUT)


if __name__ == "__main__":
    main()

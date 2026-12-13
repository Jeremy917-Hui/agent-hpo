"""Check every fixed-workload block and summarize the worker measurements."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    config = read(root / "config.json")
    counts = config["counts"]
    expected = config["repeats"]
    frozen_plan = {key: value for key, value in config["plan"].items() if key != "cloud_workers"}
    records = []
    for block in range(1, expected + 1):
        for workers in counts:
            path = root / f"block-{block:02d}-workers-{workers}" / "outcome.json"
            row = read(path)
            if row["workers"] != workers or row["budget"] != config["plan"]["total_trials"]:
                raise ValueError(f"Inconsistent recorded treatment: {path}")
            plan = read(path.with_name("plan.json"))
            if plan.pop("cloud_workers", 1) != workers or plan != frozen_plan:
                raise ValueError(f"Plan changed across blocks: {path}")
            ledger = read(path.with_name("trials.json"))
            states = Counter(trial["state"] for trial in ledger)
            if not row["ledger_matches_optuna"] or not row["numbering_complete"] or states["COMPLETE"] != row["completed"]:
                raise ValueError(f"Trial ledger mismatch: {path}")
            records.append({"block": block, **row})
    if len({row["run_id"] for row in records}) != expected * len(counts):
        raise ValueError("Duplicate Run ID in the scaling blocks")

    table = []
    for workers in counts:
        rows = [row for row in records if row["workers"] == workers]
        windows = [row["fit_window_seconds"] for row in rows if row["fit_window_seconds"] is not None]
        wall = [row["wall_seconds"] for row in rows]
        table.append({
            "workers": workers, "runs": len(rows),
            "successful_trials": sum(row["completed"] for row in rows),
            "failed_trials": sum(row["failed"] for row in rows),
            "incomplete_runs": sum(row["status"] != "COMPLETED" for row in rows),
            "wall_median_s": median(wall), "wall_min_s": min(wall), "wall_max_s": max(wall),
            "fit_window_median_s": median(windows) if windows else None,
            "throughput_median": median(row["trials_per_second"] for row in rows),
            "peak_fit_concurrency": max(row["peak_fit_concurrency"] for row in rows),
            "max_prepare_rss_bytes": max((row["max_worker_prepare_rss_bytes"] for row in rows
                                          if row["max_worker_prepare_rss_bytes"] is not None), default=None),
        })
    for row in table:
        row["wall_speedup"] = table[0]["wall_median_s"] / row["wall_median_s"]
        row["fit_window_speedup"] = (table[0]["fit_window_median_s"] / row["fit_window_median_s"]
                                    if table[0]["fit_window_median_s"] and row["fit_window_median_s"] else None)
    return {"config": config, "pilot": read(root / "pilot" / "outcome.json"), "table": table, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report["table"], ensure_ascii=False))


if __name__ == "__main__":
    main()

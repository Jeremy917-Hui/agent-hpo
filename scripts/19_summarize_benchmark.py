"""Aggregate the frozen external benchmark without discarding failed Runs."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    protocol = read(root / "protocol.json")
    tasks = [task for lane in protocol["formal_tasks"].values() for task in lane]
    groups = protocol["groups"]
    repeats = protocol["repeats_per_group"]
    budget = protocol["trial_budget_per_run"]
    outcomes = {}
    for path in root.rglob("outcome.json"):
        row = read(path)
        key = row["task"], row["group"], row["repeat"]
        if key in outcomes:
            raise ValueError(f"Duplicate formal Run: {key}")
        raw_trials = path.with_name("trials.json")
        recovered = path.with_name("ledger-recovered.json")
        trials = None
        if raw_trials.is_file():
            trials = read(raw_trials)
        elif recovered.is_file():
            recovery = read(recovered)
            if not recovery["ledger_matches_optuna"] or recovery["run_id"] != row["run_id"]:
                raise ValueError(f"Wrong recovered ledger: {key}")
            trials = recovery["trials"]
        errors = Counter()
        if trials is not None:
            numbers = [r["number"] for r in trials]
            if numbers != list(range(len(numbers))) or len(trials) > budget:
                raise ValueError(f"Duplicate or excess Trials: {key}")
            complete = sum(r["state"] == "COMPLETE" for r in trials)
            if complete != row["completed_trials"]:
                raise ValueError(f"Inconsistent success count: {key}")
            for t in trials:
                if t["state"] == "FAIL":
                    detail = t.get("error") or {}
                    code = detail.get("code", "UNKNOWN") if isinstance(detail, dict) else detail.split(":")[0]
                    errors[code] += 1
        score = row.get("official_score")
        if row["valid_submission"] and not (score is not None and math.isfinite(score)):
            raise ValueError(f"Invalid official score: {key}")
        outcomes[key] = {**row, "accounted_trials": len(trials) if trials is not None else None,
                         "ledger_source": (raw_trials if raw_trials.is_file() else recovered).relative_to(root).as_posix()
                         if trials is not None else None, "trial_failure_codes": dict(errors)}

    expected = {(task, group, repeat) for task in tasks for group in groups for repeat in range(1, repeats + 1)}
    if set(outcomes) != expected:
        raise ValueError(f"Unexpected experiment coverage. Missing {sorted(expected - set(outcomes))}, "
                         f"extra {sorted(set(outcomes) - expected)}")
    records = [outcomes[t, g, r] for t in tasks for g in groups for r in range(1, repeats + 1)]
    for row in records:
        if row["compliant"] and row["accounted_trials"] is None:
            raise ValueError(f"Missing Trial ledger for approved Run {row['run_id']}")

    data = read(root.parent / "benchmark-data-prepared-20261204.json")["tasks"]
    table = []
    for task in tasks:
        metric = data[task]["metric"]
        direction = -1 if metric in {"mae", "rmsle"} else 1
        for group in groups:
            rows = [outcomes[task, group, r] for r in range(1, repeats + 1)]
            valid = [r for r in rows if r["valid_submission"]]
            scores = [r["official_score"] for r in valid]
            deltas = []
            if group != "optuna":
                for row in valid:
                    reference = outcomes[task, "optuna", row["repeat"]]
                    if reference["valid_submission"]:
                        deltas.append(direction * (row["official_score"] - reference["official_score"]))
            checkpoints = {}
            for checkpoint in ("20", "40", "80"):
                values = [r.get("best_validation_at", {}).get(checkpoint) for r in rows]
                checkpoints[checkpoint] = mid(values)
            table.append({
                "task": task, "metric": metric, "group": group, "runs": len(rows),
                "compliant": sum(r["compliant"] for r in rows), "valid": len(valid),
                "median_score": mid(scores), "minimum_score": min(scores, default=None),
                "maximum_score": max(scores, default=None),
                "accounted_trials": sum(r["accounted_trials"] or 0 for r in rows),
                "successful_trials": sum(r["completed_trials"] for r in rows),
                "median_elapsed_seconds": mid(r.get("elapsed_seconds") for r in rows),
                "median_planning_seconds": mid(r.get("planning_ms", 0) / 1000
                                               if r.get("planning_ms") is not None else None for r in rows),
                "median_tokens": mid(r.get("llm_tokens") for r in rows),
                "paired_wins": sum(d > 1e-12 for d in deltas), "paired_ties": sum(abs(d) <= 1e-12 for d in deltas),
                "paired_losses": sum(d < -1e-12 for d in deltas),
                "median_best_validation_at": checkpoints,
            })
    return {"protocol": protocol, "runs": len(records),
            "compliant": sum(r["compliant"] for r in records),
            "valid": sum(r["valid_submission"] for r in records),
            "accounted_trials": sum(r["accounted_trials"] or 0 for r in records),
            "successful_trials": sum(r["completed_trials"] for r in records),
            "trial_failures": dict(sum((Counter(r["trial_failure_codes"]) for r in records), Counter())),
            "table": table, "outcomes": records}


def mid(values):
    data = [v for v in values if v is not None]
    return median(data) if data else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    args.output.mkdir()
    with (args.output / "benchmark-summary.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
    rows = result["table"]
    with (args.output / "benchmark-groups.csv").open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print({key: result[key] for key in ("runs", "compliant", "valid", "accounted_trials", "successful_trials", "trial_failures")})


if __name__ == "__main__":
    main()

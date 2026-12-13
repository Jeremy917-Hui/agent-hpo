"""Independently rescore preserved predictions using the pinned evaluators."""

import argparse
from importlib import import_module
import json
import math
from pathlib import Path

benchmark = import_module("17_run_benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir()
    data = benchmark.read_json(benchmark.DATA)["tasks"]
    checks = []
    for path in sorted(args.evidence.rglob("outcome.json")):
        record = benchmark.read_json(path)
        if not record["valid_submission"]:
            continue
        task = record["task"]
        score_dir = args.scratch / path.parent.name
        score_dir.mkdir()
        prediction = path.with_name("submission.csv")
        computed = benchmark.official_score(task, data[task], prediction, score_dir)
        original = record["official_score"]
        checks.append({
            "task": task, "group": record["group"], "repeat": record["repeat"], "run_id": record["run_id"],
            "recorded": original, "recomputed": computed["official_score"],
            "matches": math.isclose(original, computed["official_score"], abs_tol=1e-12, rel_tol=1e-12),
            "rows": computed["submission_rows"], "prediction_sha256": benchmark.fingerprint(prediction),
            "evaluator_sha256": computed["official_evaluator"]["sha256"],
        })
    report = {"valid_submissions_replayed": len(checks), "matched": sum(row["matches"] for row in checks), "runs": checks}
    with args.receipt.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
    print("Scoring audit:", report["matched"], "/", len(checks), flush=True)
    if not checks or report["matched"] != len(checks):
        raise RuntimeError("Independent scoring audit did not reproduce every score.")


if __name__ == "__main__":
    main()

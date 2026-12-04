"""Approved experiment rounds and a held-out result locked to one selected Run."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from uuid import uuid4

from app.db import PostgresConnection, lock_metadata_writes
from app.models.base import ModelError
from app.runs import TERMINAL, ExperimentRound, RunPlan, RunStore


def experiment_constraints(plan):
    split_keys = ["random_seed", "validation_fraction", "test_fraction"]
    if plan.execution.split_column:
        split_keys.extend(("split_column", "submission_id_column"))
    return {"dataset_id": plan.dataset_id, "dataset_sha256": plan.dataset_sha256, "target_column": plan.target_column,
            "task_type": plan.task_type.value, "metric": plan.metric, "direction": plan.direction,
            "split": {key: getattr(plan.execution, key) for key in split_keys}}


class IterationStore(RunStore):
    def initialize(self):
        super().initialize()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiment_series (
                    series_id TEXT PRIMARY KEY, actor TEXT NOT NULL, round_limit INTEGER NOT NULL,
                    final_run_id TEXT REFERENCES hpo_runs(run_id), final_json TEXT
                );
                CREATE TABLE IF NOT EXISTS experiment_rounds (
                    series_id TEXT NOT NULL REFERENCES experiment_series(series_id), number INTEGER NOT NULL,
                    run_id TEXT NOT NULL UNIQUE REFERENCES hpo_runs(run_id), PRIMARY KEY(series_id, number)
                );
            """)

    def _series(self, db, series_id, actor=None):
        series = db.execute("SELECT * FROM experiment_series WHERE series_id=?", (series_id,)).fetchone()
        if series is None or (actor is not None and series["actor"] != actor):
            raise ModelError("SERIES_NOT_FOUND", "找不到该多轮实验。", status_code=404)
        rows = db.execute("""SELECT e.number,h.run_id,h.status,h.plan_json,h.best_model,h.best_score,
            h.completed_trials,h.failed_trials,h.pruned_trials,h.error_json FROM experiment_rounds e
            JOIN hpo_runs h ON h.run_id=e.run_id WHERE e.series_id=? ORDER BY e.number""", (series_id,)).fetchall()
        return series, rows

    def _check_parent(self, series, latest, parent_id):
        if series["final_run_id"]:
            raise ModelError("SERIES_FINALIZED", "已锁定最终方案，不能继续调整。", status_code=409)
        if latest["run_id"] != parent_id or latest["status"] not in TERMINAL:
            raise ModelError("ROUND_NOT_CURRENT", "请从最新且已结束的实验轮次继续。", status_code=409)
        if latest["number"] >= series["round_limit"]:
            raise ModelError("ROUND_LIMIT_REACHED", "已达到该系列的实验轮数上限。", status_code=409)

    def register_round(self, db, plan, actor):
        link = plan.iteration
        if link.number == 1:
            db.execute("INSERT INTO experiment_series (series_id,actor,round_limit) VALUES (?,?,?)",
                       (link.series_id, actor, link.limit))
            return
        series, rows = self._series(db, link.series_id, actor)
        latest = rows[-1]
        self._check_parent(series, latest, link.parent_run_id)
        if link.number != latest["number"] + 1 or link.limit != series["round_limit"]:
            raise ModelError("ROUND_NOT_CURRENT", "轮次已经更新，请重新生成方案。", status_code=409)
        if experiment_constraints(plan) != experiment_constraints(RunPlan.model_validate_json(latest["plan_json"])):
            raise ModelError("ROUND_COMPARISON_MISMATCH", "下一轮需沿用同一数据、目标列、指标、随机种子和划分。", status_code=422)

    def followup(self, parent_run_id, actor):
        parent = self.get(parent_run_id)
        link = RunPlan.model_validate(parent["plan"]).iteration
        if link is None:
            raise ModelError("ROUND_NOT_ENABLED", "请从新的多轮验证实验开始，已有测试结果的旧 Run 无法加入。", status_code=409)
        with self.connect() as db:
            series, rows = self._series(db, link.series_id, actor)
            self._check_parent(series, rows[-1], parent_run_id)
        histories = []
        newest = rows[-1]["number"]
        for row in rows:
            plan = RunPlan.model_validate_json(row["plan_json"])
            trials = self.trial_records(row["run_id"])
            successful = defaultdict(list)
            for trial in trials:
                if trial["state"] == "COMPLETE" and trial["value"] is not None:
                    successful[trial["model_name"]].append(trial)
            best = min if plan.direction == "minimize" else max
            models = []
            for name in plan.models:
                scores = successful[name]
                leading = best(scores, key=lambda item: item["value"]) if scores else None
                baseline = next((item["value"] for item in scores if item["is_baseline"]), None)
                summary = {"model": name, "best_validation": leading["value"] if leading else None,
                           "baseline_validation": baseline, "completed_trials": len(scores)}
                if row["number"] >= newest - 1:
                    if leading:
                        summary["best_parameters"] = leading["parameters"]
                    if name in plan.search_space_overrides:
                        summary["search_space_overrides"] = {key: bounds.model_dump(mode="json")
                                                              for key, bounds in plan.search_space_overrides[name].items()}
                models.append(summary)
            error_codes = Counter(item["error"]["code"][:80] for item in trials if item.get("error"))
            if row["error_json"]:
                error_codes[json.loads(row["error_json"]).get("code", "RUN_FAILED")] += 1
            histories.append({"round": row["number"], "status": row["status"], "trial_budget": plan.total_trials,
                              "models": models, "failed_trials": row["failed_trials"], "frequent_errors": error_codes.most_common(3)})
        feedback = {"constraints": experiment_constraints(plan), "rounds": histories}
        if len(json.dumps(feedback, ensure_ascii=False).encode("utf-8")) > 16_000:
            for history in histories:
                for model in history["models"]:
                    model.pop("best_parameters", None)
                    model.pop("search_space_overrides", None)
        return ExperimentRound(series_id=link.series_id, number=link.number + 1, limit=link.limit,
                               parent_run_id=parent_run_id), feedback

    def iteration_status(self, run):
        link = run["plan"].get("iteration")
        if link is None:
            return None
        with self.connect() as db:
            series, rows = self._series(db, link["series_id"])
        latest = rows[-1]
        report = json.loads(series["final_json"]) if series["final_json"] else None
        ready = not series["final_run_id"] and latest["status"] in TERMINAL
        return {**link, "latest_run_id": latest["run_id"], "latest_round": latest["number"],
                "can_continue": ready and latest["run_id"] == run["run_id"] and latest["number"] < series["round_limit"],
                "can_finalize": (ready or series["final_run_id"] is not None) and not report
                and any(row["status"] == "COMPLETED" and row["best_score"] is not None for row in rows),
                "final_run_id": series["final_run_id"], "final_evaluation": report}

    def _reserve_final(self, series_id, actor):
        with self.connect() as db:
            lock_metadata_writes(db)
            series, rows = self._series(db, series_id, actor)
            if series["final_run_id"]:
                return series["final_run_id"], json.loads(series["final_json"]) if series["final_json"] else None
            if not rows or rows[-1]["status"] not in TERMINAL:
                raise ModelError("ROUND_STILL_RUNNING", "请等待当前轮次结束后再进行最终评估。", status_code=409)
            candidates = [row for row in rows if row["status"] == "COMPLETED" and row["best_score"] is not None]
            if not candidates:
                raise ModelError("NO_FINAL_CANDIDATE", "还没有可以进行最终评估的模型。", status_code=409)
            direction = json.loads(rows[0]["plan_json"])["direction"]
            choose = min if direction == "minimize" else max
            winner = choose(candidates, key=lambda row: row["best_score"])["run_id"]
            db.execute("UPDATE experiment_series SET final_run_id=? WHERE series_id=?", (winner, series_id))
            return winner, None

    def finalize(self, run_id, actor, evaluate):
        run = self.get(run_id)
        link = run["plan"].get("iteration")
        if link is None:
            raise ModelError("ROUND_NOT_ENABLED", "该 Run 使用了原来的独立测试流程。", status_code=409)
        series_id = link["series_id"]
        key = int.from_bytes(hashlib.sha256(("final:" + series_id).encode()).digest()[:8], "big", signed=True)
        with self.connect() as db:
            if isinstance(db, PostgresConnection):
                db.execute("SELECT pg_advisory_xact_lock(?)", (key,))
            winner, receipt = self._reserve_final(series_id, actor)
            if receipt is None:
                receipt = evaluate(winner)
                db.execute("UPDATE experiment_series SET final_json=? WHERE series_id=?",
                           (json.dumps(receipt, ensure_ascii=False, allow_nan=False), series_id))
        return receipt


def new_series(limit):
    return ExperimentRound(series_id="series_" + uuid4().hex, number=1, limit=limit)


def evaluate_final_model(store, run_id, result):
    from contextlib import ExitStack

    from app.baseline import load_dataset
    from app.cloud_worker import CloudAdapter, part_indices
    from app.models.registry import get_adapter, spec_snapshot_matches

    run = store.get(run_id)
    plan = RunPlan.model_validate(run["plan"])
    name = result["best_model"]
    if plan.execution.submission_id_column:
        return {"run_id": run_id, "round": plan.iteration.number, "model": name, "metric": plan.metric,
                "score": None, "evaluation": None,
                "submission_path": result["evaluations"]["optimized"]["submission_path"]}
    if not spec_snapshot_matches(name, plan.model_specs[name]):
        raise ModelError("REGISTRY_CHANGED", "入选模型的规格已变化，无法在相同条件下完成最终评估。", status_code=409)
    data, meta = load_dataset(store, plan.dataset_id, plan.target_column, plan.task_type)
    if meta["sha256"] != plan.dataset_sha256:
        raise ModelError("DATASET_CHANGED", "当前数据与冻结方案不一致。", status_code=409)
    adapter = get_adapter(plan.model_specs[name]["framework"])
    prepared = adapter.prepare_data(data, plan.execution)
    splits = part_indices(prepared)
    if json.loads((store.folder(run_id) / "split_indices.json").read_text(encoding="utf-8")) != splits:
        raise ModelError("SPLIT_CHANGED", "历史训练与当前数据划分不一致。", status_code=409)
    spec = plan.search_spec(name)
    params = result["evaluations"]["optimized"]["parameters"]
    with ExitStack() as services:
        cloud_worker = None
        if plan.cloud_target is not None:
            adapter = services.enter_context(CloudAdapter(store.settings, plan, prepared))
            cloud_worker = adapter.prepare(data)
        model = adapter.create_model(spec, params, prepared.schema, plan.execution)
        adapter.train(model, prepared.train, plan.execution, lambda *_: None)
        evaluation = asdict(adapter.evaluate(model, prepared.test, spec.supported_metrics))
    evaluation.pop("predictions")
    return {"run_id": run_id, "round": plan.iteration.number, "model": name,
            "metric": plan.metric, "score": evaluation["metrics"][plan.metric], "evaluation": evaluation,
            **({"cloud_worker": cloud_worker} if cloud_worker else {})}

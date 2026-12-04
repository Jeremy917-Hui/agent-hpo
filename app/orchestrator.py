"""Persist validated plans and atomically bind user approvals to Runs."""

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.agent.contracts import plan_hash
from app.db import lock_metadata_writes
from app.iterations import IterationStore
from app.models.base import ModelError
from app.models.registry import spec_snapshot_matches
from app.runs import RunPlan
from app.telemetry import utc_now

PLAN_ID = re.compile(r"plan_[0-9a-f]{32}\Z")
SUBMISSION_KEY = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
PLAN_LIFETIME = timedelta(hours=1)
AUTO_MAX_TRIALS = 12


def automatic_eligible(plan):
    execution = plan.execution
    return (plan.total_trials <= AUTO_MAX_TRIALS and plan.timeout_seconds <= 600
            and execution.device == "cpu" and execution.cpu_threads == 1 and execution.memory_limit_mb <= 512
            and not plan.expands_default_search and plan.cloud_target is None)


class Orchestrator(IterationStore):
    def initialize(self):
        super().initialize()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiment_plans (
                    plan_id TEXT PRIMARY KEY, actor TEXT NOT NULL, version INTEGER NOT NULL,
                    plan_json TEXT NOT NULL, plan_hash TEXT NOT NULL, created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL, approved_at TEXT, submission_key TEXT UNIQUE,
                    run_id TEXT UNIQUE REFERENCES hpo_runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS experiment_context (
                    plan_id TEXT PRIMARY KEY REFERENCES experiment_plans(plan_id),
                    requested_policy TEXT NOT NULL, effective_policy TEXT NOT NULL,
                    skills_json TEXT NOT NULL, trace_json TEXT NOT NULL, approved_via TEXT
                );
                CREATE TABLE IF NOT EXISTS tracking_exports (
                    run_id TEXT PRIMARY KEY REFERENCES hpo_runs(run_id), receipt_json TEXT NOT NULL
                );
            """)

    def save_plan(self, pending, actor, policy="manual", skills=(), trace=()):
        plan = pending.run_plan
        if plan_hash(plan) != pending.plan_hash:
            raise ModelError("PLAN_CHANGED", "方案内容和指纹不匹配。", status_code=409)
        plan_id = "plan_" + uuid4().hex
        now = datetime.now(timezone.utc)
        expires = now + PLAN_LIFETIME
        effective = "automatic" if policy == "automatic" and automatic_eligible(plan) else "manual"
        calls = [{"round": item["round"], "tool": item["tool_name"], "timestamp": item["timestamp"],
                  "duration_ms": item["duration_ms"], "error": (item["result"].get("error") or {}).get("code")}
                 for item in trace if item["event"] == "tool_result"]
        with self.connect() as db:
            db.execute("""
                INSERT INTO experiment_plans
                    (plan_id, actor, version, plan_json, plan_hash, created_at, expires_at)
                VALUES (?, ?, 1, ?, ?, ?, ?)
            """, (plan_id, actor, plan.model_dump_json(), pending.plan_hash, now.isoformat(), expires.isoformat()))
            db.execute("INSERT INTO experiment_context VALUES(?,?,?,?,?,NULL)",
                       (plan_id, policy, effective, json.dumps(skills), json.dumps(calls)))
        return {"plan_id": plan_id, "version": 1, "plan_hash": pending.plan_hash, "expires_at": expires.isoformat(),
                "requested_policy": policy, "effective_policy": effective, "skills": list(skills)}

    def approve(self, plan_id, version, digest, actor, key, automatic=False):
        if not PLAN_ID.fullmatch(plan_id):
            raise ModelError("PLAN_NOT_FOUND", "方案不存在。", status_code=404)
        if not key or not SUBMISSION_KEY.fullmatch(key):
            raise ModelError("INVALID_IDEMPOTENCY_KEY", "请提供 1–128 位有效的 Idempotency-Key。")
        scope = hashlib.sha256(f"approval:{actor}:{key}".encode()).hexdigest()
        with self.connect() as db:
            lock_metadata_writes(db)
            row = db.execute("SELECT * FROM experiment_plans WHERE plan_id=? AND actor=?", (plan_id, actor)).fetchone()
            if row is None:
                raise ModelError("PLAN_NOT_FOUND", "方案不存在。", status_code=404)
            if row["version"] != version or row["plan_hash"] != digest:
                raise ModelError("PLAN_VERSION_CONFLICT", "审批的方案版本或指纹已变化。", status_code=409)
            collision = db.execute("SELECT plan_id FROM experiment_plans WHERE submission_key=?", (scope,)).fetchone()
            if collision is not None and collision["plan_id"] != plan_id:
                raise ModelError("IDEMPOTENCY_CONFLICT", "此审批请求键已经用于另一份方案。", status_code=409)
            if row["run_id"]:
                if row["submission_key"] != scope:
                    raise ModelError("PLAN_ALREADY_APPROVED", "此方案已经审批。", {"run_id": row["run_id"]}, 409)
                return row["run_id"]
            if datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
                raise ModelError("PLAN_EXPIRED", "待审批方案已过期，请重新生成。", status_code=409)
            plan = RunPlan.model_validate_json(row["plan_json"])
            if plan_hash(plan) != digest:
                raise ModelError("PLAN_CHANGED", "方案快照和指纹不匹配。", status_code=409)
            context = db.execute("SELECT effective_policy FROM experiment_context WHERE plan_id=?", (plan_id,)).fetchone()
            if automatic and (context is None or context["effective_policy"] != "automatic" or not automatic_eligible(plan)):
                raise ModelError("MANUAL_APPROVAL_REQUIRED", "该方案需要人工确认。", status_code=409)
            dataset = db.execute("SELECT sha256,target_column FROM datasets WHERE dataset_id=?", (plan.dataset_id,)).fetchone()
            if dataset is None or dataset["sha256"] != plan.dataset_sha256 or dataset["target_column"] != plan.target_column:
                raise ModelError("DATASET_CHANGED", "数据或已保存的目标列已变化，请重新生成方案。", status_code=409)
            if any(not spec_snapshot_matches(name, plan.model_specs[name]) for name in plan.models):
                raise ModelError("REGISTRY_CHANGED", "模型规格已变化，请重新生成方案。", status_code=409)
            if plan.iteration:
                self.register_round(db, plan, actor)
            run_id = self._submit(db, plan, scope, digest)
            if plan.iteration:
                db.execute("INSERT INTO experiment_rounds VALUES (?,?,?)",
                           (plan.iteration.series_id, plan.iteration.number, run_id))
            db.execute("""
                UPDATE experiment_plans SET approved_at=?,submission_key=?,run_id=? WHERE plan_id=?
            """, (utc_now(), scope, run_id, plan_id))
            db.execute("UPDATE experiment_context SET approved_via=? WHERE plan_id=?",
                       ("automatic" if automatic else "manual", plan_id))
        return run_id

    def run_context(self, run):
        from app.cloud_worker import cloud_trial_workers, read_cloud_receipt

        with self.connect() as db:
            worker = db.execute("SELECT worker_id,state,started_at,updated_at FROM local_workers WHERE worker_id=?",
                                (run["worker_id"],)).fetchone()
            approval = db.execute("""
                SELECT p.plan_id,p.actor,p.version,p.created_at,p.approved_at,
                       c.requested_policy,c.effective_policy,c.approved_via,c.skills_json,c.trace_json
                FROM experiment_plans p LEFT JOIN experiment_context c USING (plan_id) WHERE p.run_id=?
            """, (run["run_id"],)).fetchone()
            tracking = db.execute("SELECT receipt_json FROM tracking_exports WHERE run_id=?",
                                  (run["run_id"],)).fetchone()
        audit = dict(approval) if approval else None
        if audit is not None:
            audit["skills"] = json.loads(audit.pop("skills_json") or "[]")
            audit["trace"] = json.loads(audit.pop("trace_json") or "[]")
        return {"worker": dict(worker) if worker else None, "approval": audit,
                "cloud_worker": read_cloud_receipt(self, run),
                "cloud_trial_workers": cloud_trial_workers(self, run["run_id"]) if run["plan"].get("cloud_target") else {},
                "trial_workers": self.trial_workers(run["run_id"]) if self.settings.app_database_url else [],
                "tracking": json.loads(tracking["receipt_json"]) if tracking else None,
                "iteration": self.iteration_status(run)}

    def save_tracking_receipt(self, run_id, receipt):
        with self.connect() as db:
            db.execute("""INSERT INTO tracking_exports (run_id,receipt_json) VALUES (?,?)
                        ON CONFLICT (run_id) DO UPDATE SET receipt_json=excluded.receipt_json""",
                       (run_id, json.dumps(receipt)))

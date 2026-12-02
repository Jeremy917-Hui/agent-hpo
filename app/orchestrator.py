"""Persist validated plans and atomically bind user approvals to Runs."""

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.agent.contracts import plan_hash
from app.models.base import ModelError
from app.models.registry import get_model_spec
from app.runs import RunPlan, RunStore
from app.telemetry import utc_now

PLAN_ID = re.compile(r"plan_[0-9a-f]{32}\Z")
SUBMISSION_KEY = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
PLAN_LIFETIME = timedelta(hours=1)


class Orchestrator(RunStore):
    def initialize(self):
        super().initialize()
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS experiment_plans (
                    plan_id TEXT PRIMARY KEY, actor TEXT NOT NULL, version INTEGER NOT NULL,
                    plan_json TEXT NOT NULL, plan_hash TEXT NOT NULL, created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL, approved_at TEXT, submission_key TEXT UNIQUE,
                    run_id TEXT UNIQUE REFERENCES hpo_runs(run_id)
                )
            """)

    def save_plan(self, pending, actor):
        plan = pending.run_plan
        if plan_hash(plan) != pending.plan_hash:
            raise ModelError("PLAN_CHANGED", "方案内容和指纹不匹配。", status_code=409)
        plan_id = "plan_" + uuid4().hex
        now = datetime.now(timezone.utc)
        expires = now + PLAN_LIFETIME
        with self.connect() as db:
            db.execute("""
                INSERT INTO experiment_plans
                    (plan_id, actor, version, plan_json, plan_hash, created_at, expires_at)
                VALUES (?, ?, 1, ?, ?, ?, ?)
            """, (plan_id, actor, plan.model_dump_json(), pending.plan_hash, now.isoformat(), expires.isoformat()))
        return {"plan_id": plan_id, "version": 1, "plan_hash": pending.plan_hash, "expires_at": expires.isoformat()}

    def approve(self, plan_id, version, digest, actor, key):
        if not PLAN_ID.fullmatch(plan_id):
            raise ModelError("PLAN_NOT_FOUND", "方案不存在。", status_code=404)
        if not key or not SUBMISSION_KEY.fullmatch(key):
            raise ModelError("INVALID_IDEMPOTENCY_KEY", "请提供 1–128 位有效的 Idempotency-Key。")
        scope = hashlib.sha256(f"approval:{actor}:{key}".encode()).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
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
            dataset = db.execute("SELECT sha256,target_column FROM datasets WHERE dataset_id=?", (plan.dataset_id,)).fetchone()
            if dataset is None or dataset["sha256"] != plan.dataset_sha256 or dataset["target_column"] != plan.target_column:
                raise ModelError("DATASET_CHANGED", "数据或已保存的目标列已变化，请重新生成方案。", status_code=409)
            if any(get_model_spec(name).model_dump(mode="json") != plan.model_specs[name] for name in plan.models):
                raise ModelError("REGISTRY_CHANGED", "模型规格已变化，请重新生成方案。", status_code=409)
            run_id = self._submit(db, plan, scope, digest)
            db.execute("""
                UPDATE experiment_plans SET approved_at=?,submission_key=?,run_id=? WHERE plan_id=?
            """, (utc_now(), scope, run_id, plan_id))
        return run_id

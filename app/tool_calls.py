"""Persistence for Tool Runtime call records (issue #3).

Two outputs, on purpose:

* `tool_call_records` in the application database, so Run/Worker/Trial
  evidence can be joined with `run_id` and `idempotency_key`;
* an append-only `logs/tool_calls.jsonl`, so a measurement run survives even if
  the database is the thing being fault-injected.

Raw payloads and raw results are never stored, only their SHA256: the payload may
carry user data and a result may carry model output.
"""

import json
from app.db import connect
from app.telemetry import utc_now


class ToolCallStore:
    def __init__(self, settings):
        self.settings = settings

    @property
    def log_path(self):
        return self.settings.log_dir / "tool_calls.jsonl"

    def connect(self):
        return connect(self.settings)

    def initialize(self):
        with self.connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS tool_call_records (
                  tool_call_id TEXT PRIMARY KEY,
                  tool_name TEXT NOT NULL,
                  transport TEXT NOT NULL,
                  status TEXT NOT NULL,
                  request_id TEXT, run_id TEXT, worker_id TEXT, trial_number INTEGER,
                  idempotency_key TEXT, attempt_count INTEGER NOT NULL,
                  duration_ms DOUBLE PRECISION NOT NULL, server_ms DOUBLE PRECISION,
                  error_code TEXT, started_at TEXT NOT NULL, record_json TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS tool_call_by_run ON tool_call_records(run_id);
                CREATE INDEX IF NOT EXISTS tool_call_by_key ON tool_call_records(idempotency_key);
            """)

    def write(self, record):
        payload = record.to_dict()
        with self.connect() as connection:
            connection.execute("""INSERT INTO tool_call_records
                (tool_call_id,tool_name,transport,status,request_id,run_id,worker_id,trial_number,
                 idempotency_key,attempt_count,duration_ms,server_ms,error_code,started_at,record_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(tool_call_id) DO UPDATE SET tool_name=excluded.tool_name, transport=excluded.transport,
                status=excluded.status,request_id=excluded.request_id,run_id=excluded.run_id,
                worker_id=excluded.worker_id,trial_number=excluded.trial_number,idempotency_key=excluded.idempotency_key,
                attempt_count=excluded.attempt_count,duration_ms=excluded.duration_ms,server_ms=excluded.server_ms,
                error_code=excluded.error_code,started_at=excluded.started_at,record_json=excluded.record_json""",
                (record.tool_call_id, record.tool_name, record.transport, record.status.value,
                 record.request_id, record.run_id, record.worker_id, record.trial_number,
                 record.idempotency_key, len(record.attempts), record.duration_ms, record.server_ms,
                 (record.error or {}).get("code"), record.started_at,
                 json.dumps(payload, ensure_ascii=False, allow_nan=False)))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({**payload, "written_at": utc_now()}, ensure_ascii=False, allow_nan=False) + "\n")

    def list_calls(self, run_id=None, tool_name=None, limit=100):
        clauses, values = [], []
        if run_id:
            clauses.append("run_id=?")
            values.append(run_id)
        if tool_name:
            clauses.append("tool_name=?")
            values.append(tool_name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT record_json FROM tool_call_records {where} ORDER BY started_at DESC LIMIT ?",
                (*values, limit)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def count(self, run_id=None, tool_name=None):
        clauses, values = [], []
        if run_id:
            clauses.append("run_id=?")
            values.append(run_id)
        if tool_name:
            clauses.append("tool_name=?")
            values.append(tool_name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            return connection.execute(f"SELECT count(*) FROM tool_call_records {where}", values).fetchone()[0]

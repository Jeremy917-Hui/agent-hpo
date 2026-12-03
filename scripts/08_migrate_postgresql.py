"""Back up SQLite and copy App and Optuna records into configured PostgreSQL databases."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.db import lock_metadata_writes
from app.orchestrator import Orchestrator
from app.tool_calls import ToolCallStore


TABLES = ("datasets", "local_workers", "hpo_runs", "hpo_trial_records", "experiment_plans",
          "experiment_context", "experiment_series", "experiment_rounds", "tracking_exports", "tool_call_records")


def take_snapshot(source, destination):
    if not source.is_file():
        raise ValueError(f"Missing SQLite source: {source.name}")
    with destination.open("xb"):
        pass
    with sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as original, sqlite3.connect(destination) as copied:
        original.backup(copied)


def compare_study(study):
    trials = [(trial.number, trial.state.name, trial.values, trial.params, trial.user_attrs) for trial in study.trials]
    return study.direction, study.user_attrs, trials


def copy_optuna(source_path, destination):
    source = "sqlite:///" + source_path.as_posix()
    names = optuna.get_all_study_names(storage=source)
    existing = set(optuna.get_all_study_names(storage=destination))
    for name in names:
        if name not in existing:
            optuna.copy_study(from_study_name=name, from_storage=source, to_storage=destination)
        original = optuna.load_study(study_name=name, storage=source)
        copied = optuna.load_study(study_name=name, storage=destination)
        if compare_study(original) != compare_study(copied):
            raise ValueError(f"Study verification failed: {name}")
    return len(names)


def migrate(settings, snapshots):
    if not settings.app_database_url or not settings.optuna_storage_url:
        raise ValueError("Configure both PostgreSQL URLs before migration")
    snapshots.mkdir(parents=True, exist_ok=False)
    app_snapshot, optuna_snapshot = snapshots / "app.db", snapshots / "optuna.db"
    take_snapshot(settings.database_path, app_snapshot)
    take_snapshot(settings.database_path.with_name("optuna.db"), optuna_snapshot)
    target = Orchestrator(settings)
    target.initialize()
    ToolCallStore(settings).initialize()
    counts = {}
    with sqlite3.connect(app_snapshot.resolve().as_uri() + "?mode=ro", uri=True) as old, target.connect() as new:
        lock_metadata_writes(new)
        if old.execute("SELECT 1 FROM hpo_runs WHERE status IN ('RUNNING','CANCELLING','QUEUED')").fetchone():
            raise ValueError("Let active SQLite Runs finish before migration")
        studies = copy_optuna(optuna_snapshot, settings.optuna_storage_url)
        old_tables = {row[0] for row in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for name in TABLES:
            rows = []
            if name in old_tables:
                cursor = old.execute(f"SELECT * FROM {name}")
                rows = cursor.fetchall()
                if rows:
                    columns = ",".join(column[0] for column in cursor.description)
                    existing = [tuple(row.values()) for row in new.execute(f"SELECT {columns} FROM {name}").fetchall()]
                    if existing and set(rows) != set(existing):
                        raise ValueError(f"Destination has different records in {name}")
                    if not existing:
                        bindings = ",".join("?" for _ in cursor.description)
                        new.executemany(f"INSERT INTO {name} ({columns}) VALUES ({bindings})", rows)
                    actual = [tuple(row.values()) for row in new.execute(f"SELECT {columns} FROM {name}").fetchall()]
                    if set(rows) != set(actual):
                        raise ValueError(f"App records failed verification in {name}")
            if new.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] != len(rows):
                raise ValueError(f"App table count differs in {name}")
            counts[name] = len(rows)
        sequence = old.execute("SELECT COALESCE(MAX(rowid),0) FROM hpo_runs").fetchone()[0]
        if "run_sequence" in old_tables:
            sequence = max(sequence, old.execute("SELECT value FROM run_sequence WHERE slot=1").fetchone()[0])
        new.execute("UPDATE run_sequence SET value=GREATEST(value,?) WHERE slot=1", (sequence,))
    return {"snapshot": str(snapshots), "app_rows": counts, "optuna_studies": studies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", required=True, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(migrate(Settings.load(), arguments.snapshot_dir.resolve()), ensure_ascii=False))

"""PostgreSQL-backed Trial allocation, heartbeats and failure reconciliation."""

import hashlib
import multiprocessing
import os
import time
from contextlib import ExitStack
from threading import Event, Thread
from uuid import uuid4

import optuna
from optuna.trial import TrialState

from app.cloud_worker import CloudAdapter, CloudConnectionError, write_cloud_receipt
from app.db import DATABASE_ERRORS
from app.hpo import Objective, TrialExecutionError, next_budget_model, storage_url, trial_record, trial_work_available
from app.models.base import ModelError
from app.models.registry import get_adapter
from app.runs import RunStore
from app.telemetry import EventLog

HEARTBEAT_SECONDS = 2
STALE_SECONDS = 15


def lock_run(db, run_id):
    key = int.from_bytes(hashlib.sha256(run_id.encode()).digest()[:8], "big", signed=True)
    db.execute("SELECT pg_advisory_xact_lock(?)", (key,))


def owns_run(db, run_id, coordinator, allow_cancelled=False):
    row = db.execute("SELECT worker_id,status,cancel_requested FROM hpo_runs WHERE run_id=?", (run_id,)).fetchone()
    return (row and row["worker_id"] == coordinator and row["status"] in {"RUNNING", "CANCELLING"}
            and (allow_cancelled or not row["cancel_requested"]))


def claim_trial(store, study, run_id, coordinator, worker_id, plan, deadline):
    with store.connect() as db:
        lock_run(db, run_id)
        if time.time() >= deadline or not owns_run(db, run_id, coordinator):
            return None
        worker = db.execute("SELECT state FROM trial_workers WHERE worker_id=?", (worker_id,)).fetchone()
        if not worker or worker["state"] != "IDLE":
            return None
        trials = study.get_trials(deepcopy=False)
        if sum(trial.state != TrialState.WAITING for trial in trials) >= plan.total_trials:
            return None
        model = next_budget_model(plan, trials) if plan.trial_budget else None
        if plan.trial_budget and model is None:
            return None
        trial = study.ask()
        if model is not None:
            trial.set_user_attr("model_name", model)
        trial.set_user_attr("worker_id", worker_id)
        db.execute("UPDATE trial_workers SET state='BUSY',trial_number=?,updated_at=? WHERE worker_id=?",
                   (trial.number, time.time(), worker_id))
        return trial


def settle_trial(store, study, run_id, coordinator, worker_id, number, state, value):
    with store.connect() as db:
        lock_run(db, run_id)
        if not owns_run(db, run_id, coordinator, allow_cancelled=True):
            return
        row = db.execute("SELECT state,trial_number FROM trial_workers WHERE worker_id=?", (worker_id,)).fetchone()
        if row and row["state"] == "BUSY" and row["trial_number"] == number:
            study.tell(number, values=value, state=state, skip_if_finished=True)
            db.execute("UPDATE trial_workers SET state='IDLE',trial_number=NULL,updated_at=? WHERE worker_id=?",
                       (time.time(), worker_id))


def worker_heartbeat(store, worker_id, stopped):
    while not stopped.wait(HEARTBEAT_SECONDS):
        try:
            with store.connect() as db:
                changed = db.execute("UPDATE trial_workers SET updated_at=? WHERE worker_id=? AND state IN ('IDLE','BUSY')",
                                     (time.time(), worker_id)).rowcount
            if not changed:
                return
        except DATABASE_ERRORS:
            continue


def trial_worker(settings, plan, prepared, run_id, coordinator, study_name, worker_id, seed, gate, deadline,
                 cloud_data=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    store = RunStore(settings)
    storage = optuna.storages.RDBStorage(storage_url(settings), skip_table_creation=True,
                                        engine_kwargs={"connect_args": {"connect_timeout": 5}})
    heartbeat_stop = Event()
    heartbeat = Thread(target=worker_heartbeat, args=(store, worker_id, heartbeat_stop), daemon=True)
    services = ExitStack()
    events = EventLog(store.folder(run_id) / f"{worker_id}.events.jsonl", {"run_id": run_id, "worker_id": worker_id})
    try:
        sampler = optuna.samplers.TPESampler(seed=seed, constant_liar=True)
        study = optuna.load_study(study_name=study_name, storage=storage, sampler=sampler)
        cloud_receipt = None
        if cloud_data is not None:
            adapter = services.enter_context(CloudAdapter(settings, plan, prepared))
            cloud_receipt = adapter.prepare(cloud_data)
            write_cloud_receipt(store, run_id, cloud_receipt, worker_id)
            events.emit("cloud_trial_worker_ready", cloud_receipt)
        else:
            adapter = get_adapter(plan.model_specs[plan.models[0]]["framework"])
        with store.connect() as db:
            db.execute("INSERT INTO trial_workers VALUES(?,?,?,?,?,?,NULL)",
                       (worker_id, run_id, os.getpid(), coordinator, "IDLE", time.time()))
        heartbeat.start()
        if not gate.wait(135 if cloud_data is not None else 30):
            return
        objective = Objective(plan, adapter, prepared.schema, prepared.train, prepared.validation,
                              worker_id, events, store, run_id, sync_progress=False, cloud_receipt=cloud_receipt)
        while (trial := claim_trial(store, study, run_id, coordinator, worker_id, plan, deadline.value)) is not None:
            value = None
            try:
                value = objective(trial)
                state = TrialState.COMPLETE
            except optuna.TrialPruned:
                state = TrialState.PRUNED
            except TrialExecutionError:
                state = TrialState.FAIL
            except CloudConnectionError:
                settle_trial(store, study, run_id, coordinator, worker_id, trial.number, TrialState.FAIL, None)
                raise
            settle_trial(store, study, run_id, coordinator, worker_id, trial.number, state, value)
    except CloudConnectionError as error:
        events.emit("cloud_trial_worker_failed", {"code": error.code, "message": str(error)})
    finally:
        services.close()
        heartbeat_stop.set()
        if heartbeat.is_alive():
            heartbeat.join(6)
        with store.connect() as db:
            db.execute("UPDATE trial_workers SET state='STOPPED',updated_at=? WHERE worker_id=? AND state='IDLE'",
                       (time.time(), worker_id))
        storage.remove_session()
        storage.engine.dispose()


def reconcile_workers(store, study, run_id, coordinator, departed, events):
    """Fence old/dead workers before converting their already-consumed Trials to FAIL."""
    with store.connect() as db:
        lock_run(db, run_id)
        rows = db.execute("SELECT * FROM trial_workers WHERE run_id=? AND state IN ('IDLE','BUSY')", (run_id,)).fetchall()
        now, held, fenced = time.time(), set(), set()
        for row in rows:
            key = row["worker_id"]
            if key in departed or row["coordinator_id"] != coordinator or now - row["updated_at"] > STALE_SECONDS:
                db.execute("UPDATE trial_workers SET state='LOST',updated_at=? WHERE worker_id=?", (now, key))
                fenced.add(key)
                events.emit("trial_worker_lost", {"trial_worker_id": key, "trial_number": row["trial_number"]})
            elif row["trial_number"] is not None:
                held.add(row["trial_number"])
        for trial in study.get_trials(deepcopy=False):
            if trial.state == TrialState.RUNNING and trial.number not in held:
                study.tell(trial.number, state=TrialState.FAIL, skip_if_finished=True)
                events.emit("trial_recovered_as_failed", {"trial_number": trial.number})
        return fenced


def optimize_parallel(settings, plan, prepared, run_id, coordinator, study, events, *, cloud_data=None):
    store = RunStore(settings)
    context = multiprocessing.get_context("spawn")
    gate, deadline = context.Event(), context.Value("d", 0)
    processes = {}
    limit = min(plan.cloud_workers if cloud_data is not None else settings.worker_count, plan.total_trials)
    spawned = 0

    def start_worker():
        nonlocal spawned
        worker_id = "trial_worker_" + uuid4().hex
        seed = (plan.execution.random_seed + spawned) % (2**32)
        process = context.Process(target=trial_worker, args=(settings, plan, prepared, run_id, coordinator,
                                  study.study_name, worker_id, seed, gate, deadline, cloud_data), name=worker_id, daemon=True)
        process.start()
        processes[worker_id] = process
        spawned += 1

    reconcile_workers(store, study, run_id, coordinator, set(), events)
    if not trial_work_available(plan, study.get_trials(deepcopy=False)) or store.get(run_id)["cancel_requested"]:
        return
    try:
        for _ in range(limit):
            start_worker()
        boot_deadline = time.monotonic() + (125 if cloud_data is not None else 20)
        while time.monotonic() < boot_deadline:
            ready = {row["worker_id"] for row in store.trial_workers(run_id) if row["state"] == "IDLE"}
            if all(key in ready or not process.is_alive() for key, process in processes.items()):
                break
            time.sleep(.15)
        deadline.value = time.time() + plan.timeout_seconds
        gate.set()
        last_records = None
        while True:
            departed = {key for key, process in processes.items() if not process.is_alive()}
            lost = reconcile_workers(store, study, run_id, coordinator, departed, events)
            for key in departed | (lost & processes.keys()):
                process = processes.pop(key)
                if process.is_alive():
                    process.terminate()
                process.join(5)
            trials = study.get_trials(deepcopy=False)
            records = [trial_record(trial) for trial in trials]
            if records != last_records:
                store.sync_trials(run_id, records)
                last_records = records
            used = sum(trial.state != TrialState.WAITING for trial in trials)
            open_for_work = (trial_work_available(plan, trials) and time.time() < deadline.value
                             and not store.get(run_id)["cancel_requested"])
            if open_for_work:
                for _ in range(min(limit - len(processes), plan.total_trials - used, 2 * limit + 2 - spawned)):
                    start_worker()
            if not processes:
                if open_for_work:
                    raise ModelError("TRIAL_WORKERS_UNAVAILABLE", "Trial Worker 反复退出，请检查 Worker 日志后重试。")
                return
            time.sleep(.35)
    finally:
        for process in processes.values():
            if process.is_alive():
                process.terminate()
            process.join(5)
        reconcile_workers(store, study, run_id, coordinator, set(processes), events)

"""Train on one explicitly approved MatPool instance over a pinned SSH session."""

import base64
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4

from pydantic import Field, StrictInt, ValidationError

from app.baseline import read_dataset_file, write_json
from app.config import DEFAULT_UPLOAD_MIB
from app.models.base import DataPartition, DatasetInput, EvaluationResult, FeatureSchema, FrozenConfig, ModelError, PreparedData, TaskType
from app.models.registry import BOOSTING_PACKAGES, get_adapter, get_model_spec, spec_snapshot_matches
from app.runs import MAX_CLOUD_WORKERS, CloudTarget, RunPlan

MAX_FRAME = 96 * 1024 * 1024
INPUT_FRAME_TARGET = 8 * 1024 * 1024
ROWS_PER_FRAME = 1024
CSV_UPLOAD_CHUNK = 3 * 1024 * 1024
CHUNK_SIZE = 192 * 1024
MAX_ARTIFACT = 512 * 1024 * 1024
PROTOCOL = 1
WORKER_COMMAND = "hpo-worker-v1"


def worker_versions(plan):
    versions = {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")}
    for framework in sorted({spec["framework"] for spec in plan.model_specs.values()} & BOOSTING_PACKAGES.keys()):
        package = BOOSTING_PACKAGES[framework]
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[framework] = version(framework)
    return versions


class CloudProfile(FrozenConfig):
    target: CloudTarget
    host: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,252}$")
    port: StrictInt = Field(ge=1, le=65535)
    username: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}$")
    identity: Path
    known_hosts: Path
    release: str = Field(pattern=r"^[0-9a-f]{64}$")
    cpu_slots: StrictInt = Field(default=4, ge=1)
    memory_mib: StrictInt | None = Field(default=None, ge=1)

    @property
    def worker_limit(self):
        return min(MAX_CLOUD_WORKERS, self.cpu_slots)


def instance_capacity():
    """Read the effective container limits, including the v1 mounts used by MatPool."""
    import psutil

    cpu_slots = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    memory_bytes = psutil.virtual_memory().total

    def read(path):
        try:
            return path.read_text(encoding="ascii").strip()
        except OSError:
            return ""

    root = Path("/sys/fs/cgroup")
    groups = {}
    for entry in read(Path("/proc/self/cgroup")).splitlines():
        _, controllers, group = entry.split(":", 2)
        for controller in controllers.split(","):
            groups[controller] = group.lstrip("/")

    def levels(mount, controller):
        path = mount / groups.get(controller, "")
        yield path
        yield from (parent for parent in path.parents if parent.is_relative_to(mount))

    for path in levels(root, ""):
        limits = read(path / "cpu.max").split()
        if len(limits) == 2 and limits[0].isdigit() and limits[1].isdigit() and int(limits[1]) > 0:
            cpu_slots = min(cpu_slots, max(1, int(limits[0]) // int(limits[1])))
        memory = read(path / "memory.max")
        if memory.isdigit() and int(memory) > 0:
            memory_bytes = min(memory_bytes, int(memory))
    for controller in ("cpu", "memory"):
        mounts = (root / "cpu", root / "cpu,cpuacct") if controller == "cpu" else (root / "memory",)
        for mount in mounts:
            for path in levels(mount, controller):
                quota, period = read(path / "cpu.cfs_quota_us"), read(path / "cpu.cfs_period_us")
                if quota.isdigit() and period.isdigit() and int(period) > 0:
                    cpu_slots = min(cpu_slots, max(1, int(quota) // int(period)))
                memory = read(path / "memory.limit_in_bytes")
                if memory.isdigit() and int(memory) > 0:
                    memory_bytes = min(memory_bytes, int(memory))
    return {"cpu_slots": cpu_slots, "memory_mib": max(1, memory_bytes // 1024**2)}


class CloudConnectionError(ModelError):
    pass


def profile_path(settings):
    return settings.database_path.parent / "cloud-worker.json"


def load_cloud_profile(settings):
    path = profile_path(settings)
    if not path.is_file():
        return None
    try:
        profile = CloudProfile.model_validate_json(path.read_bytes())
        if profile.identity.is_file() and profile.known_hosts.is_file():
            return profile
    except (OSError, ValidationError):
        pass
    raise CloudConnectionError("CLOUD_WORKER_PROFILE_INVALID", "云端 Worker 的本机连接配置不可用。", status_code=503)


def validate_cloud_capacity(plan, cpu_slots, memory_mib):
    if plan.cloud_workers > min(cpu_slots, MAX_CLOUD_WORKERS):
        raise CloudConnectionError("CLOUD_CPU_CAPACITY", f"当前云机最多接受 {min(cpu_slots, MAX_CLOUD_WORKERS)} 个单线程 Worker。")
    parallel_trials = min(plan.cloud_workers, plan.total_trials)
    planned_memory = parallel_trials * plan.execution.memory_limit_mb
    if memory_mib is not None and planned_memory > memory_mib:
        raise CloudConnectionError("CLOUD_MEMORY_CAPACITY", f"方案的并发内存预算合计 {planned_memory} MiB，超过实例的 {memory_mib} MiB 配额。")


def cloud_profile_for_plan(settings, plan):
    profile = load_cloud_profile(settings)
    if profile is None or profile.target != plan.cloud_target:
        raise CloudConnectionError("CLOUD_TARGET_UNAVAILABLE", "已审批的云端实例当前未配置，请更新连接或取消此 Run。")
    validate_cloud_capacity(plan, profile.cpu_slots, profile.memory_mib)
    return profile


def read_cloud_receipt(store, run):
    if not run["plan"].get("cloud_target"):
        return None
    path = store.folder(run["run_id"]) / "cloud-worker.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def cloud_trial_workers(store, run_id):
    folder = store.folder(run_id) / "cloud-trial-workers"
    return {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(folder.glob("trial_worker_*.json"))}


def ssh_args(profile):
    executable = shutil.which("ssh")
    if not executable:
        raise CloudConnectionError("CLOUD_SSH_UNAVAILABLE", "本机找不到 OpenSSH 客户端。")
    return [executable, "-F", "none", "-T", "-i", str(profile.identity), "-p", str(profile.port),
            "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "GlobalKnownHostsFile=none", "-o", f'UserKnownHostsFile="{profile.known_hosts.as_posix()}"',
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
            f"{profile.username}@{profile.host}", WORKER_COMMAND]


def encode_frame(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"


def part_indices(prepared):
    return {key: list(getattr(prepared, key).row_indices) for key in ("train", "validation", "test")}


@dataclass(frozen=True)
class CloudDatasetFile:
    path: Path
    encoding: str
    delimiter: str
    size: int


@dataclass
class CloudModel:
    name: str
    parameters: dict
    registry_defaults: bool


class CloudAdapter:
    def __init__(self, settings, plan, prepared):
        self.profile = cloud_profile_for_plan(settings, plan)
        self.plan, self.prepared = plan, prepared
        self.timeout = max(60, plan.timeout_seconds)
        self.responses = Queue()
        self.process = None

    def __enter__(self):
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        try:
            self.process = subprocess.Popen(ssh_args(self.profile), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, **options)
        except OSError as error:
            raise CloudConnectionError("CLOUD_SSH_UNAVAILABLE", "无法启动云端 Worker 的 SSH 连接。") from error
        Thread(target=self._read, daemon=True).start()
        return self

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def _read(self):
        try:
            while (line := self.process.stdout.readline(MAX_FRAME + 1)) and len(line) <= MAX_FRAME:
                self.responses.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self.responses.put(b"")

    def _reply(self, timeout=None):
        try:
            line = self.responses.get(timeout=timeout or self.timeout)
        except Empty as error:
            if self.process.poll() is None:
                self.process.kill()
            raise CloudConnectionError("CLOUD_WORKER_TIMEOUT", "等待云端 Worker 响应超时。") from error
        if not line:
            raise CloudConnectionError("CLOUD_WORKER_DISCONNECTED", "云端 Worker 的 SSH 连接已断开或未能建立。")
        try:
            response = json.loads(line)
            if response["ok"] is True:
                return response["data"]
            error = response["error"]
            raise ModelError(error["code"], error["message"])
        except (ValueError, KeyError, TypeError) as error:
            raise CloudConnectionError("CLOUD_WORKER_PROTOCOL", "云端 Worker 返回了无法读取的数据。") from error

    def _call(self, operation, *, timeout=None, **arguments):
        return self._send_frame(encode_frame({"operation": operation, **arguments}), timeout)

    def _send_frame(self, frame, timeout=None):
        if len(frame) > MAX_FRAME:
            raise ModelError("CLOUD_INPUT_TOO_LARGE", "云端 Worker 的输入超过传输上限。")

        def send():
            try:
                self.process.stdin.write(frame)
                self.process.stdin.flush()
            except (OSError, ValueError):
                self.responses.put(b"")

        Thread(target=send, daemon=True).start()
        return self._reply(timeout)

    def _send_rows(self, rows):
        frame = encode_frame({"operation": "prepare_rows", "rows": rows})
        if len(frame) <= INPUT_FRAME_TARGET or len(rows) == 1:
            self._send_frame(frame, 120)
            return 1, len(frame)
        middle = len(rows) // 2
        left, right = self._send_rows(rows[:middle]), self._send_rows(rows[middle:])
        return left[0] + right[0], left[1] + right[1]

    def prepare(self, data):
        if isinstance(data, CloudDatasetFile):
            return self.prepare_file(data)
        started = time.perf_counter()
        self._call("prepare_begin", release=self.profile.release,
                   plan=self.plan.model_dump(mode="json", exclude={"cloud_workers"}),
                   columns=data.columns, row_count=len(data.rows), target_column=data.target_column,
                   task_type=data.task_type)
        frames = transferred = 0
        for offset in range(0, len(data.rows), ROWS_PER_FRAME):
            count, size = self._send_rows(data.rows[offset:offset + ROWS_PER_FRAME])
            frames += count
            transferred += size
        reply = self._call("prepare", timeout=max(120, self.timeout))
        expected_split = hashlib.sha256(encode_frame(part_indices(self.prepared))).hexdigest()
        if reply["protocol"] != PROTOCOL or reply["split_sha256"] != expected_split:
            raise CloudConnectionError("CLOUD_SPLIT_MISMATCH", "云端数据划分或协议与本机方案不一致。")
        return self._prepare_receipt(reply, frames, transferred, started)

    def prepare_file(self, data):
        started = time.perf_counter()
        plan = self.plan.model_dump(mode="json", exclude={"cloud_workers"})
        # Verify the local snapshot once. Trial Workers receive only the cached file reference.
        if self.prepared is None:
            with data.path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != self.plan.dataset_sha256:
                    raise ModelError("DATASET_CHANGED", "文件内容与冻结数据指纹不一致。")
            reply = self._call("dataset_begin", plan=plan, release=self.profile.release, size=data.size)
        else:
            reply = {"cached": True}
        frames = transferred = 0
        if not reply["cached"]:
            with data.path.open("rb") as source:
                while chunk := source.read(CSV_UPLOAD_CHUNK):
                    self._call("dataset_chunk", chunk=base64.b64encode(chunk).decode("ascii"), timeout=120)
                    frames += 1
                    transferred += len(chunk)
            self._call("dataset_end")
        reply = self._call("prepare_file", timeout=max(120, self.timeout), plan=plan, release=self.profile.release,
                           size=data.size, encoding=data.encoding, delimiter=data.delimiter,
                           include_splits=self.prepared is None)
        if reply["protocol"] != PROTOCOL:
            raise CloudConnectionError("CLOUD_WORKER_PROTOCOL", "云端 Worker 协议版本不一致。")
        if self.prepared is None:
            splits = {key: DataPartition(None, None, tuple(indices)) for key, indices in reply["splits"].items()}
            schema = FeatureSchema(**{key: tuple(values) for key, values in reply["schema"].items()})
            self.prepared = PreparedData(self.plan.task_type, schema, **splits)
        elif reply["split_sha256"] != hashlib.sha256(encode_frame(part_indices(self.prepared))).hexdigest():
            raise CloudConnectionError("CLOUD_SPLIT_MISMATCH", "云端划分与协调端记录不一致。")
        receipt = self._prepare_receipt(reply, frames, transferred, started)
        receipt["dataset_cache"] = True
        return receipt

    def _prepare_receipt(self, reply, frames, transferred, started):
        expected = worker_versions(self.plan)
        if reply["versions"] != expected:
            raise CloudConnectionError("CLOUD_VERSION_MISMATCH", "云端训练依赖版本与本机不一致。")
        resources = reply.get("capacity")
        if resources:
            validate_cloud_capacity(self.plan, resources["cpu_slots"], resources["memory_mib"])
        return {"instance_id": self.profile.target.instance_id, "label": self.profile.target.label,
                "hostname": reply["hostname"], "worker_pid": reply["pid"], "versions": reply["versions"],
                "input_frames": frames, "input_frame_bytes": transferred, "prepare_seconds": time.perf_counter() - started,
                **({"prepare_peak_rss_bytes": reply["prepare_peak_rss_bytes"]} if "prepare_peak_rss_bytes" in reply else {})}

    def create_model(self, spec, parameters, schema, execution):
        return CloudModel(spec.model_name, parameters, spec != self.plan.search_spec(spec.model_name))

    def train(self, model, data, execution, report):
        report("fit_started", {"rows": len(data.row_indices), "location": "cloud"})
        result = self._call("train", **asdict(model))
        report("fit_completed", {"location": "cloud", "fit_seconds": result["fit_seconds"]})
        return result

    def evaluate(self, model, data, metrics):
        partition = "validation" if data is self.prepared.validation else "test"
        return EvaluationResult(**self._call("evaluate", partition=partition, metrics=metrics))

    def submission_predictions(self, model, data, metric):
        return self._call("submission")["predictions"]

    def save_model(self, model, output_dir):
        meta = self._call("artifact")
        size = meta["size"]
        if type(size) is not int or not 0 < size <= MAX_ARTIFACT:
            raise CloudConnectionError("CLOUD_ARTIFACT_SIZE", "云端模型文件的大小无效。")
        output = output_dir / "model.joblib"
        digest = hashlib.sha256()
        with output.open("xb") as destination:
            remaining = size
            while remaining:
                chunk = base64.b64decode(self._reply()["chunk"], validate=True)
                if len(chunk) != min(remaining, CHUNK_SIZE):
                    raise CloudConnectionError("CLOUD_ARTIFACT_TRUNCATED", "云端模型文件传输不完整。")
                destination.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
        if digest.hexdigest() != meta["sha256"]:
            raise CloudConnectionError("CLOUD_ARTIFACT_CHANGED", "云端模型文件校验失败。")
        return output


def write_cloud_receipt(store, run_id, receipt, worker_id=None):
    # The runtime endpoint reads this file while the coordinator is working.
    path = store.folder(run_id) / "cloud-worker.json"
    if worker_id:
        path = path.parent / "cloud-trial-workers" / f"{worker_id}.json"
        path.parent.mkdir(exist_ok=True)
    stage = path.with_name(path.name + "." + str(time.time_ns()) + ".part")
    write_json(stage, receipt)
    stage.replace(path)


def serve(release):
    """Fixed operations only. SSH authenticates the peer; input cannot select shell commands."""
    import joblib
    import psutil

    def send(data=None, *, error=None):
        payload = {"ok": True, "data": data} if error is None else {"ok": False, "error": error}
        sys.stdout.buffer.write(encode_frame(payload))
        sys.stdout.buffer.flush()

    def validate_plan(request):
        if request["release"] != release:
            raise ModelError("CLOUD_RELEASE_MISMATCH", "请重新同步当前项目代码到云端 Worker。")
        candidate = RunPlan.model_validate(request["plan"])
        if not all(spec_snapshot_matches(name, candidate.model_specs[name]) for name in candidate.models):
            raise ModelError("CLOUD_REGISTRY_MISMATCH", "云端与本机的模型注册表不一致。")
        return candidate

    cache = Path(os.environ.get("HPO_CLOUD_CACHE_DIR") or Path.home() / ".local/share/agent-hpo-worker/dataset-cache")

    def cached_file(candidate, size):
        if not isinstance(candidate.dataset_sha256, str) or len(candidate.dataset_sha256) != 64:
            raise ValueError("Invalid dataset digest")
        if any(character not in "0123456789abcdef" for character in candidate.dataset_sha256):
            raise ValueError("Invalid dataset digest")
        if type(size) is not int or not 0 < size <= DEFAULT_UPLOAD_MIB * 1024**2:
            raise ValueError("Invalid dataset size")
        return cache / (candidate.dataset_sha256 + ".csv")

    def peak_rss():
        if sys.platform == "linux":
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        memory = psutil.Process().memory_info()
        return getattr(memory, "peak_wset", memory.rss)

    plan = prepared = adapter = model = pending = None
    upload = None
    while line := sys.stdin.buffer.readline(MAX_FRAME + 1):
        if len(line) > MAX_FRAME:
            return 2
        try:
            request = json.loads(line)
            operation = request["operation"]
            if operation == "dataset_begin" and plan is None and upload is None:
                candidate = validate_plan(request)
                size = request["size"]
                path = cached_file(candidate, size)
                if path.is_file() and path.stat().st_size != size:
                    raise ModelError("CLOUD_DATASET_CHANGED", "云端缓存大小与登记值不一致。")
                if not path.is_file():
                    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
                    staged = path.with_name(path.stem + "." + uuid4().hex + ".part")
                    staged.touch(mode=0o600, exist_ok=False)
                    upload = (path, staged, size, hashlib.sha256())
                send({"cached": upload is None})
            elif operation == "dataset_chunk" and upload is not None:
                path, staged, size, digest = upload
                chunk = base64.b64decode(request["chunk"], validate=True)
                offset = staged.stat().st_size
                if len(chunk) != min(CSV_UPLOAD_CHUNK, size - offset) or not chunk:
                    raise ValueError("Unexpected dataset chunk length")
                with staged.open("ab") as output:
                    output.write(chunk)
                digest.update(chunk)
                send({})
            elif operation == "dataset_end" and upload is not None:
                path, staged, size, digest = upload
                if staged.stat().st_size != size or digest.hexdigest() != path.stem:
                    raise ModelError("CLOUD_DATASET_CHANGED", "云端收到的文件与已批准的数据指纹不一致。")
                try:
                    os.link(staged, path)
                except FileExistsError:
                    pass  # Another validated upload published this same digest.
                upload = None
                send({})
            elif operation == "prepare_file" and plan is None and upload is None:
                candidate = validate_plan(request)
                path = cached_file(candidate, request["size"])
                if not path.is_file() or path.stat().st_size != request["size"]:
                    raise ModelError("CLOUD_DATASET_UNAVAILABLE", "找不到对应的云端数据缓存。")
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != candidate.dataset_sha256:
                        raise ModelError("CLOUD_DATASET_CHANGED", "云端缓存文件指纹不一致。")
                dataset = read_dataset_file(path, request["encoding"], request["delimiter"],
                                            candidate.target_column, candidate.task_type)
                adapter = get_adapter(candidate.model_specs[candidate.models[0]]["framework"])
                prepared = adapter.prepare_data(dataset, candidate.execution)
                del dataset
                plan = candidate
                splits = part_indices(prepared)
                send({"protocol": PROTOCOL, "split_sha256": hashlib.sha256(encode_frame(splits)).hexdigest(),
                      **({"splits": splits, "schema": asdict(prepared.schema)} if request["include_splits"] else {}),
                      "hostname": platform.node(), "pid": os.getpid(), "capacity": instance_capacity(),
                      "versions": worker_versions(plan), "prepare_peak_rss_bytes": peak_rss()})
            elif operation == "prepare_begin" and plan is None and pending is None:
                candidate = validate_plan(request)
                columns = tuple(request["columns"])
                row_count = request["row_count"]
                memory_budget = candidate.execution.memory_limit_mb * 1024**2
                if type(row_count) is not int or row_count < 1 or not columns:
                    raise ValueError("Missing data dimensions")
                if row_count * len(columns) * 96 > memory_budget:
                    raise ModelError("MODEL_MEMORY_LIMIT", "云端数据预计内存超过计划预算。")
                target, task_type = request["target_column"], TaskType(request["task_type"])
                if target != candidate.target_column or task_type != candidate.task_type:
                    raise ModelError("CLOUD_DATASET_MISMATCH", "云端数据的任务或目标与计划不一致。")
                pending = candidate
                incoming_rows, incoming_bytes = [], 0
                send({})
            elif operation == "prepare_rows" and pending is not None:
                batch = request["rows"]
                if (not isinstance(batch, list) or not 1 <= len(batch) <= ROWS_PER_FRAME
                        or len(incoming_rows) + len(batch) > row_count):
                    raise ValueError("Unexpected data batch")
                if incoming_bytes + len(line) > memory_budget:
                    raise ModelError("MODEL_MEMORY_LIMIT", "云端数据传输字节超过计划内存预算。")
                if any(not isinstance(row, list) or len(row) != len(columns)
                       or any(not isinstance(value, str) for value in row) for row in batch):
                    raise ValueError("Unexpected data row")
                incoming_rows.extend(map(tuple, batch))
                incoming_bytes += len(line)
                send({})
            elif operation == "prepare" and plan is None:
                streamed = pending is not None
                if streamed:
                    if len(incoming_rows) != row_count:
                        raise ModelError("CLOUD_DATASET_TRUNCATED", "云端接收的数据行数与计划不一致。")
                    candidate = pending
                    dataset = DatasetInput(columns, tuple(incoming_rows), target, task_type)
                    incoming_rows.clear()
                    pending = None
                else:
                    candidate = validate_plan(request)
                    raw = request["data"]
                    dataset = DatasetInput(tuple(raw["columns"]), tuple(tuple(row) for row in raw["rows"]),
                                           raw["target_column"], TaskType(raw["task_type"]))
                adapter = get_adapter(candidate.model_specs[candidate.models[0]]["framework"])
                prepared = adapter.prepare_data(dataset, candidate.execution)
                del dataset
                plan = candidate
                splits = part_indices(prepared)
                split_check = {"split_sha256": hashlib.sha256(encode_frame(splits)).hexdigest()} if streamed else {"splits": splits}
                send({"protocol": PROTOCOL, **split_check, "hostname": platform.node(),
                      "pid": os.getpid(), "capacity": instance_capacity(),
                      "versions": worker_versions(plan)})
            elif operation == "train" and plan is not None:
                model = None
                name = request["name"]
                if name not in plan.models:
                    raise ModelError("CLOUD_MODEL_NOT_APPROVED", "模型不在已审批的方案中。")
                spec = get_model_spec(name) if request["registry_defaults"] else plan.search_spec(name)
                estimator = adapter.create_model(spec, request["parameters"], prepared.schema, plan.execution)
                started_at, started = time.time(), time.perf_counter()
                result = adapter.train(estimator, prepared.train, plan.execution, lambda *_: None)
                finished_at = time.time()
                model = estimator
                send({**result, "fit_seconds": time.perf_counter() - started,
                      "fit_started_at": started_at, "fit_finished_at": finished_at})
            elif operation == "evaluate" and model is not None and request["partition"] in {"validation", "test"}:
                partition = getattr(prepared, request["partition"])
                evaluation = asdict(adapter.evaluate(model, partition, tuple(request["metrics"])))
                evaluation["predictions"] = []
                send(evaluation)
            elif operation == "submission" and model is not None and plan.execution.submission_id_column:
                send({"predictions": adapter.submission_predictions(model, prepared.test, plan.metric)})
            elif operation == "artifact" and model is not None:
                buffer = io.BytesIO()
                joblib.dump(model, buffer)
                artifact = buffer.getbuffer()
                if len(artifact) > MAX_ARTIFACT:
                    raise ModelError("CLOUD_ARTIFACT_SIZE", "云端模型文件超过传输上限。")
                send({"size": len(artifact), "sha256": hashlib.sha256(artifact).hexdigest()})
                for offset in range(0, len(artifact), CHUNK_SIZE):
                    send({"chunk": base64.b64encode(artifact[offset:offset + CHUNK_SIZE]).decode("ascii")})
                artifact.release()
                buffer.close()
            else:
                raise ModelError("CLOUD_OPERATION_INVALID", "云端 Worker 收到不支持的操作或状态。")
        except ModelError as error:
            send(error={"code": error.code, "message": str(error)})
        except (KeyError, TypeError, ValueError):
            send(error={"code": "CLOUD_REQUEST_INVALID", "message": "云端 Worker 请求格式无效。"})
    return 0


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1]))

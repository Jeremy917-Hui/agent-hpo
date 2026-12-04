"""Provision a command-scoped SSH key on an existing MatPool CPU instance."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from mcp.types import PaginatedRequestParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cloud_worker import CloudProfile, profile_path, ssh_args
from app.config import SOURCE_ROOT, Settings
from app.matpool import call_ssh_tool, matpool_session, running_instances, structured_result
from app.runs import CloudTarget


PACKAGES = (
    "numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.9.1", "pydantic==2.14.3",
    "psutil==7.2.2", "python-dotenv==1.2.4", "joblib==1.6.0", "threadpoolctl==3.8.0",
) + tuple((SOURCE_ROOT / "requirements-boosting.txt").read_text(encoding="utf-8").splitlines())
DEPENDENCIES = "/mnt/agent-hpo-worker/" + hashlib.sha256(" ".join(PACKAGES).encode()).hexdigest()[:12]


def worker_bundle():
    files = ["__init__", "baseline", "classification", "cloud_worker", "config", "datasets", "db", "runs", "telemetry"]
    app = SOURCE_ROOT / "app"
    paths = [app / f"{name}.py" for name in files if (app / f"{name}.py").is_file()]
    paths.extend(sorted((app / "models").glob("*.py")))
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as output:
        for path in paths:
            output.writestr(path.relative_to(SOURCE_ROOT).as_posix(), path.read_bytes())
    return buffer.getvalue()


REMOTE_SETUP = r'''
import base64
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

def result(status, **data):
    print("HPO_WORKER_SETUP_" + "73 " + json.dumps({"status": status, **data}), flush=True)

def provision():
    config = json.loads(input())
    chunks = []
    for line in sys.stdin:
        if line.strip() == "HPO_WORKER_BUNDLE_END":
            break
        chunks.append(line.strip())
    source = base64.b64decode("".join(chunks), validate=True)
    if hashlib.sha256(source).hexdigest() != config["release"]:
        raise ValueError("Bundle digest differs")
    if sys.version_info[:2] != (3, 11) or platform.machine() != "x86_64":
        result("wrong_platform")
        return
    deps = Path(config["dependencies"])
    os.umask(0o077)
    deps.parent.mkdir(parents=True, exist_ok=True)
    if not (deps / "READY").is_file():
        if deps.exists():
            result("dependency_setup_incomplete")
            return
        result("installing_dependencies")
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile",
                        "--no-cache-dir", "--disable-pip-version-check", "--target", str(deps), *config["packages"]],
                       check=True)
        subprocess.run([sys.executable, "-B", "-c", "import sklearn, numpy, scipy, pydantic, psutil, dotenv, xgboost, lightgbm"],
                       env={**os.environ, "PYTHONPATH": str(deps)}, check=True)
        (deps / "READY").touch(exist_ok=False)
    home = Path.home()
    root = home / ".local" / "share" / "agent-hpo-worker" / config["release"]
    root.mkdir(parents=True, exist_ok=True)
    bundle = root / "worker.zip"
    if not bundle.exists():
        with bundle.open("xb") as output:
            output.write(source)
    elif hashlib.sha256(bundle.read_bytes()).hexdigest() != config["release"]:
        raise ValueError("Existing Worker bundle differs")
    launcher = root / f'worker-{config["expires_epoch"]}.sh'
    runtime = shlex.join([sys.executable, "-Bu", "-m", "app.cloud_worker", config["release"]])
    command = (
        '#!/bin/sh\n[ "$SSH_ORIGINAL_COMMAND" = hpo-worker-v1 ] || exit 64\n'
        + '[ "$(date -u +%s)" -lt ' + str(config["expires_epoch"]) + ' ] || exit 65\n'
        + 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
        + 'export PYTHONPATH=' + shlex.quote(f'{bundle}:{deps}') + '\n'
        + 'cd ' + shlex.quote(str(root)) + '\nexec ' + runtime + '\n'
    )
    if not launcher.exists():
        with launcher.open("x", encoding="utf-8") as output:
            output.write(command)
    elif launcher.read_text(encoding="utf-8") != command:
        raise ValueError("Existing Worker launcher differs")
    ssh = home / ".ssh"
    ssh.mkdir(mode=0o700, exist_ok=True)
    keys = ssh / "authorized_keys"
    auth = f'restrict,command="/bin/sh {launcher}" {config["public_key"]}'
    with keys.open("a", encoding="ascii") as output:
        output.write("\n" + auth + "\n")
    keys.chmod(0o600)
    host_keys = []
    for path in Path("/etc/ssh").glob("ssh_host_*_key.pub"):
        fields = path.read_text(encoding="ascii").split()
        if len(fields) >= 2:
            host_keys.append(" ".join(fields[:2]))
    files = sum(path.stat().st_size for path in deps.rglob("*") if path.is_file())
    capacity = subprocess.check_output([sys.executable, "-B", "-c",
        "import json; from app.cloud_worker import instance_capacity; print(json.dumps(instance_capacity()))"],
        env={**os.environ, "PYTHONPATH": f"{bundle}:{deps}"}, text=True)
    result("ready", keys=host_keys, dependency_bytes=files, capacity=json.loads(capacity))

try:
    provision()
except Exception as error:
    result("setup_error", kind=type(error).__name__)
'''


async def terminal_tools(session, tools):
    page = await session.list_tools()
    while True:
        tools.update({tool.name: tool for tool in page.tools if tool.name in {"terminal_read", "terminal_write"}})
        if not page.next_cursor:
            return
        page = await session.list_tools(params=PaginatedRequestParams(cursor=page.next_cursor))


async def provision(settings, selected_id):
    code = worker_bundle()
    release = hashlib.sha256(code).hexdigest()
    async with matpool_session(settings, ssh=True, session_timeout=180) as (session, tools):
        instances = await running_instances(session, tools)
        if selected_id is not None:
            instances = [instance for instance in instances if instance["instance_id"] == selected_id]
        if len(instances) != 1 or not instances[0]["ssh"]:
            raise ValueError("需要选择一个运行中且具有 SSH 地址的矩池云实例。")
        instance = instances[0]
        endpoint = instance["ssh"]
        target = CloudTarget(instance_id=instance["instance_id"], label=instance["name"] or "矩池云 CPU Worker")
        folder = profile_path(settings).parent / "cloud-ssh" / uuid4().hex
        folder.mkdir(parents=True)
        identity = folder / "worker_ed25519"
        keygen = shutil.which("ssh-keygen")
        if not keygen:
            raise FileNotFoundError("ssh-keygen")
        subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-C", "agent-hpo-worker", "-f", str(identity)], check=True)
        expires = datetime.now(timezone.utc) + timedelta(hours=72)
        config = {"release": release, "dependencies": DEPENDENCIES, "packages": PACKAGES,
                  "public_key": identity.with_suffix(".pub").read_text(encoding="ascii").strip(),
                  "expires": expires.strftime("%Y%m%d%H%M%SZ"), "expires_epoch": int(expires.timestamp())}
        await terminal_tools(session, tools)
        opened = await call_ssh_tool(session, tools, "terminal_open", {"id": target.instance_id})
        sid = opened.get("sessionId")
        if not sid:
            raise ValueError("请先在矩池云客户端核对并确认此实例的主机指纹。")
        try:
            encoded = base64.b64encode(code).decode("ascii")
            # The here-document gives each line to Python without terminal line-length truncation.
            # Python reads the embedded setup source separately so stdin remains the bundle stream.
            setup = base64.b64encode(REMOTE_SETUP.encode()).decode("ascii")
            setup_lines = "\n".join(setup[i:i + 1800] for i in range(0, len(setup), 1800))
            await call_ssh_tool(session, tools, "terminal_write", {"sessionId": sid,
                "data": "stty -echo; HPO_SETUP=$(cat <<'HPO_SETUP_END'\n" + setup_lines + "\nHPO_SETUP_END\n); "
                "HPO_SETUP=\"$HPO_SETUP\" python -B -c " + shlex.quote(
                    "import base64,os; exec(base64.b64decode(os.environ['HPO_SETUP']))") + " <<'HPO_INPUT_END'\n"})
            await call_ssh_tool(session, tools, "terminal_write", {"sessionId": sid, "data": json.dumps(config) + "\n"})
            for start in range(0, len(encoded), 8500):
                block = encoded[start:start + 8500]
                lines = "\n".join(block[i:i + 1700] for i in range(0, len(block), 1700))
                await call_ssh_tool(session, tools, "terminal_write", {"sessionId": sid, "data": lines + "\n"})
            await call_ssh_tool(session, tools, "terminal_write", {"sessionId": sid,
                "data": "HPO_WORKER_BUNDLE_END\nHPO_INPUT_END\nstty echo\n"})
            trace = ""
            for _ in range(240):
                await asyncio.sleep(0.24)
                reply = await session.call_tool("terminal_read", {"sessionId": sid})
                data = structured_result(reply)
                trace += ("".join(value for value in data.values() if isinstance(value, str)) if isinstance(data, dict)
                          else "".join(item.text for item in reply.content if item.type == "text"))
                results = re.findall(r"HPO_WORKER_SETUP_73 (\{[^\r\n]*\})", trace)
                if results:
                    result = json.loads(results[-1])
                    if result["status"] != "installing_dependencies":
                        break
            else:
                raise TimeoutError("远端未返回环境准备结果。")
        finally:
            await call_ssh_tool(session, tools, "terminal_close", {"sessionId": sid}, timeout=4)
    if result["status"] != "ready" or not result["keys"]:
        raise RuntimeError("远端准备失败：" + result["status"])
    known_hosts = folder / "known_hosts"
    host = endpoint["host"] if endpoint["port"] == 22 else f"[{endpoint['host']}]:{endpoint['port']}"
    known_hosts.write_text("".join(f"{host} {key}\n" for key in result["keys"]), encoding="ascii")
    profile = CloudProfile(target=target, host=endpoint["host"], port=endpoint["port"],
                           username=endpoint["username"] or "root", identity=identity, known_hosts=known_hosts, release=release,
                           **result["capacity"])
    # The fixed command exits successfully after EOF. This verifies both key and pinned host.
    check = subprocess.run(ssh_args(profile), input=b"", capture_output=True, timeout=20)
    if check.returncode:
        stderr = check.stderr.decode("utf-8", errors="replace")
        if "Host key verification failed" in stderr or "REMOTE HOST IDENTIFICATION" in stderr:
            raise RuntimeError("矩池云 SSH 转发端的主机密钥与已验证终端的实例密钥不一致。")
        raise RuntimeError("矩池云 SSH 尚无法使用本次专用密钥建立训练会话。")
    path = profile_path(settings)
    if path.is_file():
        shutil.copy2(path, folder / "previous-profile.json")
    staged = folder / "profile.json"
    staged.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    staged.replace(path)
    print(json.dumps({"ready": True, "instance_id": target.instance_id, "label": target.label,
                      "dependency_bytes": result["dependency_bytes"], "expires_utc": config["expires"],
                      "worker_limit": profile.worker_limit, **result["capacity"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance-id", type=int)
    args = parser.parse_args()
    asyncio.run(provision(Settings.load(), args.instance_id))

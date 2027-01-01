"""Provision the native Windows training environment. Never load any study data."""
from datetime import datetime
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "artifacts" / "setup"
LOGS = ROOT / "logs"
VENV = ROOT / ".venv"
INDEX = "https://download.pytorch.org/whl/cu132"


def main():
    if sys.platform != "win32" or platform.machine() != "AMD64" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Requires native Windows x64 and Python 3.12.")
    os.chdir(ROOT)
    for folder in (LOGS, LOCAL / "tmp", LOCAL / "uv-cache", LOCAL / "pip-cache"):
        folder.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"baselines-setup-{datetime.now():%Y%m%d-%H%M%S}.log"
    env = os.environ.copy()
    env.update(
        TMP=str(LOCAL / "tmp"), TEMP=str(LOCAL / "tmp"), TMPDIR=str(LOCAL / "tmp"),
        UV_CACHE_DIR=str(LOCAL / "uv-cache"), UV_PROJECT_ENVIRONMENT=str(VENV),
        UV_PYTHON_DOWNLOADS="never", UV_CONCURRENT_DOWNLOADS="1",
        UV_CONCURRENT_INSTALLS="1", UV_HTTP_TIMEOUT="300", UV_NO_PROGRESS="1",
        PYTHONUTF8="1",
    )

    def run(*args):
        with log.open("ab") as stream:
            stream.write(("\n$ " + subprocess.list2cmdline(args) + "\n").encode())
            stream.flush()
            result = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{Path(args[0]).name} exited {result.returncode}. Stopped. See {log}")

    print(f"Log: {log}", flush=True)
    # The package manager lives outside the training environment and the host runtime.
    tool = LOCAL / "uv-tool"
    uv = shutil.which("uv.exe") or next(tool.rglob("uv.exe"), None)
    if not uv:
        run(sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check",
            "--cache-dir", LOCAL / "pip-cache", "install", "--only-binary=:all:",
            "--no-deps", "--target", tool, "--index-url", "https://pypi.org/simple", "uv")
        uv = next(tool.rglob("uv.exe"), None)
        if not uv:
            raise SystemExit(f"uv.exe missing. Stopped. See {log}")
    run(uv, "--version")
    lock = ROOT / "uv.lock"
    if not lock.exists():
        run(uv, "lock", "--python", sys.executable)
    locked = tomllib.loads(lock.read_text("utf-8"))
    torch, = (item for item in locked["package"] if item["name"] == "torch")
    if (torch["version"] != "2.16.0+cu132" or torch["source"].get("registry", "").rstrip("/") != INDEX
            or not any("cp312-cp312-win_amd64.whl" in w["url"] for w in torch["wheels"])):
        raise SystemExit("Unexpected PyTorch lock entry. Stopped before sync.")
    run(uv, "sync", "--locked", "--python", sys.executable, "--no-install-project")
    run(uv, "pip", "check", "--python", VENV / "Scripts" / "python.exe")
    print("Locked environment installed. CUDA verification is a separate step.")


if __name__ == "__main__":
    main()

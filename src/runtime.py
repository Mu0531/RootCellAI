"""Execution invariants shared by the device probe and Baseline workers."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
THREADS = 12
SEED = 20261222
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS")
PACKAGES = ("numpy", "scipy", "pandas", "anndata", "scanpy", "scikit-misc",
            "scikit-learn", "lightgbm", "torch", "psutil", "pytest")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak_memory_bytes(proc=None):
    """Return peak resident/working-set memory in bytes across Windows, Linux, and macOS."""
    import psutil
    target = proc if proc is not None else psutil.Process()
    info = target.memory_info()
    if hasattr(info, "peak_wset"):
        return int(info.peak_wset)
    rss = int(info.rss)
    if proc is None or target.pid == os.getpid():
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ru_bytes = int(ru if sys.platform == "darwin" else ru * 1024)
            return max(rss, ru_bytes)
        except Exception:
            pass
    return rss


def cpu_name():
    """Return human-readable CPU model string across platforms."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    else:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def cuda_available():
    """Return True if PyTorch is installed and a CUDA device is available."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def check_env():
    if not all(os.getenv(var) == str(THREADS) for var in THREAD_ENV):
        warnings.warn(f"Thread environment variables not all pinned to {THREADS}.", stacklevel=2)
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        warnings.warn("CUBLAS_WORKSPACE_CONFIG is not set to ':4096:8'.", stacklevel=2)
    if os.getenv("PYTHONHASHSEED") != str(SEED):
        warnings.warn(f"PYTHONHASHSEED is not set to {SEED}.", stacklevel=2)
    venv = ROOT / ".venv"
    if venv.exists() and Path(sys.prefix).resolve() != venv.resolve():
        warnings.warn(f"Active Python prefix ({sys.prefix}) differs from {venv}.", stacklevel=2)


def environment():
    check_env()
    import psutil
    if shutil.which("nvidia-smi"):
        smi = subprocess.check_output(["nvidia-smi"], text=True, errors="replace")
        name, driver, mib, cap = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
             "--format=csv,noheader,nounits"], text=True).strip().split(", ")
        nvidia_header = next((s.strip("| ") for s in smi.splitlines() if "CUDA" in s), "")
        gpu_mib = int(mib)
    else:
        warnings.warn("nvidia-smi not found; recording CPU-only GPU fields.", stacklevel=2)
        name, driver, gpu_mib, cap, nvidia_header = "none", "none", 0, "none", "none"
    packages = {}
    for k in PACKAGES:
        try:
            packages[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            packages[k] = "not-installed"
    lock_path = ROOT / "uv.lock"
    if lock_path.exists():
        lock_sha = digest(lock_path)
    else:
        warnings.warn("Missing uv.lock; skipping lockfile digest.", stacklevel=2)
        lock_sha = "missing"
    return dict(os=platform.platform(), windows_version=platform.version(),
                python=platform.python_version(), packages=packages,
                lock_sha256=lock_sha, cpu=cpu_name(),
                physical_cores=psutil.cpu_count(logical=False), logical_cpus=psutil.cpu_count(),
                ram_visible_bytes=psutil.virtual_memory().total, gpu=name, driver=driver,
                gpu_mib=gpu_mib, compute_capability=cap,
                nvidia_smi=nvidia_header,
                threads={k: int(os.environ.get(k, 0)) for k in THREAD_ENV}, lightgbm_threads=THREADS,
                cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""), python_hash_seed=SEED,
                precision="float32", loader_workers=0)


def configure_cuda(seed):
    check_env()
    import torch
    import numpy as np
    require(torch.cuda.is_available(), "No CUDA, CPU fallback prohibited")
    if not (torch.version.cuda and tuple(map(int, torch.version.cuda.split(".")[:2])) >= (12, 8)):
        warnings.warn(f"Non-original CUDA build: {torch.__version__}", stacklevel=2)
    if "sm_120" not in torch.cuda.get_arch_list():
        warnings.warn("PyTorch wheel does not include sm_120.", stacklevel=2)
    if not (torch.cuda.get_device_capability(0) == (12, 0) and
            "RTX 5060 Laptop" in torch.cuda.get_device_name(0)):
        warnings.warn(f"Running on non-original GPU: {torch.cuda.get_device_name(0)}", stacklevel=2)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch


def probe():
    info = environment()
    torch = configure_cuda(SEED)
    info.update(cuda_build=torch.version.cuda, arch_list=torch.cuda.get_arch_list(),
                device=torch.cuda.get_device_name(0),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                matmul_precision=torch.backends.cuda.matmul.fp32_precision)
    print(json.dumps(info, indent=2), flush=True)
    layer = torch.nn.Linear(16, 6, device="cuda", dtype=torch.float32)
    x = torch.randn(32, 16, device="cuda", dtype=torch.float32)
    target = torch.arange(32, device="cuda") % 6
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=1e-4)
    initial = layer.weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(layer(x), target)
    loss.backward()
    grad = layer.weight.grad.norm().item()
    opt.step()
    torch.cuda.synchronize()
    delta = (layer.weight.detach() - initial).abs().max().item()
    import math
    require(loss.is_cuda and loss.dtype == torch.float32 and math.isfinite(loss.item()) and
            math.isfinite(grad) and math.isfinite(delta) and min(grad, delta) > 0, "CUDA update failed")
    info["probe"] = dict(loss=loss.item(), grad_norm=grad, max_weight_change=delta)
    print("CUDA forward/backward/AdamW OK", info["probe"])
    target_dir = ROOT / "results/baselines"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "environment.json"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    probe()

"""Local K=9 integrity and host boundaries. Reuses the Stage 0B I/O helpers."""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "artifacts/expansion_v1_formal"
PRE = ROOT / "artifacts/phase1b_prelock"
ADM = PRE / "admission_v2"
MAN = ADM / "manifest.json"
OVERLAP = PRE / "overlap_v2.json"
INDEX = PRE / "checks/verification.json"
PORT = ROOT / "scripts/v121_baseline/original_cpu.py"
MAN_SHA = "f7a62adc9402e4294ecbdb50a45bd85bab83c7227f3d47be3913fe1d0ff0ab85"
OVER_SHA = "67f9dc614c4ee8d9f6b52259e3fb5cfbc19250fc6966d9d54649e8bf8c1810ca"
INDEX_SHA = "bd2949bf66d0c40fafddd75e7fb7e0418f9415f673be0b6e139a18a3bbd2a66e"
ROW_SHA = "aed3e99057a27a42f7f20500d7529637136190669bf6e063ec0cc65bb4de1e8f"
PUBLIC_SHA = "68e8c5c9792dda5d368ac268ed2c4ebba09c1e37e9cc999d27cc07f20797e322"
OLD = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
NEW = ("SRP166333", "SRP169576", "SRP267870", "SRP285817", "SRP394711")
ORDER = OLD + NEW
TISSUES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
A, B = OLD[:2]
DIRECTIONS = {"AB": (A, B), "BA": (B, A)}
SEED = 20261222
GIB = 1 << 30
MIB = 1 << 20
PROC = psutil.Process()
ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")

PUB = ROOT / "preregistration"
MIG = OUT / "input_manifest.json"
PROTO = "089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1"
SPEC = "3a57a0b15bf71437b637b2f97f20ec22d6e4deac09608d31c2b9c1b916b5e60f"
ANCHORS = {"PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md":PROTO, "storage_contract_v1.json":SPEC,
           "retention.json":"eb1ad6d9140c43b96d8dcb41d8d3feefc58e2af52943bded588c55f4d17bdff5",
           "decision.py":"b0a86ffdb3e37b5ba22ba792782f5534c9485ccaf54465171c7b8fbd4f968690",
           "score_lock.py":"57e95276d625ed14c7e01f26b56ebd3dc9a92b51de2053b444b8007538bc0232",
           "population.json":"ea975db2e824f16247466da668b532bead00bfc16926c6cc6551a4c9ed2f78e9"}
LOG = OUT / "logs"
CACHE = OUT / "raw_csr_cache"
ENV = OUT / "environment_host.json"
TIMING = OUT / "timing_host.json"
GATE = OUT / "bitwise_receipt_host.json"
IDENT = OUT / "identity.json"
CACHE_R = OUT / "cache_receipt.json"
STATE = OUT / "state.json"
CPU = ("preprocess","lightgbm","logreg","pca","knn")
CHOICES = (1,8,12,16)
BASELINE = OUT / "previous_20261230_35856"
PREVIOUS = OUT / "previous_20261230_48388"
NATIVE = OUT / "native" / "runtime"
NATIVE_R = OUT / "native_binning_receipt.json"
TURBO = OUT / "runtime_provenance.txt"
REUSE = OUT / "cache_reuse.json"
os.environ["OMP_WAIT_POLICY"]="PASSIVE"
os.environ["ROOTCELL_DENSE_STREAM"]="1"
sys.path.insert(0,str(NATIVE))
for _k in ENV_KEYS:
    os.environ[_k] = str(max(CHOICES))
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True

def require(test, msg):
    if not test:
        raise ValueError(msg)


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canon(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


def load(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def hashes(paths):
    return {rel(p): sha(p) for p in sorted(set(paths))}


def check(mapping):
    for name, sig in mapping.items():
        p = (ROOT / name).resolve()
        require(p.is_relative_to(ROOT) and sha(p) == sig, "Source drift: " + name)


def writable(path):
    p = Path(path).resolve()
    require(p.is_relative_to(OUT) and p != OUT, "Output boundary")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write(path, data, *, replace=False):
    p = writable(path)
    raw = data.encode("utf8") if isinstance(data, str) else data
    if p.exists() and not replace:
        require(p.read_bytes() == raw, "Immutable output exists: " + rel(p))
        return
    tmp = p.with_name(p.name + f".{os.getpid()}.{time.time_ns()}.pending")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if replace:
        for attempt in range(6):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.025)
    else:
        tmp.rename(p)


def dump(path, obj, **kwargs):
    write(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", **kwargs)



def validate_anchor():
    require(sha(MAN) == MAN_SHA and sha(OVERLAP) == OVER_SHA and sha(INDEX) == INDEX_SHA, "Admission digests")
    m = load(MAN)
    require(len(load(INDEX)["sha256"]) == 397 and m["approved"] is False and m["K_total"] == 9
            and m["n_total"] == 261139 and m["K_new"] == 5 and m["primary_rotations"] == 28
            and tuple(m["study_order"]) == ORDER and tuple(m["class_order"]) == TISSUES, "Denominator")
    require(m["ordered_cells_sha256"] == ROW_SHA == sha(ROOT / m["ordered_cells"])
            and m["sha256"][m["samples_prereg"]] == PUBLIC_SHA == sha(ROOT / m["samples_prereg"])
            and m["overlap_sha256"] == OVER_SHA, "Roster inputs")
    return m



def prereg():
    sums = {f:sig for sig,f in (line.split() for line in (PUB/"SHA256SUMS").read_text().splitlines())}
    require(len(sums)==14 and all(sums.get(k)==v for k,v in ANCHORS.items()), "Prereg anchors")
    check({rel(PUB/k):v for k,v in sums.items()})
    return sums

def guard(ram=0, disk=0):
    require(psutil.virtual_memory().available >= 3*GIB + ram, "RAM reserve")
    require(PROC.memory_info().peak_wset <= 5*GIB,"5 GiB RSS exceeded")
    require(shutil.disk_usage(OUT).free >= 10*GIB + disk, "Disk reserve")
    require(PROC.nice()==psutil.ABOVE_NORMAL_PRIORITY_CLASS, "Priority changed")

def execution():
    import ctypes
    require(sys.version_info[:2]==(3,12) and Path(sys.executable).resolve()==(ROOT/".venv-5060/Scripts/python.exe").resolve(), "Python environment")
    require(os.environ.get("PYTHONHASHSEED")==str(SEED), "Python hash seed")
    require(psutil.cpu_count()==32 and psutil.cpu_count(logical=False)==16, "CPU topology")
    PROC.cpu_affinity(list(range(32)))
    require(sorted(PROC.cpu_affinity())==list(range(32)), "CPU mask")
    PROC.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    require(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(0x80000001)), "System sleep inhibition")
    guard()

def note(event, **kw):
    with (LOG/(str(os.getpid())+".jsonl")).open("ab") as f:
        f.write(canon(dict(time=now(),pid=os.getpid(),event=event,**kw))+b"\n")

def sealed(path, data):
    dump(path,data)
    path.chmod(0o444)
    require(load(path)==json.loads(canon(data)), "Seal mismatch")




@contextlib.contextmanager
def exclusive():
    import msvcrt
    with writable(OUT / "worker.lck").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


class Monitor:
    """Poll independently of numerical work, also capture Windows high-water marks."""
    def __init__(self, folder):
        self.folder = folder
        self.data = dict(samples=0, rss_peak_bytes=0, os_peak_wset_bytes=0,
                         min_available_bytes=2**63, min_disk_free_bytes=2**63,
                         max_sampling_gap_ms=0, priority="AboveNormal", period_ms=100)
        self.done = threading.Event()
        self.mutex = threading.Lock()
        self.stage = "startup"
        self.start = self.last = time.monotonic()
        self.tick = self.start
        self.durations = {}
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        with self.mutex:
            m = PROC.memory_info()
            f = psutil.virtual_memory().available
            d = shutil.disk_usage(OUT).free
            t = time.monotonic()
            a = self.data
            a.update(samples=a["samples"] + 1, rss_peak_bytes=max(m.rss, a["rss_peak_bytes"]),
                     os_peak_wset_bytes=max(m.peak_wset, a["os_peak_wset_bytes"]),
                     min_available_bytes=min(f, a["min_available_bytes"]),
                     min_disk_free_bytes=min(d, a["min_disk_free_bytes"]),
                     max_sampling_gap_ms=round(max((t-self.last)*1000, a["max_sampling_gap_ms"]), 3))
            self.last = t
            if t-self.tick > 15:
                note("resources",stage=self.stage,rss=m.rss,available=f,free=d,peak=m.peak_wset)
                self.tick = t
            reason = None
            if f < 3*GIB or d < 10*GIB or m.peak_wset > 5*GIB:
                reason = f"resource limit {self.stage}: free RAM {f}, peak working set {m.peak_wset}, free disk {d}"
            if PROC.nice() != psutil.ABOVE_NORMAL_PRIORITY_CLASS:
                reason = "priority changed"
            if reason:
                self.abort(reason)
                os._exit(82)

    def watch(self):
        while not self.done.wait(.1):
            try:
                self.sample()
            except BaseException as err:
                try:
                    self.abort(str(err))
                finally:
                    os._exit(83)

    def abort(self, reason):
        dump(LOG/f"resource_stop_{os.getpid()}.json",dict(time=now(),reason=reason,stage=self.stage,**self.data),replace=True)
        if STATE.exists():
            state=load(STATE)
            if state["pid"]==os.getpid():
                state.update(status="failed",error=reason,updated=now())
                dump(STATE,state,replace=True)

    @contextlib.contextmanager
    def step(self, name):
        require(name not in self.durations, "Repeated major step")
        self.stage = name
        self.sample()
        start = time.monotonic()
        note("start",stage=name)
        yield
        self.durations[name] = round(time.monotonic()-start, 6)
        self.sample()
        note("end",stage=name,seconds=self.durations[name],rss=PROC.memory_info().rss,peak=PROC.memory_info().peak_wset)

    def close(self):
        self.done.set()
        self.thread.join()
        self.sample()
        return dict(wall_seconds=round(time.monotonic()-self.start, 6), seconds=self.durations, **self.data)

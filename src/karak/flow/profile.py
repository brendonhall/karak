"""Per-node performance profile for run records.

The executor opens one ``NodeProfile`` per executed node. It times the
node's phases (input load, host-to-device copy, compute, device-to-host
copy, cache read) and, while the node runs, a background thread samples
the process tree's resident memory and the GPU (memory, utilization,
power). ``NodeProfile.finish`` returns a plain dict for ``run.json``.

GPU access goes through a ``GpuProbe``. ``NvmlProbe`` reads NVIDIA GPUs
through NVML (package ``nvidia-ml-py``); ``CupyProbe`` is the fallback
when NVML is missing and reads only device memory. A probe for another
vendor (AMD through ``amdsmi``) implements the same three methods.

``hardware_info`` describes the host and its GPUs, so profiles from
different machines and GPU architectures can be compared.
"""

from __future__ import annotations

import os
import platform
import threading
import time
from contextlib import contextmanager
from typing import Protocol

DEFAULT_INTERVAL = 0.1   # seconds between samples

PHASES = ("load_inputs", "to_device", "compute", "to_host", "cache_read")


# ---------------------------------------------------------------- GPU probes

class GpuProbe(Protocol):
    vendor: str

    def info(self) -> list[dict]:
        """One dict per device: name, memory, driver and architecture."""

    def sample(self, pids: set[int]) -> dict:
        """Device 0 now: used_bytes, process_bytes (None if unknown),
        util_percent and power_watts (None if unknown)."""

    def energy_mj(self) -> float | None:
        """Device 0 energy counter in millijoules, or None."""


class NvmlProbe:
    """NVIDIA GPUs through NVML."""

    vendor = "nvidia"

    def __init__(self):
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    def _safe(self, fn, *args):
        try:
            return fn(*args)
        except Exception:
            return None

    def info(self) -> list[dict]:
        n = self._nvml
        driver = self._safe(n.nvmlSystemGetDriverVersion)
        cuda = self._safe(n.nvmlSystemGetCudaDriverVersion)
        devices = []
        for i in range(n.nvmlDeviceGetCount()):
            h = n.nvmlDeviceGetHandleByIndex(i)
            cc = self._safe(n.nvmlDeviceGetCudaComputeCapability, h)
            mem = self._safe(n.nvmlDeviceGetMemoryInfo, h)
            devices.append({
                "index": i,
                "vendor": self.vendor,
                "name": _text(self._safe(n.nvmlDeviceGetName, h)),
                "memory_bytes": None if mem is None else int(mem.total),
                "compute_capability": (None if cc is None
                                       else f"{cc[0]}.{cc[1]}"),
                "multiprocessors": _cupy_sm_count(i),
                "max_sm_clock_mhz": self._safe(
                    n.nvmlDeviceGetMaxClockInfo, h, n.NVML_CLOCK_SM),
                "pcie_generation": self._safe(
                    n.nvmlDeviceGetCurrPcieLinkGeneration, h),
                "pcie_width": self._safe(n.nvmlDeviceGetCurrPcieLinkWidth, h),
                "power_limit_watts": _milli(self._safe(
                    n.nvmlDeviceGetEnforcedPowerLimit, h)),
                "driver": _text(driver),
                "cuda_driver": (None if cuda is None
                                else f"{cuda // 1000}.{cuda % 1000 // 10}"),
                "cuda_runtime": _cupy_runtime(),
            })
        return devices

    def sample(self, pids: set[int]) -> dict:
        n, h = self._nvml, self._handle
        mem = self._safe(n.nvmlDeviceGetMemoryInfo, h)
        util = self._safe(n.nvmlDeviceGetUtilizationRates, h)
        procs = self._safe(n.nvmlDeviceGetComputeRunningProcesses, h)
        process_bytes = None
        if procs is not None:
            process_bytes = sum(int(p.usedGpuMemory or 0)
                                for p in procs if p.pid in pids)
        return {
            "used_bytes": None if mem is None else int(mem.used),
            "process_bytes": process_bytes,
            "util_percent": None if util is None else float(util.gpu),
            "power_watts": _milli(self._safe(n.nvmlDeviceGetPowerUsage, h)),
        }

    def energy_mj(self) -> float | None:
        value = self._safe(self._nvml.nvmlDeviceGetTotalEnergyConsumption,
                           self._handle)
        return None if value is None else float(value)


class CupyProbe:
    """Device memory only, through the CUDA runtime (no NVML)."""

    vendor = "nvidia"

    def info(self) -> list[dict]:
        import cupy

        devices = []
        for i in range(cupy.cuda.runtime.getDeviceCount()):
            p = cupy.cuda.runtime.getDeviceProperties(i)
            devices.append({
                "index": i,
                "vendor": self.vendor,
                "name": _text(p["name"]),
                "memory_bytes": int(p["totalGlobalMem"]),
                "compute_capability": f"{p['major']}.{p['minor']}",
                "multiprocessors": int(p["multiProcessorCount"]),
                "cuda_runtime": _cupy_runtime(),
            })
        return devices

    def sample(self, pids: set[int]) -> dict:
        import cupy

        free, total = cupy.cuda.runtime.memGetInfo()
        return {"used_bytes": int(total - free), "process_bytes": None,
                "util_percent": None, "power_watts": None}

    def energy_mj(self) -> float | None:
        return None


def gpu_probe() -> GpuProbe | None:
    """The best probe for this host, or None without a usable GPU."""
    from karak import accel

    if not accel.cuda_available():
        return None
    try:
        return NvmlProbe()
    except Exception:
        return CupyProbe()


def _text(value) -> str | None:
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def _milli(value) -> float | None:
    return None if value is None else round(value / 1000.0, 1)


def _cupy_runtime() -> str | None:
    try:
        import cupy

        v = cupy.cuda.runtime.runtimeGetVersion()
        return f"{v // 1000}.{v % 1000 // 10}"
    except Exception:
        return None


def _cupy_sm_count(index: int) -> int | None:
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceProperties(index)
                   ["multiProcessorCount"])
    except Exception:
        return None


# ------------------------------------------------------------------ hardware

def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_info(probe: GpuProbe | None) -> dict:
    """CPU, RAM and GPU description for the run record."""
    import psutil

    freq = None
    try:
        f = psutil.cpu_freq()
        freq = None if f is None else round(f.max or f.current, 0)
    except Exception:
        pass
    gpus: list[dict] = []
    if probe is not None:
        try:
            gpus = probe.info()
        except Exception:
            gpus = []
    return {
        "cpu": {
            "model": _cpu_model(),
            "machine": platform.machine(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "affinity_cores": (len(os.sched_getaffinity(0))
                               if hasattr(os, "sched_getaffinity") else None),
            "max_mhz": freq,
        },
        "memory_bytes": int(psutil.virtual_memory().total),
        "gpu_probe": None if probe is None else type(probe).__name__,
        "gpus": gpus,
    }


# --------------------------------------------------------------- node profile

class _ProcessTree:
    """CPU time and resident memory of this process and its children.

    Children (joblib and loky workers) are tracked by pid while the node
    runs, so a worker that exits between samples keeps its last CPU time.
    """

    def __init__(self):
        import psutil

        self._psutil = psutil
        self._me = psutil.Process()
        self._children: dict[tuple[int, float], float] = {}
        self._baseline_children: dict[tuple[int, float], float] = {}

    def _child_cpu(self) -> dict[tuple[int, float], float]:
        out = {}
        try:
            kids = self._me.children(recursive=True)
        except Exception:
            return out
        for kid in kids:
            try:
                t = kid.cpu_times()
                out[(kid.pid, kid.create_time())] = t.user + t.system
            except Exception:
                continue
        return out

    def _own_cpu(self) -> float:
        t = self._me.cpu_times()
        return t.user + t.system + t.children_user + t.children_system

    def start(self) -> None:
        self._baseline_children = self._child_cpu()
        self._children = dict(self._baseline_children)
        self._own_start = self._own_cpu()

    def poll(self) -> tuple[int, set[int]]:
        """Update child CPU times; return (tree RSS bytes, tree pids)."""
        pids = {self._me.pid}
        rss = 0
        try:
            rss = self._me.memory_info().rss
        except Exception:
            pass
        try:
            kids = self._me.children(recursive=True)
        except Exception:
            kids = []
        for kid in kids:
            try:
                with kid.oneshot():
                    rss += kid.memory_info().rss
                    t = kid.cpu_times()
                    self._children[(kid.pid, kid.create_time())] = (
                        t.user + t.system)
                pids.add(kid.pid)
            except Exception:
                continue
        return rss, pids

    def cpu_seconds(self) -> float:
        own = self._own_cpu() - self._own_start
        kids = sum(v - self._baseline_children.get(k, 0.0)
                   for k, v in self._children.items())
        return own + kids


class NodeProfile:
    """Profile of one executed node; see the module docstring."""

    def __init__(self, probe: GpuProbe | None, interval: float,
                 device: str = "cpu"):
        self._probe = probe if device == "cuda" else None
        self._interval = interval
        self.device = device
        self.phases: dict[str, float] = {}
        self.bytes = {"to_device": 0, "to_host": 0}
        self._tree = _ProcessTree()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rss_peak = 0
        self._gpu_used_peak = None
        self._gpu_proc_peak = None
        self._pool_peak = None
        self._util: list[float] = []
        self._power: list[float] = []
        self._samples = 0

    # timing -------------------------------------------------------------
    @contextmanager
    def phase(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.phases[name] = (self.phases.get(name, 0.0)
                                 + time.perf_counter() - t0)

    def add_bytes(self, kind: str, nbytes: int) -> None:
        self.bytes[kind] += int(nbytes)

    # sampling -----------------------------------------------------------
    def _sample(self) -> None:
        rss, pids = self._tree.poll()
        self._rss_peak = max(self._rss_peak, rss)
        self._samples += 1
        if self._probe is None:
            return
        try:
            s = self._probe.sample(pids)
        except Exception:
            return
        if s.get("used_bytes") is not None:
            self._gpu_used_peak = max(self._gpu_used_peak or 0, s["used_bytes"])
        if s.get("process_bytes") is not None:
            self._gpu_proc_peak = max(self._gpu_proc_peak or 0,
                                      s["process_bytes"])
        if s.get("util_percent") is not None:
            self._util.append(s["util_percent"])
        if s.get("power_watts") is not None:
            self._power.append(s["power_watts"])
        pool = _pool_bytes()
        if pool is not None:
            self._pool_peak = max(self._pool_peak or 0, pool)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._tree.start()
        self._energy0 = None if self._probe is None else self._probe.energy_mj()
        self._sample()
        self._rss_start = self._rss_peak
        if self._interval > 0:
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name="karak-profile")
            self._thread.start()

    def finish(self) -> dict:
        wall = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        rss_end, _ = self._tree.poll()
        cpu = self._tree.cpu_seconds()
        out = {
            "device": self.device,
            "wall_seconds": round(wall, 4),
            "phases": {k: round(v, 4) for k, v in self.phases.items()},
            "cpu_seconds": round(cpu, 3),
            "effective_cores": round(cpu / wall, 2) if wall > 0 else None,
            "rss_peak_bytes": int(self._rss_peak),
            "rss_delta_bytes": int(rss_end - self._rss_start),
            "transfer_bytes": dict(self.bytes),
            "samples": self._samples,
        }
        if self._probe is not None:
            e1 = self._probe.energy_mj()
            energy = (None if self._energy0 is None or e1 is None
                      else round((e1 - self._energy0) / 1000.0, 2))
            out["gpu"] = {
                "used_peak_bytes": self._gpu_used_peak,
                "process_peak_bytes": self._gpu_proc_peak,
                "pool_peak_bytes": self._pool_peak,
                "util_mean_percent": _mean(self._util),
                "util_max_percent": max(self._util) if self._util else None,
                "power_mean_watts": _mean(self._power),
                "energy_joules": energy,
            }
        return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def _pool_bytes() -> int | None:
    try:
        import cupy

        return int(cupy.get_default_memory_pool().total_bytes())
    except Exception:
        return None

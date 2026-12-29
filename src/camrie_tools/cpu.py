"""How many CPU cores a run uses: every core available to the process, unless the user limits them.

``available_cpus`` counts the cores this process may actually use (not the machine's total) on Windows, Linux,
macOS and inside containers (CPU affinity and cgroup limits, e.g. an AWS Fargate task). ``cpu_budget`` applies the
user's percentage; ``resolve_workers`` turns the execution settings into the Julia thread count and the number of
slice-preparation workers.
"""
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CPU_PERCENT = 100.0


def _cgroup_limit() -> Optional[int]:
    """The CPU quota of a Linux container (cgroup v2, then v1), rounded up; None when there is none."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
        return None
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def available_cpus() -> int:
    """The cores this process can use: CPU affinity, then the container quota, never less than 1."""
    count = None
    if hasattr(os, "process_cpu_count"):                  # Python 3.13+
        count = os.process_cpu_count()
    if count is None and hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    if not count:
        count = os.cpu_count() or 1
    limit = _cgroup_limit()
    return max(1, min(count, limit) if limit else count)


def cpu_budget(percent: float = DEFAULT_CPU_PERCENT, available: Optional[int] = None) -> int:
    """The cores to use for ``percent`` of the available ones (rounded down, at least 1)."""
    available = available_cpus() if available is None else available
    return max(1, min(available, int(math.floor(available * float(percent) / 100.0 + 1e-9))))


def _cgroup_memory_limit() -> Optional[int]:
    """The memory limit of a Linux container (cgroup v2, then v1); None when there is none."""
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(name).read_text().strip()
            if text != "max" and int(text) < 2 ** 60:
                return int(text)
        except (OSError, ValueError):
            continue
    return None


def available_memory_bytes() -> Optional[int]:
    """Memory that can be used now, without extra packages: psutil if installed, else the operating system's own
    figures (Windows, Linux, macOS), limited by a container's memory limit. ``None`` when it cannot be found."""
    free: Optional[int] = None
    try:
        import psutil

        free = int(psutil.virtual_memory().available)
    except ImportError:
        if os.name == "nt":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                # Windows can also run out of commit (RAM plus pagefile) while RAM is still free: use the smaller one.
                free = int(min(status.ullAvailPhys, status.ullAvailPageFile))
        else:
            try:                                           # Linux
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        free = int(line.split()[1]) * 1024
                        break
            except (OSError, ValueError, IndexError):
                pass
            if free is None:                               # macOS and others: half of the installed memory
                try:
                    free = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2
                except (ValueError, OSError, AttributeError):
                    free = None
    limit = _cgroup_memory_limit()
    if free is not None and limit is not None:
        free = min(free, limit)
    return free if free is not None else limit


MEMORY_SHARE = 0.6              # of the available memory, for the slices prepared at the same time


def resolve_workers(execution: Any, n_slices: int, available: Optional[int] = None,
                    slice_bytes: Optional[int] = None, memory_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Julia threads and slice-preparation workers for a run, with what they were derived from.

    ``execution.n_threads`` and ``execution.parallel_slices`` are optional explicit counts; when absent they follow
    the CPU budget (``execution.cpu_percent`` of the available cores). The automatic number of preparation workers
    is also limited so that ``slice_bytes`` (the estimated memory one slice needs while it is prepared) for every
    worker fits in ``MEMORY_SHARE`` of the available memory (never below one worker).
    """
    available = available_cpus() if available is None else available
    percent = getattr(execution, "cpu_percent", DEFAULT_CPU_PERCENT)
    budget = cpu_budget(percent, available)
    n_threads = getattr(execution, "n_threads", None)
    parallel = getattr(execution, "parallel_slices", None)
    prepare_workers = int(parallel) if parallel else max(1, min(int(n_slices), budget))
    memory = available_memory_bytes() if memory_bytes is None else memory_bytes
    memory_limited = False
    if not parallel and slice_bytes and memory:
        fits = max(1, int(memory * MEMORY_SHARE // slice_bytes))
        if fits < prepare_workers:
            prepare_workers, memory_limited = fits, True
    return {
        "cpus_available": available,
        "cpu_percent": float(percent),
        "cpu_budget": budget,
        "threads": int(n_threads) if n_threads else budget,
        "prepare_workers": prepare_workers,
        "threads_source": "explicit" if n_threads else "cpu_percent",
        "prepare_workers_source": "explicit" if parallel else ("memory" if memory_limited else "cpu_percent"),
        "memory_available_bytes": memory,
        "slice_bytes_estimate": slice_bytes,
    }

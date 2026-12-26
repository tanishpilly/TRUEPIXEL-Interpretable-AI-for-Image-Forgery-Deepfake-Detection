"""
TRUEPIXEL V2 — Zero-Dependency Runtime Memory Telemetry.

Reads actual current process RSS in MiB on Linux (/proc/self/status),
Windows (psapi GetProcessMemoryInfo via ctypes), or Unix (resource fallback).
Never fabricates telemetry — returns None if OS measurement is unavailable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


def get_runtime_memory_mb() -> float | None:
    """Return current process Resident Set Size (RSS) in MiB, or None."""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(float(usage) / divisor, 2)
    except Exception:
        return None


def memory_pressure_exceeded(max_rss_mb: int, head_room_mb: int = 350) -> tuple[bool, float | None]:
    """Check whether loading a large lazy model would breach a configured soft RSS ceiling."""
    if not max_rss_mb or max_rss_mb <= 0:
        return False, get_runtime_memory_mb()
    rss = get_runtime_memory_mb()
    if rss is None:
        return False, None
    return (rss + head_room_mb) > float(max_rss_mb), rss


def runtime_telemetry_dict(container_limit_mb: int = 0) -> dict[str, Any]:
    rss = get_runtime_memory_mb()
    env_limit = container_limit_mb
    if not env_limit:
        raw = os.getenv("RAILWAY_MEMORY_LIMIT_MB", "").strip()
        if raw.isdigit():
            env_limit = int(raw)
    return {
        "process_rss_mb": rss,
        "container_limit_mb": env_limit if env_limit > 0 else None,
        "headroom_mb": round(env_limit - rss, 1) if (env_limit > 0 and rss is not None) else None,
        "recommended_v2_cloud_ram_mb": 4096,
    }

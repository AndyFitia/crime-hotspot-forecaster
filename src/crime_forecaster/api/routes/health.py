"""Health, readiness, and memory telemetry endpoints for Render and ECS."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException

from crime_forecaster import __version__
from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


def _current_memory_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB without extra dependencies."""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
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

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)

        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
        return 0.0

    import resource

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(rss_raw / divisor, 2)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_forecast_service()
    return HealthResponse(
        status="ok",
        version=__version__,
        loaded_cities=[c.city for c in service.list_cities()],
        active_bundles=service.loaded_bundle_names(),
        memory_rss_mb=_current_memory_rss_mb(),
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness() -> ReadinessResponse:
    service = get_forecast_service()
    cities = service.list_cities()
    if not cities:
        raise HTTPException(status_code=503, detail="No enabled city configurations found.")
    return ReadinessResponse(ready=True, configured_cities=len(cities))

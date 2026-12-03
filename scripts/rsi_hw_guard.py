#!/usr/bin/env python3
"""
Ude Alpha — Proposal 27 Hardware-Aware Telemetry Guard (`rsi_hw_guard.py`)
==========================================================================
Probes live AC/Battery power state, NVIDIA GPU VRAM / temperature / wattage,
Host RAM, and E: drive free space. Enforces the Ude Alpha hardware charter:
  - Peak GPU VRAM strictly < 4.0 GB (4096 MiB)
  - Never launch heavy GPU training when unplugged (battery mode) or GPU >= 82 C
  - Persists machine-readable state to `checkpoints/ude_alpha_hw_state.json`
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_PATH = os.path.join(ROOT_DIR, "checkpoints", "ude_alpha_hw_state.json")


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _probe_host_ram() -> dict:
    try:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        gb = 1024.0 ** 3
        return {
            "total_gb": round(st.ullTotalPhys / gb, 2),
            "avail_gb": round(st.ullAvailPhys / gb, 2),
            "load_pct": int(st.dwMemoryLoad),
        }
    except Exception as e:
        return {"error": str(e)}


def _probe_battery() -> dict:
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=8, stderr=subprocess.DEVNULL).strip()
        if not out:
            return {"present": False, "ac_connected": True, "charge_pct": 100, "battery_status": 2}
        data = json.loads(out)
        if isinstance(data, list):
            data = data[0]
        status = int(data.get("BatteryStatus", 2))
        charge = int(data.get("EstimatedChargeRemaining", 100))
        # Win32_Battery.BatteryStatus: 2 = AC / Connected (also 6,7,8,9 are charging states)
        ac_connected = status in (2, 6, 7, 8, 9)
        return {
            "present": True,
            "ac_connected": ac_connected,
            "charge_pct": charge,
            "battery_status": status,
        }
    except Exception as e:
        return {"present": False, "ac_connected": True, "charge_pct": None, "error": str(e)}


def _probe_gpu() -> dict:
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=6, stderr=subprocess.DEVNULL).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_total_mb": int(float(parts[1])),
            "vram_used_mb": int(float(parts[2])),
            "vram_free_mb": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
            "power_w": round(float(parts[5]), 2),
            "util_pct": int(float(parts[6])),
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


def _probe_disk(path: str) -> dict:
    try:
        u = shutil.disk_usage(path)
        gb = 1024.0 ** 3
        return {
            "mount": os.path.splitdrive(os.path.abspath(path))[0] or path,
            "total_gb": round(u.total / gb, 2),
            "free_gb": round(u.free / gb, 2),
        }
    except Exception as e:
        return {"error": str(e)}


def probe_hw(write_state: bool = True) -> dict:
    bat = _probe_battery()
    gpu = _probe_gpu()
    ram = _probe_host_ram()
    disk = _probe_disk(ROOT_DIR)

    reasons = []
    mode = "FULL_AC_RSI"
    allow_gpu_training = True

    if not bat.get("ac_connected", True):
        mode = "BATTERY_LOW_POWER"
        allow_gpu_training = False
        reasons.append(f"On battery power (charge={bat.get('charge_pct')}%, status={bat.get('battery_status')})")
    elif not gpu.get("available", False):
        mode = "CPU_ONLY"
        allow_gpu_training = False
        reasons.append("No NVIDIA GPU detected")
    elif gpu.get("temp_c", 0) >= 82:
        mode = "THERMAL_THROTTLE"
        allow_gpu_training = False
        reasons.append(f"GPU temperature {gpu.get('temp_c')}C >= 82C limit")
    elif gpu.get("vram_free_mb", 0) < 3500:
        mode = "VRAM_CONSTRAINED"
        allow_gpu_training = False
        reasons.append(f"GPU free VRAM {gpu.get('vram_free_mb')} MiB < 3500 MiB")

    if disk.get("free_gb", 0.0) < 5.0:
        allow_gpu_training = False
        reasons.append(f"Disk free {disk.get('free_gb')} GB < 5.0 GB safety floor")

    # Enforce Proposal 27 Charter: < 4.0 GB peak VRAM
    free_mb = gpu.get("vram_free_mb", 0) if gpu.get("available") else 0
    rec_vram_mb = min(3800, max(0, free_mb - 1500)) if allow_gpu_training else 0

    state = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "allow_gpu_training": allow_gpu_training,
        "charter_vram_limit_mb": 4096,
        "recommended_vram_budget_mb": rec_vram_mb,
        "reasons": reasons,
        "battery": bat,
        "gpu": gpu,
        "host_ram": ram,
        "disk": disk,
    }
    if write_state:
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    return state


def assert_safe_for_training(min_vram_mb: int = 2000, min_disk_gb: float = 5.0) -> dict:
    st = probe_hw(write_state=True)
    if not st["allow_gpu_training"]:
        raise RuntimeError(f"RSI HW Guard blocked GPU training ({st['mode']}): {st['reasons']}")
    if st["gpu"].get("vram_free_mb", 0) < min_vram_mb:
        raise RuntimeError(f"RSI HW Guard: free VRAM {st['gpu'].get('vram_free_mb')} MiB < {min_vram_mb} MiB")
    if st["disk"].get("free_gb", 0.0) < min_disk_gb:
        raise RuntimeError(f"RSI HW Guard: free disk {st['disk'].get('free_gb')} GB < {min_disk_gb} GB")
    return st


if __name__ == "__main__":
    st = probe_hw(write_state=True)
    print(json.dumps(st, indent=2))
    if "--require-ac" in sys.argv and not st["allow_gpu_training"]:
        sys.exit(2)

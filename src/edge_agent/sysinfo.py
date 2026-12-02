"""Hardware/software fingerprint stored with every benchmark and eval result."""
from __future__ import annotations

import os
import platform
import subprocess
import sys


def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        elif sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def environment(n_threads: int | None = None) -> dict:
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
        ram = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        cores, ram = os.cpu_count(), None
    env = {
        "cpu": cpu_name(),
        "physical_cores": cores,
        "ram_gib": ram,
        "n_threads": n_threads,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import llama_cpp
        env["llama_cpp_python"] = llama_cpp.__version__
        env["system_info"] = llama_cpp.llama_print_system_info().decode().strip()
    except ImportError:
        pass
    try:
        env["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        env["git_sha"] = None
    return env

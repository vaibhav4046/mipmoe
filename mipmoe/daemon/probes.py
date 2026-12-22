"""OS probes for the daemon. Every probe returns None for what it cannot measure.

The nvidia-smi queries and the Windows GPU performance counters are the sources
benchmarks/profile_root_cause.py used for the root-cause profile. Two things differ:
shared GPU memory is read from the NVIDIA adapter's own counter (the benchmark summed
the per-process Shared Usage counter over every process and adapter, which also counts
the integrated GPU's normal memory and counts shared surfaces once per process), and
the NVIDIA adapter is identified by its LUID from the DirectX registry key.
"""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass

MIB = 1024 * 1024
NVIDIA_SMI_TIMEOUT_S = 10
COUNTER_TIMEOUT_S = 60
NVIDIA_VENDOR_ID = 0x10DE
DIRECTX_KEY = r"SOFTWARE\Microsoft\DirectX"
# one PowerShell call: "<counter path>|<bytes>" per instance of the four counters
_COUNTER_SCRIPT = (
    "$ErrorActionPreference='Stop';"
    "(Get-Counter @('\\GPU Process Memory(*)\\Dedicated Usage',"
    "'\\GPU Process Memory(*)\\Shared Usage',"
    "'\\GPU Adapter Memory(*)\\Dedicated Usage',"
    "'\\GPU Adapter Memory(*)\\Shared Usage')).CounterSamples | "
    "ForEach-Object { $_.Path + '|' + [string][int64]$_.CookedValue }"
)
_PROCESS_RE = re.compile(r"gpu process memory\(pid_(\d+)_luid_(\w+?)_phys_\d+\)\\(dedicated|shared) usage")
_ADAPTER_RE = re.compile(r"gpu adapter memory\(luid_(\w+?)_phys_\d+\)\\(dedicated|shared) usage")


@dataclass(frozen=True)
class RamSample:
    total_mib: float
    available_mib: float
    pagefile_used_mib: float
    pagefile_total_mib: float


@dataclass(frozen=True)
class GpuSample:
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    temperature_c: float | None = None
    power_w: float | None = None


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    luid: str
    dedicated_mib: float
    shared_mib: float
    name: str | None = None


@dataclass(frozen=True)
class Sample:
    """One reading of everything the policy looks at."""

    ram: RamSample | None = None
    gpu: GpuSample = GpuSample()
    shared_gpu_mib: float | None = None        # shared memory in use on the NVIDIA adapter
    other_vram_mib: float | None = None        # dedicated VRAM held by other processes
    other_vram_top: tuple[GpuProcess, ...] = ()


def read_ram() -> RamSample | None:
    try:
        import psutil
    except ImportError:
        return None
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return RamSample(memory.total / MIB, memory.available / MIB, swap.used / MIB, swap.total / MIB)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # nvidia-smi prints [N/A] for a field the card does not report
        return None


def parse_nvidia_smi(output: str) -> GpuSample:
    line = next((row for row in output.splitlines() if row.strip()), "")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 4:
        return GpuSample()
    return GpuSample(*(_number(part) for part in parts[:4]))


def read_gpu(run=subprocess.run) -> GpuSample:
    """Dedicated memory, temperature and power of the first NVIDIA GPU."""
    try:
        out = run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S).stdout
    except (OSError, subprocess.SubprocessError):
        return GpuSample()
    return parse_nvidia_smi(out)


def parse_gpu_counters(output: str) -> tuple[list[GpuProcess], dict[str, dict[str, float]]]:
    """(per-process memory per adapter, {luid: {"dedicated": MiB, "shared": MiB}})."""
    usage: dict[tuple[int, str], dict[str, float]] = {}
    adapters: dict[str, dict[str, float]] = {}
    for line in output.splitlines():
        path, _, raw = line.strip().lower().rpartition("|")
        value = _number(raw)
        if value is None:
            continue
        process = _PROCESS_RE.search(path)
        if process:
            key = (int(process.group(1)), process.group(2))
            usage.setdefault(key, {})[process.group(3)] = value / MIB
            continue
        adapter = _ADAPTER_RE.search(path)
        if adapter:
            adapters.setdefault(adapter.group(1), {})[adapter.group(2)] = value / MIB
    processes = [GpuProcess(pid, luid, kinds.get("dedicated", 0.0), kinds.get("shared", 0.0))
                 for (pid, luid), kinds in usage.items()]
    return processes, adapters


def read_gpu_counters(run=subprocess.run) -> tuple[list[GpuProcess], dict[str, dict[str, float]]] | None:
    """The Windows GPU performance counters; None off Windows or when they cannot be read."""
    if sys.platform != "win32":
        return None
    try:
        result = run(["powershell", "-NoProfile", "-Command", _COUNTER_SCRIPT],
                     capture_output=True, text=True, timeout=COUNTER_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return parse_gpu_counters(result.stdout)


def read_nvidia_luids() -> frozenset[str]:
    """LUIDs the DirectX registry key records for NVIDIA adapters, as the counters spell them."""
    if sys.platform != "win32":
        return frozenset()
    import winreg

    luids: set[str] = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DIRECTX_KEY) as root:
            for index in range(winreg.QueryInfoKey(root)[0]):
                with winreg.OpenKey(root, winreg.EnumKey(root, index)) as key:
                    try:
                        vendor = winreg.QueryValueEx(key, "VendorId")[0]
                        luid = int(winreg.QueryValueEx(key, "AdapterLuid")[0])
                    except OSError:
                        continue  # not an adapter key
                    if vendor == NVIDIA_VENDOR_ID and luid:
                        luids.add(f"0x{luid >> 32:08x}_0x{luid & 0xFFFFFFFF:08x}")
    except OSError:
        return frozenset()
    return frozenset(luids)


def nvidia_luid(adapters: dict[str, dict[str, float]], known: frozenset[str]) -> str | None:
    """The one live adapter that is an NVIDIA card; None when there is none or several."""
    live = [luid for luid in adapters if luid in known]
    return live[0] if len(live) == 1 else None


def _process_name(pid: int) -> str | None:
    try:
        import psutil

        return psutil.Process(pid).name()
    except Exception:  # gone, access denied, or psutil missing: the name is simply unknown
        return None


def other_vram(processes: list[GpuProcess], luid: str | None, own_pids: frozenset[int],
               top: int = 5, name_of=_process_name) -> tuple[float | None, tuple[GpuProcess, ...]]:
    """Dedicated MiB on the NVIDIA adapter held by processes the daemon did not start."""
    if luid is None:
        return None, ()
    others = [p for p in processes if p.luid == luid and p.pid not in own_pids and p.dedicated_mib > 0]
    others.sort(key=lambda p: p.dedicated_mib, reverse=True)
    named = tuple(GpuProcess(p.pid, p.luid, p.dedicated_mib, p.shared_mib, name_of(p.pid))
                  for p in others[:top])
    return sum(p.dedicated_mib for p in others), named


def read_sample(own_pids: frozenset[int] = frozenset(), run=subprocess.run) -> Sample:
    """Everything at once; the GPU counters cost about a second on Windows."""
    gpu = read_gpu(run)
    counters = read_gpu_counters(run)
    if counters is None:
        return Sample(ram=read_ram(), gpu=gpu)
    processes, adapters = counters
    luid = nvidia_luid(adapters, read_nvidia_luids())
    other_mib, top = other_vram(processes, luid, own_pids)
    shared = adapters[luid].get("shared") if luid is not None else None
    return Sample(ram=read_ram(), gpu=gpu, shared_gpu_mib=shared,
                  other_vram_mib=other_mib, other_vram_top=top)

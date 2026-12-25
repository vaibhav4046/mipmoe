"""Give host RAM to the experts that stay on the CPU, once an engine has loaded.

trim_working_set returns the engine's cold mapped pages to Windows; read_cpu_experts then fills the freed file cache with
the expert tensors the CPU will use, in one sequential pass. Neither step helps alone (benchmarks/results/cold_start.json).

llama-server memory-maps the whole GGUF. After load, pages behind tensors that were copied to the GPU stay in the
process working set although nothing reads them again, so a 16 GB host starts paging. EmptyWorkingSet moves clean
file-backed pages to the standby list: they count as available, and a page that is still needed (a CPU expert) comes
back with a soft fault while it is on standby, or from the file once reused. Private dirty pages may be written to the
pagefile. No data is lost.
"""
from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path

from apex_harness.gguf import Reader

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_SET_QUOTA = 0x0100
READ_BYTES = 8 << 20
LOCK_MARGIN = 1 << 30      # left for everything else on the computer


def trim_working_set(pid: int) -> bool:
    """True when Windows trimmed the process. False on other systems, or when the process is gone or not ours."""
    if os.name != "nt":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.K32EmptyWorkingSet.argtypes = kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_SET_QUOTA, False, pid)
    if not handle:
        return False
    try:
        return bool(kernel32.K32EmptyWorkingSet(handle))
    finally:
        kernel32.CloseHandle(handle)


def cpu_expert_ranges(model: Path, cpu_layers: int) -> list[tuple[Path, int, int]]:
    """(file, offset, bytes) of the expert tensors of the first cpu_layers blocks, over every shard of a split GGUF."""
    shards = sorted(model.parent.glob(re.sub(r"-\d{5}-of-", "-?????-of-", model.name)))
    ranges = []
    for shard in shards:
        reader = Reader(shard)
        tensors = sorted(reader.read()[1], key=lambda t: t["offset"])
        if not tensors:     # a first shard may hold metadata only
            continue
        ends = [t["offset"] for t in tensors[1:]] + [shard.stat().st_size - reader.data_offset]
        for tensor, end in zip(tensors, ends, strict=True):
            block = re.match(r"blk\.(\d+)\.ffn_\w+_(?:ch)?exps\.", tensor["name"])
            if block and int(block[1]) < cpu_layers:
                ranges.append((shard, reader.data_offset + tensor["offset"], end - tensor["offset"]))
    return ranges


def lock_fits(model: Path, cpu_layers: int) -> bool:
    """Whether the experts on the CPU can be locked in RAM. Locked, other programs cannot push them out to the disk."""
    import psutil

    try:
        need = sum(size for _, _, size in cpu_expert_ranges(model, cpu_layers))
    except (OSError, ValueError, EOFError):
        return False
    return 0 < need <= psutil.virtual_memory().available - LOCK_MARGIN


def read_cpu_experts(model: Path, cpu_layers: int) -> int:
    """Read those tensors in file order so the first prompt finds them in the file cache. Returns the bytes read."""
    total = 0
    for path, offset, size in cpu_expert_ranges(model, cpu_layers):
        with path.open("rb", buffering=0) as f:
            f.seek(offset)
            while size > 0 and (chunk := f.read(min(size, READ_BYTES))):
                size -= len(chunk)
                total += len(chunk)
    return total


def settle_experts(pid: int, model: Path, cpu_layers: int) -> int:
    """Run both steps for a freshly loaded engine. Returns the bytes read, 0 where the trim is not available."""
    return read_cpu_experts(model, cpu_layers) if trim_working_set(pid) else 0

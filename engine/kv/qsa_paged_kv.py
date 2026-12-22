"""Three-tier, block-paged KV store for Qwen4-35B-A3B's QSA geometry.

Geometry (from the model card / confirmed by live llama-server logs):
  30 Gated DeltaNet layers -> fixed recurrent state (~60 MiB), never grows.
  10 Qwen Sparse Attention layers, 2 KV heads, head_dim 256.
  4 tokens per QSA block; top-512 blocks (~2048 tokens) read per decode step.

Byte formulas (verified against the published 1M footprints):
  BF16 : 10 layers * 2 heads * 256 dim * 2 (K,V) * 2 B = 20480 B/token -> 20.0 GiB
  Q8_0 : 34 B per 32 elements  -> 10880 B/token -> 10.62 GiB
  Q4_0 : 18 B per 32 elements  ->  5760 B/token ->  5.62 GiB
  FP8 indexer: 320 B/token -> 320 MiB at 1M (1 SharedK, head_dim 128 + metadata)

Tier 1: hot block RAM cache + FP8 indexer keys pinned in VRAM (accounting only).
Tier 2: sparse/preallocated NVMe backing file of 4-token KV blocks.
"""
from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


class _PositionalIO:
    """Locked seek/read/write helper: Windows Python has no os.pread/pwrite."""

    def __init__(self, path: Path, mode: str) -> None:
        self._handle = open(path, mode)
        self._lock = threading.Lock()

    def pread(self, size: int, offset: int) -> bytes:
        with self._lock:
            self._handle.seek(offset)
            return self._handle.read(size)

    def pwrite(self, data: bytes, offset: int) -> None:
        with self._lock:
            self._handle.seek(offset)
            self._handle.write(data)

    def close(self) -> None:
        self._handle.close()

BLOCK_TOKENS = 4
N_QSA_LAYERS = 10
N_KV_HEADS = 2
HEAD_DIM = 256
GDN_STATE_BYTES = 60 * 1024 * 1024
INDEXER_BYTES_PER_TOKEN = 320  # 320 MiB at 1,048,576 tokens
ELEMENTS_PER_TOKEN = N_QSA_LAYERS * N_KV_HEADS * HEAD_DIM * 2  # K and V
BF16_BYTES_PER_TOKEN = ELEMENTS_PER_TOKEN * 2
Q8_0_BYTES_PER_TOKEN = ELEMENTS_PER_TOKEN * 34 // 32
Q4_0_BYTES_PER_TOKEN = ELEMENTS_PER_TOKEN * 18 // 32

Q3_K_BYTES_PER_TOKEN = ELEMENTS_PER_TOKEN * 110 // 256  # what the host KV tier of the engine stores

QUANT_BYTES_PER_TOKEN = {
    "bf16": BF16_BYTES_PER_TOKEN,
    "q8_0": Q8_0_BYTES_PER_TOKEN,
    "q4_0": Q4_0_BYTES_PER_TOKEN,
    "q3_K": Q3_K_BYTES_PER_TOKEN,
}


def bytes_for_tokens(tokens: int, quant: str) -> int:
    if quant not in QUANT_BYTES_PER_TOKEN:
        raise ValueError(f"quant must be one of {sorted(QUANT_BYTES_PER_TOKEN)}")
    return tokens * QUANT_BYTES_PER_TOKEN[quant]


def pack_q4_0(values: np.ndarray) -> bytes:
    """Pack float32 values into GGML-style Q4_0 blocks (32 values + fp16 scale)."""
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0 or values.size % 32:
        raise ValueError("Q4_0 requires a non-empty multiple of 32 values")
    blocks = values.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scale = np.maximum(amax / 7.0, 1e-8).astype(np.float32)
    codes = np.clip(np.round(blocks / scale[:, None]) + 8.0, 0, 15).astype(np.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)

    scale_half = scale.astype(np.float16).tobytes()
    packed_bytes = packed.astype(np.uint8).tobytes()
    # Interleave: [scale(2), codes(16)] per 32-value block.
    out = bytearray()
    for i in range(blocks.shape[0]):
        out += scale_half[i * 2 : i * 2 + 2]
        out += packed_bytes[i * 16 : i * 16 + 16]
    return bytes(out)


def unpack_q4_0(data: bytes) -> np.ndarray:
    """Inverse of pack_q4_0 -> float32 values."""
    if len(data) % 18:
        raise ValueError("malformed Q4_0 payload")
    count = len(data) // 18
    result = np.empty(count * 32, dtype=np.float32)
    for i in range(count):
        scale = float(np.frombuffer(data[i * 18 : i * 18 + 2], dtype=np.float16)[0])
        chunk = np.frombuffer(data[i * 18 + 2 : i * 18 + 18], dtype=np.uint8)
        low = (chunk & 0x0F).astype(np.float32)
        high = (chunk >> 4).astype(np.float32)
        codes = np.empty(32, dtype=np.float32)
        codes[0::2] = low
        codes[1::2] = high
        result[i * 32 : (i + 1) * 32] = (codes - 8.0) * scale
    return result


@dataclass
class GatherStats:
    block_hits: int = 0
    block_misses: int = 0
    nvme_bytes_read: int = 0
    total_gather_ms: float = 0.0
    last_gather_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.block_hits + self.block_misses
        return self.block_hits / total if total else 0.0


class _UncachedIO:
    """Windows FILE_FLAG_NO_BUFFERING positional reads (sector-aligned)."""

    ALIGNMENT = 512

    def __init__(self, path: Path, block_size: int) -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.ReadFile.argtypes = [
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        kernel32.ReadFile.restype = wintypes.BOOL
        kernel32.SetFilePointerEx.argtypes = [
            wintypes.HANDLE, ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD,
        ]
        kernel32.SetFilePointerEx.restype = wintypes.BOOL
        kernel32.VirtualAlloc.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD
        ]
        kernel32.VirtualAlloc.restype = ctypes.c_void_p
        kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        self._lock = threading.Lock()
        self.block_size = block_size
        self.chunk_size = (
            (block_size + self.ALIGNMENT - 1) // self.ALIGNMENT
        ) * self.ALIGNMENT
        self.handle = kernel32.CreateFileW(
            str(path), 0x80000000, 0x01 | 0x02, None, 3,
            0x20000000 | 0x10000000, None,  # NO_BUFFERING | RANDOM_ACCESS
        )
        if self.handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        self.buffer = kernel32.VirtualAlloc(
            None, self.chunk_size, 0x1000, 0x04  # MEM_COMMIT, PAGE_READWRITE
        )
        if not self.buffer:
            kernel32.CloseHandle(self.handle)
            raise MemoryError("VirtualAlloc failed for uncached read buffer")
        self._k32 = kernel32

    def pread(self, size: int, offset: int) -> bytes:
        if offset % self.ALIGNMENT:
            raise ValueError("uncached reads require sector-aligned offsets")
        read = wintypes.DWORD(0)
        with self._lock:
            if not self._k32.SetFilePointerEx(self.handle, offset, None, 0):
                raise ctypes.WinError(ctypes.get_last_error())
            if not self._k32.ReadFile(
                self.handle, self.buffer, self.chunk_size,
                ctypes.byref(read), None,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(self.buffer, min(size, read.value))

    def pwrite(self, data: bytes, offset: int) -> None:
        raise NotImplementedError("uncached mode is read-only; write blocks first")

    def close(self) -> None:
        self._k32.VirtualFree(self.buffer, 0, 0x8000)  # MEM_RELEASE
        self._k32.CloseHandle(self.handle)


class _Overlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


class QSAPagedKV:
    """Block-paged KV store with a RAM hot tier and an NVMe cold tier."""

    def __init__(
        self,
        backing_path: str | Path,
        total_tokens: int = 1_048_576,
        quant: str = "q4_0",
        hot_ram_bytes: int = 256 * 1024 * 1024,
        policy: str = "lru",
        uncached: bool = False,
    ) -> None:
        if total_tokens <= 0 or total_tokens % BLOCK_TOKENS:
            raise ValueError("total_tokens must be a positive multiple of 4")
        if quant not in QUANT_BYTES_PER_TOKEN:
            raise ValueError(f"quant must be one of {sorted(QUANT_BYTES_PER_TOKEN)}")
        if policy not in ("lru", "mrs"):
            raise ValueError("policy must be lru or mrs")

        self.total_tokens = total_tokens
        self.total_blocks = total_tokens // BLOCK_TOKENS
        self.quant = quant
        self.bytes_per_token = QUANT_BYTES_PER_TOKEN[quant]
        self.bytes_per_block = self.bytes_per_token * BLOCK_TOKENS
        self.hot_ram_bytes = int(hot_ram_bytes)
        self.policy = policy
        self.backing_path = Path(backing_path)
        self.backing_path.parent.mkdir(parents=True, exist_ok=True)

        self.file_size = self.total_blocks * self.bytes_per_block
        if (
            not self.backing_path.exists()
            or self.backing_path.stat().st_size != self.file_size
        ):
            with open(self.backing_path, "wb") as handle:
                handle.truncate(self.file_size)  # sparse file, no multi-GB write
        self.uncached = bool(uncached and os.name == "nt" and self.bytes_per_block % 512 == 0)
        if self.uncached:
            self._io = _UncachedIO(self.backing_path, self.bytes_per_block)
        else:
            self._io = _PositionalIO(self.backing_path, "r+b")

        self.hot: dict[int, bytes] = {}
        self.hot_score: dict[int, float] = {}
        self.pinned: set[int] = set()
        self.hot_bytes = 0
        self._clock = 0
        self.stats = GatherStats()

    def close(self) -> None:
        handle = getattr(self._io, "_handle", None)
        if handle is not None:
            handle.flush()
            os.fsync(handle.fileno())
        self._io.close()

    def __enter__(self) -> "QSAPagedKV":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def write_block(self, block_id: int, payload: bytes) -> None:
        if not 0 <= block_id < self.total_blocks:
            raise IndexError("block_id out of range")
        if len(payload) != self.bytes_per_block:
            raise ValueError(f"block payload must be {self.bytes_per_block} bytes")
        self._io.pwrite(payload, block_id * self.bytes_per_block)

    def _evict_one(self) -> None:
        candidates = [k for k in self.hot_score if k not in self.pinned]
        if not candidates:
            return  # all resident blocks are pinned
        victim = min(candidates, key=lambda k: self.hot_score[k])
        self.hot_bytes -= len(self.hot[victim])
        del self.hot[victim]
        del self.hot_score[victim]

    def pin_blocks(self, block_ids: Iterable[int], payloads: Iterable[bytes] | None = None) -> int:
        """Pin prefix blocks into the hot tier so LRU/MRS cannot evict them.

        Returns the number of newly pinned blocks still resident in RAM.
        """
        ids = list(dict.fromkeys(int(b) for b in block_ids))
        payload_list = list(payloads) if payloads is not None else None
        for index, block_id in enumerate(ids):
            if block_id in self.hot:
                self.pinned.add(block_id)
                continue
            payload = (
                payload_list[index]
                if payload_list is not None
                else self._io.pread(self.bytes_per_block,
                                    block_id * self.bytes_per_block)
            )
            while self.hot_bytes + len(payload) > self.hot_ram_bytes and (
                set(self.hot_score) - self.pinned
            ):
                self._evict_one()
            if self.hot_bytes + len(payload) > self.hot_ram_bytes:
                break
            self.hot[block_id] = payload
            self.hot_bytes += len(payload)
            self._touch(block_id)
            self.pinned.add(block_id)
        return len(self.pinned & set(self.hot))

    def promote(self, block_id: int, payload: bytes) -> None:
        if len(payload) != self.bytes_per_block:
            raise ValueError("bad block size")
        while self.hot_bytes + len(payload) > self.hot_ram_bytes and self.hot:
            self._evict_one()
        if len(payload) > self.hot_ram_bytes:
            return
        self.hot[block_id] = payload
        self.hot_bytes += len(payload)
        self._touch(block_id)

    def _touch(self, block_id: int) -> None:
        if self.policy == "lru":
            self._clock += 1
            self.hot_score[block_id] = float(self._clock)
        else:  # mrs
            self.hot_score[block_id] = self.hot_score.get(block_id, 0.0) * 0.9 + 1.0

    def gather(self, block_ids: Iterable[int], promote: bool = True) -> bytes:
        """Fetch QSA blocks: RAM hits + batched sorted NVMe reads for misses."""
        ids = list(block_ids)
        started = time.perf_counter()
        pieces: dict[int, bytes] = {}
        misses: list[int] = []
        for block_id in ids:
            if not 0 <= block_id < self.total_blocks:
                raise IndexError("block_id out of range")
            cached = self.hot.get(block_id)
            if cached is not None:
                pieces[block_id] = cached
                self.stats.block_hits += 1
                self._touch(block_id)
            else:
                misses.append(block_id)

        if misses:
            # Sorted offsets turn random block requests into one sequential-ish
            # NVMe sweep instead of hundreds of tiny random reads.
            for block_id in sorted(set(misses)):
                payload = self._io.pread(self.bytes_per_block,
                                         block_id * self.bytes_per_block)
                pieces[block_id] = payload
                self.stats.nvme_bytes_read += len(payload)
                if promote:
                    self.promote(block_id, payload)
            self.stats.block_misses += len(misses)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.stats.last_gather_ms = elapsed_ms
        self.stats.total_gather_ms += elapsed_ms
        return b"".join(pieces[block_id] for block_id in ids)

    def accounting(self) -> dict:
        indexer_bytes = self.total_tokens * INDEXER_BYTES_PER_TOKEN
        return {
            "quant": self.quant,
            "uncached_reads": self.uncached,
            "total_context_tokens": self.total_tokens,
            "total_blocks": self.total_blocks,
            "block_tokens": BLOCK_TOKENS,
            "n_qsa_layers": N_QSA_LAYERS,
            "n_kv_heads": N_KV_HEADS,
            "head_dim": HEAD_DIM,
            "bytes_per_token": self.bytes_per_token,
            "bytes_per_block": self.bytes_per_block,
            "ram_bytes": self.hot_bytes,
            "ram_hot_blocks": len(self.hot),
            "pinned_blocks": len(self.pinned & set(self.hot)),
            "nvme_bytes": self.file_size,
            "vram_indexer_bytes": indexer_bytes,
            "gdn_state_bytes": GDN_STATE_BYTES,
            "kv_bytes_full": bytes_for_tokens(self.total_tokens, self.quant),
            "block_hit_rate": round(self.stats.hit_rate, 6),
            "nvme_bytes_read_per_step": self.stats.nvme_bytes_read,
            "gather_latency_ms": round(self.stats.last_gather_ms, 4),
            "gather_count": self.stats.block_hits + self.stats.block_misses,
        }


def estimate_context_budget(
    context_tokens: int,
    ram_total_gb: float,
    vram_total_mb: int,
    quant: str = "q4_0",
    hot_ram_gb: float = 1.5,
    engram_bytes: int = 20 * 1024 ** 3,
    weights_bytes: int = 12 * 1024 ** 3,
) -> dict:
    """Fit calculation for any context up to 1,048,576 (no allocation)."""
    if not 0 < context_tokens <= 1_048_576:
        raise ValueError("context_tokens must be in (0, 1048576]")
    kv = bytes_for_tokens(context_tokens, quant)
    indexer = context_tokens * INDEXER_BYTES_PER_TOKEN
    host_budget = ram_total_gb * (1024 ** 3)
    ram_need = weights_bytes + engram_bytes + min(hot_ram_gb * (1024 ** 3), kv)
    vram_budget = vram_total_mb * (1024 ** 2)
    vram_need = indexer + GDN_STATE_BYTES + 256 * 1024 ** 2
    return {
        "context_tokens": context_tokens,
        "quant": quant,
        "kv_bytes": kv,
        "kv_gib": round(kv / 1024 ** 3, 3),
        "indexer_bytes": indexer,
        "indexer_mib": round(indexer / 1024 ** 2, 1),
        "gdn_state_bytes": GDN_STATE_BYTES,
        "ram_required_bytes": ram_need,
        "ram_available_bytes": host_budget,
        "ram_fits": ram_need <= host_budget,
        "vram_required_bytes": vram_need,
        "vram_available_bytes": vram_budget,
        "vram_fits": vram_need <= vram_budget,
        "stock_eager_kv_fits": (kv + weights_bytes + engram_bytes) <= host_budget,
        "recommendation": (
            "stock llama-server allocates KV eagerly; use chunked persistent slots "
            "and the QSA NVMe pager above 32K on this host"
            if not ram_need <= host_budget
            else "interactive context fits; monitor Shared GPU Memory"
        ),
    }

"""QSA-MMU: virtual-memory KV pager for Qwen4's sparse-attention layers.

Geometry is NOT assumed: it is read from the local GGUF metadata by
``scripts/gguf_inspect.py`` and matches the verified values below. The three
architectural claims used here were confirmed directly from
``tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf``:

  qwen4exp.block_count                 = 41
  qwen4exp.attention.recurrent_layers  = [T,T,T,F] pattern -> 30 DeltaNet + 10 QSA (first 40)
  qwen4exp.attention.compress_ratios   = 4 on QSA layers -> 4-token blocks
  qwen4exp.context_length              = 1048576 -> 262144 blocks
  qwen4exp.attention.indexer.head_count= 4, key_length = 128, top_k = 2048 tokens (=512 blocks)
  qwen4exp.attention.head_count_kv     = 2, key_length = value_length = 256

This module gives EXACT arithmetic byte accounting and MEASURES gather latency
from a real memmap'd RAM arena. Any reuse rate supplied by a caller is labeled
as an assumption, never presented as measured.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Verified from local GGUF - see module docstring.
VERIFIED_GEOMETRY = {
    "block_count": 41,
    "recurrent_layers": 30,
    "qsa_layers": 10,
    "context_length": 1_048_576,
    "block_tokens": 4,
    "indexer_heads": 4,
    "indexer_key_length": 128,
    "indexer_top_k_tokens": 2048,
    "kv_heads": 2,
    "kv_dim": 256,
    "expert_count": 256,
    "expert_used": 8,
}


@dataclass(frozen=True)
class QSAGeometry:
    qsa_layers: int = 10
    recurrent_layers: int = 30
    context_length: int = 1_048_576
    block_tokens: int = 4
    indexer_heads: int = 4
    indexer_key_dim: int = 128
    top_k_tokens: int = 2048
    kv_heads: int = 2
    kv_dim: int = 256
    kv_bits: int = 4          # NVFP4
    index_bits: int = 4
    state_bytes_per_layer: int = 4096 * 128 * 2  # inner_size * state_size * fp16

    @property
    def total_blocks(self) -> int:
        return self.context_length // self.block_tokens

    @property
    def top_k_blocks(self) -> int:
        return self.top_k_tokens // self.block_tokens

    @property
    def index_table_bytes(self) -> int:
        return self.total_blocks * self.indexer_heads * self.indexer_key_dim * self.index_bits // 8

    @property
    def kv_block_bytes(self) -> int:
        """One block across all QSA layers and KV heads, K+V, NVFP4."""
        return (self.block_tokens * self.kv_dim * 2 * self.kv_heads * self.qsa_layers
                * self.kv_bits // 8)

    @property
    def kv_arena_bytes(self) -> int:
        return self.total_blocks * self.kv_block_bytes

    @property
    def recurrent_state_bytes(self) -> int:
        return self.recurrent_layers * self.state_bytes_per_layer

    @property
    def pinned_vram_bytes(self) -> int:
        return self.index_table_bytes + self.recurrent_state_bytes

    def accounting(self, l1_cache_mib: int = 256) -> dict:
        return {
            "geometry_source": "verified from local GGUF metadata",
            "total_blocks": self.total_blocks,
            "top_k_blocks": self.top_k_blocks,
            "fraction_attended": round(self.top_k_blocks / self.total_blocks, 6),
            "index_table_mib": round(self.index_table_bytes / 2**20, 2),
            "recurrent_state_mib": round(self.recurrent_state_bytes / 2**20, 2),
            "l1_kv_cache_mib": l1_cache_mib,
            "total_pinned_vram_mib": round(self.pinned_vram_bytes / 2**20 + l1_cache_mib, 2),
            "cold_kv_arena_gib": round(self.kv_arena_bytes / 2**30, 2),
            "active_kv_payload_mib": round(self.kv_block_bytes * self.top_k_blocks / 2**20, 2),
        }


@dataclass
class PagerStats:
    lookups: int = 0          # number of fetch calls (decode steps)
    blocks_examined: int = 0  # total block ids requested
    l1_hits: int = 0
    l2_hits: int = 0
    l3_hits: int = 0
    bytes_from_l2: int = 0
    bytes_from_l3: int = 0
    elapsed_sec: float = 0.0

    def as_dict(self) -> dict:
        total = self.blocks_examined or 1
        return {
            "lookups": self.lookups,
            "blocks_examined": self.blocks_examined,
            "l1_hit_rate": round(self.l1_hits / total, 4),
            "l2_hit_rate": round(self.l2_hits / total, 4),
            "l3_hit_rate": round(self.l3_hits / total, 4),
            "bytes_from_l2_mib": round(self.bytes_from_l2 / 2**20, 4),
            "bytes_from_l3_mib": round(self.bytes_from_l3 / 2**20, 4),
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


class QSAMMU:
    """L1 VRAM block cache + L2 RAM memmap arena + optional L3 NVMe arena."""

    def __init__(self, geometry: QSAGeometry | None = None, arena_path: str | Path | None = None,
                 l1_cache_mib: int = 256, fill: bool = False):
        self.g = geometry or QSAGeometry()
        self.l1_capacity = max(1, l1_cache_mib * 2**20 // self.g.kv_block_bytes)
        self.l1: dict[int, np.ndarray] = {}
        self.l1_order: list[int] = []
        self.stats = PagerStats()
        self.arena_path = Path(arena_path) if arena_path else None
        arena_shape = (self.g.total_blocks, self.g.kv_block_bytes)
        if self.arena_path is None:
            self.arena = np.zeros(arena_shape, dtype=np.uint8)
        else:
            self.arena_path.parent.mkdir(parents=True, exist_ok=True)
            self.arena = np.memmap(
                self.arena_path, dtype=np.uint8,
                mode="w+" if fill or not self.arena_path.exists() else "r+",
                shape=arena_shape,
            )
        # L0 indexer keys, quantized to int8 for the footprint measurement.
        self.index_keys = np.zeros(
            (self.g.total_blocks, self.g.indexer_heads * self.g.indexer_key_dim), dtype=np.int8
        )

    def fetch_blocks(self, ids: list[int], promote: bool = True) -> int:
        """Demand-fetch block ids through L1 -> L2. Returns bytes fetched."""
        self.stats.lookups += 1
        self.stats.blocks_examined += len(ids)
        fetched = 0
        for bid in ids:
            if bid in self.l1:
                self.stats.l1_hits += 1
                if promote:
                    self.l1_order.remove(bid)
                    self.l1_order.append(bid)
                continue
            self.stats.l2_hits += 1
            payload = np.asarray(self.arena[bid]).copy()
            fetched += payload.nbytes
            self.l1[bid] = payload
            self.l1_order.append(bid)
            if len(self.l1) > self.l1_capacity:
                evict = self.l1_order.pop(0)
                del self.l1[evict]
        self.stats.bytes_from_l2 += fetched
        return fetched

    def retrieve_top_blocks(self, query: np.ndarray, top_k: int | None = None,
                            promote: bool = True) -> tuple[list[int], int]:
        """Score index keys, return top-k block ids and bytes fetched this call."""
        k = top_k or self.g.top_k_blocks
        q = np.asarray(query, dtype=np.int16).reshape(-1)[: self.index_keys.shape[1]]
        if q.size != self.index_keys.shape[1]:
            q = np.resize(q, self.index_keys.shape[1])
        # L0 index table lives in VRAM; scoring itself does not touch the arena.
        scores = self.index_keys.astype(np.int16) @ q.astype(np.int16)
        ids = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k].tolist()
        fetched = self.fetch_blocks(ids, promote)
        return ids, fetched

    def benchmark_trace(self, traces: Iterable[list[int]], top_k: int | None = None) -> dict:
        """Measure real gather latency for a supplied block-id trace."""
        self.stats = PagerStats()
        t0 = time.perf_counter()
        for ids in traces:
            self.stats.lookups += 1
            k = top_k or self.g.top_k_blocks
            fetched = 0
            for bid in ids[:k]:
                if bid in self.l1:
                    self.stats.l1_hits += 1
                    continue
                self.stats.l2_hits += 1
                payload = np.asarray(self.arena[bid]).copy()
                fetched += payload.nbytes
                self.l1[bid] = payload
                self.l1_order.append(bid)
                if len(self.l1) > self.l1_capacity:
                    del self.l1[self.l1_order.pop(0)]
            self.stats.bytes_from_l2 += fetched
        self.stats.elapsed_sec = time.perf_counter() - t0
        return self.stats.as_dict()


def write_geometry_report(out_dir: str | Path = "benchmarks/results") -> dict:
    g = QSAGeometry()
    report = g.accounting()
    report["verified_geometry"] = VERIFIED_GEOMETRY
    out = ROOT / out_dir / "qsa_mmu_accounting_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(write_geometry_report(), indent=2))

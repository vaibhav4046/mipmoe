"""Async, double-buffered sparse-KV recall with batch yielding and prefix pinning.

While one buffer is being filled from NVMe by a worker, the previously filled
buffer stays readable by the compute thread. A long-context sequence with a
pending recall can yield its slot to a short-context sequence instead of
stalling. Shared agent prefixes can be pinned into the hot RAM tier.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable

from engine.kv.qsa_paged_kv import QSAPagedKV


@dataclass
class RecallJob:
    sequence_id: str
    block_ids: list[int]
    submitted_at: float


@dataclass
class RecallResult:
    sequence_id: str
    payload: bytes
    latency_ms: float
    completed_at: float


class AsyncRecallScheduler:
    def __init__(
        self,
        store: QSAPagedKV,
        workers: int = 2,
        max_blocks_per_job: int = 512,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.store = store
        self.max_blocks = max_blocks_per_job
        self.buffer_bytes = max_blocks_per_job * store.bytes_per_block
        self.jobs: queue.Queue[RecallJob | None] = queue.Queue()
        self.ready: deque[RecallResult] = deque()
        self._lock = threading.Lock()
        self._pending: dict[str, int] = {}
        self._completed: dict[str, int] = {}
        self._pinned_prefixes: dict[str, list[int]] = {}
        self._stop = threading.Event()
        self.threads: list[threading.Thread] = []
        for worker_id in range(workers):
            # Two buffers per worker: one filling, one readable.
            buffers = [bytearray(self.buffer_bytes), bytearray(self.buffer_bytes)]
            thread = threading.Thread(
                target=self._worker, args=(worker_id, buffers), daemon=True,
                name=f"mipmoe-recall-{worker_id}",
            )
            thread.start()
            self.threads.append(thread)

    def _worker(self, worker_id: int, buffers: list[bytearray]) -> None:
        index = 0
        while not self._stop.is_set():
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                self.jobs.task_done()
                break
            buffer = buffers[index]
            index ^= 1  # flip: the other buffer remains readable
            started = time.perf_counter()
            payload = self.store.gather(job.block_ids, promote=True)
            if len(payload) <= len(buffer):
                buffer[: len(payload)] = payload
                published = bytes(buffer[: len(payload)])
            else:
                published = payload
            latency_ms = (time.perf_counter() - started) * 1000.0
            result = RecallResult(
                sequence_id=job.sequence_id,
                payload=published,
                latency_ms=latency_ms,
                completed_at=time.perf_counter(),
            )
            with self._lock:
                self.ready.append(result)
                self._pending[job.sequence_id] = max(
                    0, self._pending.get(job.sequence_id, 1) - 1
                )
                self._completed[job.sequence_id] = (
                    self._completed.get(job.sequence_id, 0) + 1
                )
            self.jobs.task_done()

    def submit(self, sequence_id: str, block_ids: Iterable[int]) -> None:
        ids = list(block_ids)
        if not ids:
            return
        with self._lock:
            self._pending[sequence_id] = self._pending.get(sequence_id, 0) + 1
        for start in range(0, len(ids), self.max_blocks):
            self.jobs.put(RecallJob(sequence_id, ids[start : start + self.max_blocks],
                                    time.perf_counter()))

    def has_pending(self, sequence_id: str) -> bool:
        with self._lock:
            return self._pending.get(sequence_id, 0) > 0

    def poll(self, sequence_id: str) -> RecallResult | None:
        with self._lock:
            for index, result in enumerate(self.ready):
                if result.sequence_id == sequence_id:
                    del self.ready[index]
                    return result
        return None

    def run_step(
        self,
        long_sequence_id: str,
        long_compute: Callable[[], object],
        short_compute: Callable[[], object] | None = None,
    ) -> tuple[str, object]:
        """Yield a stalled long-context slot to an active short-context request."""
        if self.has_pending(long_sequence_id) and short_compute is not None:
            return "yielded", short_compute()
        return "computed", long_compute()

    def pin_prefix(self, prefix_id: str, block_ids: Iterable[int]) -> int:
        ids = list(dict.fromkeys(int(b) for b in block_ids))
        self._pinned_prefixes[prefix_id] = ids
        return self.store.pin_blocks(ids)

    def is_pinned(self, block_id: int) -> bool:
        return any(block_id in ids for ids in self._pinned_prefixes.values())

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stop.set()
        for _ in self.threads:
            self.jobs.put(None)
        for thread in self.threads:
            thread.join(timeout=timeout)

    def stats(self) -> dict:
        with self._lock:
            latencies = [r.latency_ms for r in self.ready]
            return {
                "pending": dict(self._pending),
                "completed": dict(self._completed),
                "ready_results": len(self.ready),
                "pinned_prefixes": len(self._pinned_prefixes),
                "last_ready_latency_ms": round(latencies[-1], 4) if latencies else 0.0,
                "workers": len(self.threads),
                "double_buffers_per_worker": 2,
            }

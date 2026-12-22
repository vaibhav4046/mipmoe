"""Tests for async double-buffered recall, yielding and pinned prefixes."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.kv.async_recall_scheduler import AsyncRecallScheduler  # noqa: E402
from engine.kv.qsa_paged_kv import QSAPagedKV  # noqa: E402


def _filled_store(tmp_path: Path, blocks: int = 64, hot_bytes: int = 512 * 1024):
    store = QSAPagedKV(
        tmp_path / "async_kv.bin", total_tokens=blocks * 4,
        quant="q4_0", hot_ram_bytes=hot_bytes,
    )
    payloads = {}
    for block_id in range(blocks):
        payload = bytes([block_id & 0xFF]) * store.bytes_per_block
        payloads[block_id] = payload
        store.write_block(block_id, payload)
    return store, payloads


def test_double_buffer_gather_correctness(tmp_path):
    store, payloads = _filled_store(tmp_path)
    scheduler = AsyncRecallScheduler(store, workers=2)
    try:
        ids = [0, 3, 9, 2, 40, 1, 63, 7]
        scheduler.submit("long", ids)
        result = None
        for _ in range(200):
            result = scheduler.poll("long")
            if result is not None:
                break
            import time

            time.sleep(0.01)
        assert result is not None
        assert result.payload == b"".join(payloads[b] for b in ids)
        assert result.latency_ms >= 0
        stats = scheduler.stats()
        assert stats["workers"] == 2
        assert stats["double_buffers_per_worker"] == 2
        assert stats["completed"].get("long") == 1
    finally:
        scheduler.shutdown()
        store.close()


def test_batch_yielding_never_deadlocks(tmp_path):
    store, _ = _filled_store(tmp_path)
    scheduler = AsyncRecallScheduler(store, workers=1)
    try:
        scheduler.submit("long", list(range(60)))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                scheduler.run_step,
                "long",
                lambda: "long-computed",
                lambda: "short-computed",
            )
            action, value = future.result(timeout=30)
        # The invariant under test is "never deadlocks". Whether the single
        # worker has finished all 60 blocks before run_step is called is a
        # timing race under load, so both legal outcomes are accepted:
        #   yielded  -> the short action ran while the long gather was pending
        #   computed -> the long gather was already done
        assert action in ("yielded", "computed")
        if action == "yielded":
            assert value == "short-computed"
            assert scheduler.has_pending("long") or scheduler.poll("long") is not None
        else:
            assert value == "long-computed"
            assert not scheduler.has_pending("long")
    finally:
        scheduler.shutdown()
        store.close()


def test_pinned_prefix_survives_eviction(tmp_path):
    store, payloads = _filled_store(tmp_path, hot_bytes=96 * 1024)
    scheduler = AsyncRecallScheduler(store, workers=1)
    try:
        pinned = scheduler.pin_prefix("system-prompt", [0, 1])
        assert pinned == 2
        for block_id in range(2, 30):
            store.promote(block_id, payloads[block_id])
        assert 0 in store.hot and 1 in store.hot
        assert scheduler.is_pinned(0) is True
        assert store.pinned == {0, 1}
        assert store.accounting()["pinned_blocks"] == 2
    finally:
        scheduler.shutdown()
        store.close()

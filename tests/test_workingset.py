"""The working-set trim must shrink a live process without disturbing its data."""
import os
import struct
import subprocess
import sys

import psutil
import pytest

from apex_harness.daemon import workingset
from apex_harness.daemon.workingset import cpu_expert_ranges, read_cpu_experts, settle_experts, trim_working_set

CHILD = ("import sys; b = bytearray(b'x') * (64 << 20); print('ready', flush=True); sys.stdin.readline(); "
         "print(b.count(b'x') == 64 << 20, flush=True)")


@pytest.mark.skipif(os.name != "nt", reason="EmptyWorkingSet is a Windows call")
def test_trim_shrinks_the_working_set_and_keeps_the_data():
    proc = subprocess.Popen([sys.executable, "-c", CHILD], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "ready"
        # On a venv the launcher spawns the real interpreter, so measure whichever process holds the buffer.
        tree = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]
        holder = max(tree, key=lambda p: p.memory_info().rss)
        before = holder.memory_info().rss
        assert trim_working_set(holder.pid) is True
        assert holder.memory_info().rss < before / 2
        out, _ = proc.communicate("\n", timeout=30)
        assert out.strip() == "True"
    finally:
        proc.kill()


def test_trim_reports_failure_for_a_missing_process():
    assert trim_working_set(0x7FFFFFF0) is False


def _gguf(path, tensors):
    """A GGUF v3 file with no metadata: each (name, payload) is padded to the 32-byte alignment."""
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()  # noqa: E731
    head, data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0), b""
    for name, payload in tensors:
        head += text(name) + struct.pack("<IQIQ", 1, len(payload), 0, len(data))
        data += payload.ljust(-(-len(payload) // 32) * 32, b"\0")
    path.write_bytes(head.ljust(-(-len(head) // 32) * 32, b"\0") + data)


def test_only_the_experts_of_the_cpu_layers_are_read_from_every_shard(tmp_path):
    _gguf(tmp_path / "m-00001-of-00002.gguf", [
        ("token_embd.weight", b"t" * 64), ("blk.0.ffn_up_exps.weight", b"a" * 64), ("blk.0.attn_q.weight", b"q" * 32),
        ("blk.2.ffn_up_exps.weight", b"g" * 32)])
    _gguf(tmp_path / "m-00002-of-00002.gguf", [("blk.1.ffn_down_shexp.weight", b"s" * 32), ("blk.1.ffn_down_exps.weight", b"b" * 96)])
    _gguf(tmp_path / "other-00001-of-00002.gguf", [("blk.0.ffn_up_exps.weight", b"x" * 32)])
    _gguf(tmp_path / "e-00001-of-00001.gguf", [])
    assert cpu_expert_ranges(tmp_path / "e-00001-of-00001.gguf", 2) == []
    model = tmp_path / "m-00001-of-00002.gguf"
    contents = [path.read_bytes()[offset:offset + size] for path, offset, size in cpu_expert_ranges(model, 2)]
    assert contents == [b"a" * 64, b"b" * 96]
    assert read_cpu_experts(model, 2) == 160 and read_cpu_experts(model, 0) == 0


def test_settle_reads_only_after_a_successful_trim(monkeypatch, tmp_path):
    monkeypatch.setattr(workingset, "read_cpu_experts", lambda model, layers: 7)
    monkeypatch.setattr(workingset, "trim_working_set", lambda pid: pid == 1)
    assert settle_experts(1, tmp_path, 2) == 7 and settle_experts(2, tmp_path, 2) == 0

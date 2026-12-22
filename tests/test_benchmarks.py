"""Unit tests for benchmark parsers and trace-replay invariants."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmarks.moe_cache_sweep as sweep  # noqa: E402
import benchmarks.trace_replay as replay  # noqa: E402
import benchmarks.diagnose_bottleneck as diagnose  # noqa: E402
from scripts.launch import build_llama_command  # noqa: E402
from server.hardware_probe import probe_hardware  # noqa: E402


SAMPLE_LOG = """
llama_context: n_ctx = 16384
eval time = 20000.00 ms / 900 tokens ( 22.22 tokens per second, n_decoded=900 )
llama_moe_cache: hits = 812, misses = 88, misses on CPU = 31, hit rate = 90.22%, MiB uploaded = 412.75
"""


def test_parse_llama_moe_cache_log():
    parsed = sweep.parse_llama_moe_cache_log(SAMPLE_LOG)
    live = sweep.parse_llama_moe_cache_log(
        "llama_moe_cache: ubatch <= 8: hits = 6284, misses = 6419 "
        "(2915 on the CPU), hit rate = 49.47%, uploaded = 3052.72 MiB\n"
        "llama_moe_cache: ubatch  > 8: hits = 101, misses = 1412 "
        "(704 on the CPU), hit rate = 6.68%, uploaded = 604.62 MiB\n"
    )
    assert live == {
        "hits": 6284,
        "misses": 6419,
        "misses_on_cpu": 2915,
        "hit_rate_pct": 49.47,
        "mib_uploaded": 3052.72,
        "large_batch_hit_rate_pct": 6.68,
    }
    assert parsed == {
        "hits": 812,
        "misses": 88,
        "misses_on_cpu": 31,
        "hit_rate_pct": 90.22,
        "mib_uploaded": 412.75,
    }
    assert sweep.parse_llama_moe_cache_log("no cache summary here") is None


def test_parse_decode_tok_per_s():
    assert sweep.parse_decode_tok_per_s(SAMPLE_LOG) == 22.22
    assert sweep.parse_decode_tok_per_s("nothing") is None


def test_sweep_command_shape():
    args = argparse.Namespace(
        model="D:/models/qwen4.gguf",
        moe_cache_mib=2048,
        cpu_share=0.75,
        ctx=16384,
        threads=8,
        port=8082,
    )
    cmd = sweep.build_server_command(args)
    assert cmd[0] == "llama-server"
    assert "-lv" in cmd and cmd[cmd.index("-lv") + 1] == "4"
    assert "--moe-cache-mib" in cmd and cmd[cmd.index("--moe-cache-mib") + 1] == "2048"
    assert "--moe-cache-cpu-share" in cmd
    assert cmd[cmd.index("--moe-cache-cpu-share") + 1] == "0.75"
    assert "D:/models/qwen4.gguf" in cmd


def test_trace_generation_invariants():
    trace = replay.generate_trace(steps=20, seed=7)
    assert len(trace) == 20
    for step in trace:
        assert len(step) == replay.LAYERS
        for routed in step:
            assert len(routed) == replay.TOP_K
            assert abs(sum(g for _, g in routed) - 1.0) < 1e-6
            assert len({eid for eid, _ in routed}) == replay.TOP_K


def test_trace_replay_result_invariants():
    trace = replay.generate_trace(steps=30, seed=7)
    lut = replay.make_residual_lut(seed=7)
    result = replay.replay("mrs", 64, trace, lut)
    for key in (
        "hit_rate_pct", "avg_effective_bits_per_param",
        "active_bytes_saved_vs_uniform_4bit_pct", "pcie_bytes_avoided_gb",
    ):
        assert key in result
    assert 0.0 <= result["hit_rate_pct"] <= 100.0
    assert 2.0 <= result["avg_effective_bits_per_param"] <= 4.0
    assert 0.0 <= result["active_bytes_saved_vs_uniform_4bit_pct"] <= 50.0
    assert result["pcie_bytes_avoided_gb"] >= 0.0


def test_diagnose_timing_regex_distinguishes_prefill_from_decode():
    log = (
        "prompt eval time = 78673.37 ms / 528 tokens ( 149.00 ms per token, 6.71 tokens per second)\n"
        "eval time = 12201.51 ms / 128 tokens ( 96.07 ms per token, 10.41 tokens per second)\n"
        "load_tensors: offloaded 42/42 layers to GPU\n"
    )
    prompt = diagnose.PROMPT_TOK_s_RE.search(log)
    decode = diagnose.EVAL_TOK_s_RE.search(log)
    assert prompt and float(prompt.group(2)) == 6.71
    assert decode and float(decode.group(2)) == 10.41
    assert diagnose.OFFLOAD_RE.search(log).group(1) == "42"


def test_launcher_applies_measured_microbatch_win(tmp_path):
    args = argparse.Namespace(
        model=None, ctx=None, ctx_mode="interactive", port=8080, backend_port=8081,
        slot_dir=str(tmp_path), cpu_only=False,
    )
    cmd = build_llama_command(args, probe_hardware())
    assert "-b" in cmd and cmd[cmd.index("-b") + 1] == "2048"
    assert "-ub" in cmd and cmd[cmd.index("-ub") + 1] == "1024"


def test_diagnose_matrix_has_required_configs():
    names = {config["name"] for config in diagnose.CONFIGS}
    assert {
        "a_baseline_uncached", "b_cache1024_cpu95", "c_no_cuda_graphs",
        "d_large_microbatch", "e_ngl99", "e_ngl0",
    } <= names
    graphs = next(c for c in diagnose.CONFIGS if c["name"] == "c_no_cuda_graphs")
    assert graphs["env"]["GGML_CUDA_DISABLE_GRAPHS"] == "1"


def test_saved_trace_json_matches_schema():
    path = ROOT / "benchmarks" / "results" / "trace_replay_latest.json"
    if not path.exists():
        return  # generated by `python benchmarks/trace_replay.py`
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source"].startswith("synthetic seeded trace replay")
    assert payload["geometry"]["top_k"] == 8
    assert len(payload["results"]) == 24  # 2 scenarios x 3 policies x 4 capacities
    assert {row["scenario"] for row in payload["results"]} == {"baseline", "heavy"}

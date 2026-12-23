"""Speed and recall when the context window is really full, not only allocated.

The prompt is text from this repository (docs, then source code) cut to the requested token count, with three facts hidden
at 10%, 50% and 90% of its length. The model must return all three and then write a paragraph, which gives the decode speed
at that depth. The engine is started with the resident-full command, another window size and number of CPU expert layers.

    uv run --no-project --with httpx --with psutil python benchmarks/bench_filled_context.py --ctx 32768 --cpu-layers 26 --fill 30000
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from bench_cold_start import PORT, URL, gpu_mib, wait_healthy  # noqa: E402
from apex_harness import cli  # noqa: E402
from apex_harness.backends import LlamaBackend  # noqa: E402
from apex_harness.daemon import profiles  # noqa: E402
from apex_harness.daemon.workingset import settle_experts  # noqa: E402
from apex_harness.tokenomics.system import shared_gpu_spill_mib  # noqa: E402

OUT = ROOT / "benchmarks/results/filled_context.json"
FACTS = {0.1: ("harbour", "7319"), 0.5: ("orchard", "2864"), 0.9: ("lighthouse", "5507")}
MAX_TOKENS = 1500      # the model may reason before it answers
QUESTION = ("\n\nThree lines in the text above give a storage code: for the harbour, the orchard and the lighthouse. First write the "
            "three codes, one per line, as `name: code`. Then explain in about 120 words what the text says about memory bandwidth.")


def corpus() -> str:
    files = sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "apex_harness").rglob("*.py")) + sorted((ROOT / "meta_harness").glob("*.py"))
    # past about 250K tokens: more of this repository, then the llama.cpp sources that engine/patches applies to
    files += sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "benchmarks").glob("*.py")) + sorted((ROOT / "engine").rglob("*.cpp"))
    files += sorted((ROOT / "tools/llama_src/src").rglob("*.cpp")) + sorted((ROOT / "tools/llama_src/common").rglob("*.cpp")) + sorted((ROOT / "tools/llama_src/ggml/src").rglob("*.cpp"))
    return "\n\n".join(p.read_text("utf-8", errors="replace") for p in files if not p.name.startswith(("CV_", "UK_")))


def filled_prompt(tokens: int) -> str:
    ids = httpx.post(URL + "/tokenize", json={"content": corpus()[:tokens * 8]}, timeout=300).json()["tokens"]
    if len(ids) < tokens:
        raise ValueError(f"the corpus has {len(ids)} tokens, fewer than {tokens}")
    cuts = [0, *(int(tokens * d) for d in FACTS), tokens]
    parts = [httpx.post(URL + "/detokenize", json={"tokens": ids[a:b]}, timeout=300).json()["content"] for a, b in zip(cuts, cuts[1:], strict=False)]
    notes = [f"\n\nThe storage code of the {name} is {code}.\n\n" for name, code in FACTS.values()]
    return "".join(p + n for p, n in zip(parts, [*notes, ""], strict=True)) + QUESTION


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--cpu-layers", type=int, required=True)
    ap.add_argument("--fill", type=int, nargs="+", required=True, help="prompt sizes in tokens")
    ap.add_argument("--kv-tier", type=int, default=0, metavar="MIB", help="keep KV in host RAM: this many MiB raw, the rest quantized (0 = KV in VRAM)")
    ap.add_argument("--mode", default="resident-full", choices=sorted(profiles.MODES), help="serve preset that gives the model and the engine flags")
    ap.add_argument("--no-think", action="store_true", help="switch the model's reasoning off")
    ap.add_argument("--marked", action="store_true", help="put the text between <document> tags, so the model can tell it from the question")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="more llama-server flags (last)")
    a = ap.parse_args()
    prof = profiles.get(a.mode)
    model = ROOT / prof.model if prof.model else cli.DEFAULT_MODEL
    opts = {**cli._profile_opts(prof), "resident_cpu_moe_layers": a.cpu_layers}
    cmd = LlamaBackend().serve_command(str(model), a.ctx, PORT, slots=1, **opts)
    env = {**cmd.full_env(), **({"MIPMOE_KV_TIER": "1", "MIPMOE_KV_ACTIVE_MIB": str(a.kv_tier)} if a.kv_tier else {})}
    doc = json.loads(a.out.read_text("utf-8")) if a.out.exists() else {"rows": []}
    swap = psutil.swap_memory().used
    with (ROOT / ".apex_work/filled_context.log").open("w") as log:
        proc = subprocess.Popen([*cmd, *(["-nkvo"] if a.kv_tier else []), *a.extra], env=env, stdout=log, stderr=log)
        try:
            wait_healthy(proc)
            settle_experts(proc.pid, Path(model), a.cpu_layers)
            for fill in a.fill:
                prompt, t0 = filled_prompt(fill), time.perf_counter()
                if a.marked:
                    prompt = f"<document>\n{prompt.removesuffix(QUESTION)}\n</document>{QUESTION}"
                r = httpx.post(URL + "/v1/chat/completions", timeout=36000, json={
                    "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS, "temperature": 0, "cache_prompt": False,
                    **({"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {})})
                r.raise_for_status()
                choice, t = r.json()["choices"][0], r.json()["timings"]
                answer, thought = choice["message"].get("content") or "", choice["message"].get("reasoning_content") or ""
                row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "model": Path(model).name, "mode": a.mode, "flags": a.extra, "thinking": not a.no_think, "marked": a.marked, "metric": "single_stream",
                       "ctx": a.ctx, "cpu_expert_layers": a.cpu_layers, "kv_tier_mib": a.kv_tier, "prompt_tokens": t["prompt_n"], "found": sum(code in answer for _, code in FACTS.values()),
                       "of": len(FACTS), "prompt_tok_s": round(t["prompt_per_second"], 1), "decode_tok_s": round(t["predicted_per_second"], 1),
                       "decode_tokens": t["predicted_n"], "drafted_tokens": t.get("draft_n", 0), "wall_s": round(time.perf_counter() - t0, 1),
                       "vram_mib": gpu_mib(), "shared_gpu_mib": shared_gpu_spill_mib(), "free_ram_gib": round(psutil.virtual_memory().available / 2**30, 2),
                       "pagefile_delta_mib": round((psutil.swap_memory().used - swap) / 2**20), "finish_reason": choice["finish_reason"], "reasoning_chars": len(thought), "answer": answer[:1500]}
                doc["rows"].append(row)
                a.out.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
                print({k: v for k, v in row.items() if k not in ("answer", "model", "at", "flags")}, "|", answer[:160].replace("\n", " / ").encode("ascii", "replace").decode(), flush=True)
        finally:
            if proc.poll() is not None:
                print(f"the engine exited with code {proc.returncode:#x}", file=sys.stderr)
            proc.kill()
            proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())

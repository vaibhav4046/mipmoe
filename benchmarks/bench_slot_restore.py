"""Read a long text once, save the engine's state to disk, restart the engine, load the state and ask a second question.

`second_read_tokens` shows what had to be read again: near zero means that the saved state was used.

    uv run --no-project --with httpx --with psutil python -u benchmarks/bench_slot_restore.py --mode fast --ctx 32768 --cpu-layers 26 --fill 30000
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import bench_filled_context as window  # noqa: E402
from apex_harness import cli  # noqa: E402
from apex_harness.backends import LlamaBackend  # noqa: E402
from apex_harness.context_pager.slots import SlotError, restore_slot, save_slot  # noqa: E402
from apex_harness.daemon import profiles  # noqa: E402

OUT = ROOT / "benchmarks/results/slot_restore.json"
SECOND = "\n\nWhat is the storage code of the orchard? Reply with the code only."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fast", choices=sorted(profiles.MODES))
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--cpu-layers", type=int, required=True)
    ap.add_argument("--fill", type=int, default=30000)
    ap.add_argument("--kv-tier", type=int, default=0, metavar="MIB")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    prof = profiles.get(a.mode)
    model = ROOT / prof.model if prof.model else cli.DEFAULT_MODEL
    cmd = LlamaBackend().serve_command(str(model), a.ctx, window.PORT, slots=1, **{**cli._profile_opts(prof), "resident_cpu_moe_layers": a.cpu_layers})
    env = {**cmd.full_env(), **({"MIPMOE_KV_TIER": "1", "MIPMOE_KV_ACTIVE_MIB": str(a.kv_tier)} if a.kv_tier else {})}
    folder = ROOT / ".apex_work/slots"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{a.mode}-{a.fill}.bin"
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "model": Path(model).name, "mode": a.mode, "ctx": a.ctx, "cpu_expert_layers": a.cpu_layers, "kv_tier_mib": a.kv_tier, "fill": a.fill}

    def engine():
        proc = subprocess.Popen([*cmd, *(["-nkvo"] if a.kv_tier else []), "--slot-save-path", str(folder)], env=env, stdout=log, stderr=log)
        window.wait_healthy(proc)
        window.settle_experts(proc.pid, Path(model), a.cpu_layers)
        return proc

    def ask(text: str) -> tuple[str, dict, float]:
        t0 = time.perf_counter()
        r = httpx.post(window.URL + "/v1/chat/completions", timeout=36000, json={"messages": [{"role": "user", "content": text}], "max_tokens": window.MAX_TOKENS, "temperature": 0,
                                                                               "id_slot": 0, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        d = r.json()
        return d["choices"][0]["message"].get("content") or "", d["timings"], round(time.perf_counter() - t0, 1)

    with (ROOT / ".apex_work/slot_restore.log").open("w") as log:
        proc = engine()
        try:
            document = f"<document>\n{window.filled_prompt(a.fill).removesuffix(window.QUESTION)}\n</document>"
            text, t, row["first_s"] = ask(document + window.QUESTION)
            row |= {"first_read_tokens": t["prompt_n"], "found": sum(code in text for _, code in window.FACTS.values())}
            t0 = time.perf_counter()
            save_slot(window.URL, 0, name)
            row |= {"save_s": round(time.perf_counter() - t0, 1), "file_mib": round((folder / name).stat().st_size / 2**20, 1)}
            proc.kill()
            proc.wait()
            proc = engine()
            t0 = time.perf_counter()
            restore_slot(window.URL, 0, name)
            row["restore_s"] = round(time.perf_counter() - t0, 1)
            text, t, row["second_s"] = ask(document + SECOND)
            row |= {"second_read_tokens": t["prompt_n"], "second_right": "2864" in text}
        except (SlotError, httpx.HTTPError, OSError) as error:
            row["error"] = f"{type(error).__name__}: {error}"[:300]
        finally:
            proc.kill()
            proc.wait()
    doc = json.loads(a.out.read_text("utf-8")) if a.out.exists() else {"rows": []}
    doc["rows"].append(row)
    a.out.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
    print(row, "SLOTDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

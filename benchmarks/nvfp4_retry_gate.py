"""Item 9 gate: the nvfp4 expert-pool retry needs >= 8 GiB of free host RAM at the moment of the attempt.

Records the gate result; it never launches the engine itself. Two earlier attempts failed at 7603 and
7984 MiB free (ASTRA_BUILD_LEDGER.json P0_root_cause_profile.nvfp4_pool_attempt). Retry command when eligible:
  python benchmarks/polystrata_fast_coding_matrix.py   (then PolyStrata `--kv nvfp4`, 1M, --batch 4)
Writes benchmarks/results/nvfp4_retry_gate.json.
"""
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apex_harness.daemon import nvfp4_retry_gate, read_sample  # noqa: E402

out = ROOT / "benchmarks" / "results" / "nvfp4_retry_gate.json"
gate = nvfp4_retry_gate(read_sample())
gate["generated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
gate["retried"] = False
gate["note"] = ("host-RAM-gated: not retried" if gate["status"] == "host_ram_gated"
                else "eligible; a retry is a separate, manual 1M run")
out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
print(json.dumps(gate))

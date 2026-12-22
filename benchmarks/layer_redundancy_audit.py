"""Layer redundancy audit for the local Qwen4-35B-A3B MoE GGUF.

Measures, per transformer layer and per prompt class (coding, chat,
retrieval), two related quantities on the residual stream:

  cosine_consecutive(L) = mean over tokens of cos(x_L, x_{L+1})
  block_influence(L)    = 1 - cosine_consecutive(L)

where x_L is the residual stream entering layer L (= the output of layer
L-1). Block influence of block L is therefore 1 - cos(input, output) of
that block. Both numbers come from the same captured pair; they are reported
separately because the study references each by name.

Capture path: the llama.cpp fork in tools/llama_src exposes layer-input
embeddings through the C API:

  llama_set_embeddings_layer_inp(ctx, lid, true)
  llama_get_embeddings_layer_inp(ctx, lid)

No installed CLI surfaces those calls, so this script builds a tiny helper
(benchmarks/layer_capture.cpp) with MSVC on first use and runs it once per
prompt against the GGUF, read-only.

If the helper cannot be built or the model is missing, the script writes a
JSON with status "not_measured", an explicit reason, and what it tried.
It never invents numbers.

Usage:
  python benchmarks/layer_redundancy_audit.py
  python benchmarks/layer_redundancy_audit.py --capture-bin path/to/layer_capture.exe
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REL = "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
CAPTURE_SRC = ROOT / "benchmarks" / "layer_capture.cpp"
LLAMA_SRC = ROOT / "tools" / "llama_src"
LLAMA_DIR = LLAMA_SRC / "build" / "bin"   # the fork build that exports the layer-input API (tools/llama is a stock release)
OUT = ROOT / "benchmarks" / "results" / "w2_layer_redundancy.json"

PROMPTS = {
    "coding": [
        "Write a Python function that returns the longest palindromic "
        "substring of a string, and explain its time complexity.",
        "Debug this function: def add(items): total = 0; for i in items: "
        "total += i; return total. It fails when items is empty.",
        "Refactor this C++ loop to use std::transform and a lambda: "
        "for (size_t i = 0; i < v.size(); ++i) { out[i] = v[i] * 2 + 1; }",
        "Write a SQL query that returns the top five customers by total order "
        "value in 2024, joining the customers and orders tables.",
    ],
    "chat": [
        "Hey! I just moved to a new city and I am looking for a good coffee "
        "shop nearby. Any tips for finding one?",
        "Can you explain what makes a good friend? I am having a rough week "
        "and could use some perspective.",
        "What is a nice way to spend a rainy Sunday afternoon if I do not "
        "feel like leaving the house?",
        "I am planning a birthday dinner for my sister who loves Italian "
        "food. What should I think about when choosing a restaurant?",
    ],
    "retrieval": [
        "Passage: The Eiffel Tower is 330 metres tall and was completed in "
        "1889 in Paris, France. Question: When was the Eiffel Tower "
        "completed and how tall is it?",
        "Document: Invoice 4471 from Acme Corp, dated March 3 2025, totals "
        "1284.50 USD for 12 server racks. Query: What is the invoice total "
        "and who is the vendor?",
        "Context: The meeting moved from Tuesday to Thursday at 14:30 in room "
        "B12, and Priya will present the Q3 roadmap. Question: Who presents "
        "and in which room is the meeting?",
        "Record: Patient ID 88213, visit on 2025-06-18, blood pressure 128/82, "
        "prescribed lisinopril 10 mg once daily. Question: What dose was "
        "prescribed and when was the visit?",
    ],
}

MIDDLE_BAND = (10, 29)  # inclusive; the middle half of a 40-layer stack


def find_vcvars() -> Path | None:
    pf86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = pf86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.run(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath"],
                capture_output=True, text=True, timeout=60)
            for line in out.stdout.splitlines():
                cand = Path(line.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return cand
        except (OSError, subprocess.SubprocessError):
            pass
    # fallback: scan the standard BuildTools install location
    for base in (pf86 / "Microsoft Visual Studio", Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio"):
        if base.is_dir():
            for cand in base.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"):
                return cand
    return None


def build_capture(build_dir: Path) -> tuple[Path | None, str]:
    """Compile layer_capture.cpp. Returns (exe, detail); exe is None on failure."""
    vcvars = find_vcvars()
    if vcvars is None:
        return None, "MSVC vcvars64.bat not found"
    exe = build_dir / "layer_capture.exe"
    include = [f"/I {LLAMA_SRC / 'include'}", f"/I {LLAMA_SRC / 'ggml' / 'include'}"]
    link = [f"/LIBPATH:{LLAMA_SRC / 'build' / 'src'}", "llama.lib",
            f"/LIBPATH:{LLAMA_SRC / 'build' / 'ggml' / 'src'}", "ggml.lib", "ggml-base.lib"]
    bat = build_dir / "build_capture.bat"
    bat.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" >nul 2>&1\r\n'
        f'cd /d "{build_dir}"\r\n'
        f'cl /nologo /O2 /std:c++17 /EHsc /MD {" ".join(include)} "{CAPTURE_SRC}" '
        f'/link {" ".join(link)} /OUT:"{exe}"\r\n',
        encoding="ascii",
    )
    try:
        r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"build invocation failed: {type(e).__name__}"
    if exe.exists():
        return exe, "built with MSVC"
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:] or [f"exit code {r.returncode}"]
    return None, "compile failed: " + " | ".join(tail)


def run_capture(exe: Path, model: Path, prompt: str, out_bin: Path, timeout: int) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PATH"] = str(LLAMA_DIR) + os.pathsep + env.get("PATH", "")
    cmd = [str(exe), "-m", str(model), "-p", prompt, "-o", str(out_bin),
           "-ngl", "0", "-c", "512", "-t", "8", "-b", "128"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(LLAMA_DIR), env=env)
    except subprocess.TimeoutExpired:
        return False, f"capture timed out after {timeout}s"
    except OSError as e:
        return False, f"capture failed to start: {type(e).__name__}"
    if not out_bin.exists():
        tail = (r.stderr or r.stdout).strip().splitlines()[-2:]
        return False, "no capture written: " + " | ".join(tail)
    return True, "ok"


def read_capture(path: Path):
    """Parse LRS1 binary. Returns (n_layer, n_embd, n_tokens, {lid: array})."""
    import numpy as np
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"LRS1":
        raise ValueError("bad capture magic")
    n_tap, n_embd, n_tok, n_layer = struct.unpack("<4i", raw[4:20])
    off = 20
    layers = {}
    for _ in range(n_tap):
        (lid,) = struct.unpack("<i", raw[off:off + 4])
        off += 4
        n = n_embd * n_tok
        vec = np.frombuffer(raw, dtype="<f4", count=n, offset=off)
        off += n * 4
        layers[lid] = vec.reshape(n_tok, n_embd).astype("float64")
    return n_layer, n_embd, n_tok, layers


def cosine_per_token(a, b) -> float:
    import numpy as np
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / den
    c = c[np.isfinite(c)]
    return float(c.mean()) if c.size else float("nan")


def not_measured(reason: str, tried: list[str]) -> dict:
    return {
        "status": "not_measured",
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "reason": reason,
        "tried": tried,
        "model": MODEL_REL,
        "prompt_classes": list(PROMPTS),
        "per_layer": None,
        "middle_layers_ranked": None,
        "note": "No numbers are reported rather than inventing them.",
    }


def write_json(doc: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / MODEL_REL))
    ap.add_argument("--capture-bin", default=None, help="prebuilt layer_capture executable")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per capture run")
    ap.add_argument("--keep-bin", action="store_true", help="keep raw capture binaries")
    args = ap.parse_args()

    model = Path(args.model)
    t0 = time.time()
    tried: list[str] = []
    if not model.exists():
        write_json(not_measured(f"model not found at {MODEL_REL}", tried))
        print(f"not_measured: model not found at {MODEL_REL}")
        return 0
    if not CAPTURE_SRC.exists():
        write_json(not_measured("capture helper source missing", tried))
        print("not_measured: capture helper source missing")
        return 0

    work = Path(tempfile.mkdtemp(prefix="mipmoe_depth_flux_"))
    try:
        exe = Path(args.capture_bin) if args.capture_bin else None
        build_detail = "prebuilt"
        if exe is not None and not exe.exists():
            tried.append(f"requested capture binary does not exist: {exe.name}")
            exe = None
        if exe is None:
            tried.append("build benchmarks/layer_capture.cpp with MSVC")
            exe, build_detail = build_capture(work)
        if exe is None:
            write_json(not_measured(build_detail, tried))
            print(f"not_measured: {build_detail}")
            return 0

        per_class: dict[str, dict] = {}
        per_prompt_cos: dict[str, list[list[float | None]]] = {}
        meta = {"n_layer": None, "n_embd": None, "prompt_tokens": {}}
        failures: list[str] = []

        for klass, prompts in PROMPTS.items():
            cos_runs: list[list[float | None]] = []
            for pi, prompt in enumerate(prompts):
                out_bin = work / f"{klass}_{pi}.bin"
                ok, detail = run_capture(exe, model, prompt, out_bin, args.timeout)
                if not ok:
                    failures.append(f"{klass}[{pi}]: {detail}")
                    continue
                n_layer, n_embd, n_tok, layers = read_capture(out_bin)
                meta["n_layer"] = n_layer
                meta["n_embd"] = n_embd
                meta["prompt_tokens"][f"{klass}[{pi}]"] = n_tok
                row: list[float | None] = []
                for lid in range(n_layer):
                    if lid + 1 in layers and lid in layers:
                        row.append(cosine_per_token(layers[lid], layers[lid + 1]))
                    else:
                        row.append(None)
                cos_runs.append(row)
                if not args.keep_bin:
                    out_bin.unlink(missing_ok=True)

            if not cos_runs:
                per_class[klass] = {"status": "not_measured", "reason": "all captures failed"}
                continue
            n_layer = len(cos_runs[0])
            mean_row: list[float | None] = []
            for lid in range(n_layer):
                vals = [r[lid] for r in cos_runs if lid < len(r) and r[lid] is not None]
                mean_row.append(sum(vals) / len(vals) if vals else None)
            per_class[klass] = {
                "status": "measured",
                "n_prompts": len(cos_runs),
                "per_layer": {
                    str(lid): {
                        "cosine_consecutive": None if c is None else round(c, 6),
                        "block_influence": None if c is None else round(1.0 - c, 6),
                    }
                    for lid, c in enumerate(mean_row)
                },
            }
            per_prompt_cos[klass] = [[None if c is None else round(c, 6) for c in r] for r in cos_runs]

        if failures and all(v.get("status") != "measured" for v in per_class.values()):
            write_json(not_measured("all capture runs failed: " + "; ".join(failures[:3]), tried))
            print("not_measured: all capture runs failed")
            return 0

        n_layer = meta["n_layer"] or 0
        lo, hi = MIDDLE_BAND
        ranked = []
        for lid in range(lo, min(hi + 1, n_layer)):
            bis = {}
            for klass, doc in per_class.items():
                if doc.get("status") != "measured":
                    continue
                cell = doc["per_layer"].get(str(lid))
                if cell and cell["block_influence"] is not None:
                    bis[klass] = cell["block_influence"]
            if bis:
                ranked.append({
                    "layer": lid,
                    "mean_block_influence": round(sum(bis.values()) / len(bis), 6),
                    "per_class_block_influence": bis,
                })
        ranked.sort(key=lambda r: r["mean_block_influence"])

        doc = {
            "status": "measured",
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "method": (
                "Per-layer residual-stream taps via llama_set_embeddings_layer_inp / "
                "llama_get_embeddings_layer_inp in the local llama.cpp fork, captured by "
                "benchmarks/layer_capture.cpp. cosine_consecutive(L) = mean over prompt "
                "tokens of cos(x_L, x_L+1); block_influence(L) = 1 - cosine_consecutive(L)."
            ),
            "model": {
                "path": MODEL_REL,
                "architecture": "qwen4exp",
                "n_layer": meta["n_layer"],
                "n_embd": meta["n_embd"],
            },
            "capture": {
                "helper": CAPTURE_SRC.relative_to(ROOT).as_posix(),
                "helper_build": build_detail,
                "n_gpu_layers": 0,
                "ctx": 512,
                "threads": 8,
                "prompt_tokens": meta["prompt_tokens"],
            },
            "prompt_classes": per_class,
            "per_prompt_cosine": per_prompt_cos,
            "middle_band": {"start": lo, "end": min(hi, n_layer - 1)},
            "middle_layers_ranked": ranked,
            "failures": failures,
            "caveats": [
                "Block influence and consecutive-layer cosine are the same pair of vectors: "
                "the residual output of block L is the input of block L+1.",
                "The last layer has no block_influence entry: the post-stack residual is not "
                "exposed by the layer-input API.",
                "One decode per prompt, no sampling loop; values are for prefill activations.",
                "Mean over tokens within a prompt, then mean over prompts within a class.",
            ],
            "elapsed_s": round(time.time() - t0, 1),
        }
        write_json(doc)

        print(f"measured: {meta['n_layer']} layers, n_embd={meta['n_embd']}")
        print("layer  coding_BI  chat_BI  retrieval_BI")
        for r in ranked:
            pc = r["per_class_block_influence"]
            print(f"{r['layer']:5d}  {pc.get('coding', float('nan')):9.4f}  "
                  f"{pc.get('chat', float('nan')):7.4f}  {pc.get('retrieval', float('nan')):12.4f}")
        print(f"wrote {OUT.relative_to(ROOT).as_posix()}")
        return 0
    finally:
        if not args.keep_bin:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"kept intermediates in {work}")


if __name__ == "__main__":
    sys.exit(main())

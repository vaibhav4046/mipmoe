"""One-off live probe: graceful CTRL_C shutdown so llama_moe_cache: is emitted."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
LOG = ROOT / "tools" / "models" / "graceful.log"


def main() -> int:
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    with LOG.open("wb") as log:
        proc = subprocess.Popen(
            [
                str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", "8084",
                "-c", "2048", "-t", "8", "-lv", "5", "--cpu-moe",
                "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.5",
            ],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            for _ in range(180):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8084/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(1)
            payload = json.dumps({
                "model": "local",
                "messages": [{"role": "user", "content": "Say OK"}],
                "max_tokens": 32,
                "temperature": 0,
            }).encode()
            request = urllib.request.Request(
                "http://127.0.0.1:8084/v1/chat/completions",
                data=payload, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                print(response.read().decode()[:300])
        finally:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()

    text = LOG.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if "moe_cache" in line.lower()]
    print("--- moe_cache lines ---")
    for line in lines[-10:]:
        print(line)
    return 0 if lines else 1


if __name__ == "__main__":
    sys.exit(main())

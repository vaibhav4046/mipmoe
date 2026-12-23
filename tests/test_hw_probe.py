"""Trap Test 0 and smoke test for profiler/hw_probe.py."""
import json

from profiler.hw_probe import compute_safe_budgets, main, probe_hardware


def test_trap_synthetic_pressure_reserves_vram_headroom():
    b6 = compute_safe_budgets(6144.0, 6144.0, 15.71, 12.0)
    assert b6["safe_vram_mib"] == 5120.0
    assert b6["safe_vram_mib"] <= 6144.0 - 1024.0
    assert b6["safe_ram_gib"] <= 15.71 - 2.2

    b4 = compute_safe_budgets(4096.0, 4096.0, 8.0, 6.0)
    assert b4["safe_vram_mib"] == 3072.0

    # Synthetic heavy VRAM pressure: free drops below total - 1024
    pressured = compute_safe_budgets(6144.0, 1500.0, 15.71, 1.0)
    assert pressured["safe_vram_mib"] == 1500.0
    assert pressured["safe_vram_mib"] <= 6144.0 - 1024.0

    # No-GPU host fallback
    no_gpu = compute_safe_budgets(None, None, 16.0, 10.0)
    assert no_gpu["safe_vram_mib"] == 0.0


def test_live_probe_writes_valid_json(tmp_path):
    out_file = tmp_path / "hardware_profile.json"
    rc = main(["--out", str(out_file), "--work-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    for key in ("cpu", "gpu", "ram", "disk", "budgets"):
        assert key in data
    assert data["budgets"]["reserved_vram_mib"] >= 1024.0
    assert data["budgets"]["reserved_ram_gib"] >= 2.2
    assert data["disk"]["free_gib"] > 0

    direct = probe_hardware(work_dir=tmp_path)
    assert direct["ram"]["total_gib"] > 0

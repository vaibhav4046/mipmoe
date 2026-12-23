"""`apex doctor --deep` pre-flight: sysmem fallback, VRAM overhead, free host RAM, nvfp4 retry gate."""
import sys

import pytest

from apex_harness import cli, daemon
from apex_harness.daemon import preflight, profiles
from apex_harness.daemon.probes import GpuProcess, GpuSample, RamSample, Sample


def sample(avail_mib=12000.0, used=300.0, other=0.0, top=(), total=6144.0):
    return Sample(ram=RamSample(16092.0, avail_mib, 1000.0, 16092.0),
                  gpu=GpuSample(vram_used_mib=used, vram_total_mib=total),
                  shared_gpu_mib=100.0, other_vram_mib=other, other_vram_top=top)


def by_name(checks):
    return {c.name: c for c in checks}


def test_sysmem_fallback_warns_until_the_user_confirms():
    assert preflight.check_sysmem_fallback({}).status == "WARN"
    assert "Prefer No Sysmem Fallback" in preflight.check_sysmem_fallback({}).detail
    assert preflight.check_sysmem_fallback({preflight.SYSMEM_CONFIRMED_ENV: "1"}).status == "PASS"


def test_clean_desktop_passes_vram_overhead():
    assert preflight.check_vram_overhead(sample(other=50.0), None).status == "PASS"


def test_other_process_vram_warns_and_names_the_holder():
    top = (GpuProcess(42, "luid", 900.0, 0.0, "chrome.exe"),)
    check = preflight.check_vram_overhead(sample(other=900.0, top=top), None)
    assert check.status == "WARN" and "chrome.exe" in check.detail


def test_vram_headroom_under_the_profile_budget_warns():
    check = preflight.check_vram_overhead(sample(other=3000.0), profiles.get("4gb-vram"))
    assert check.status == "WARN" and "3584" in check.detail


def test_vram_probe_unavailable_degrades_to_warn():
    blind = Sample(ram=RamSample(16092.0, 9000.0, 0.0, 0.0), gpu=GpuSample())
    check = preflight.check_vram_overhead(blind, None)
    assert check.status == "WARN" and "unavailable" in check.detail


@pytest.mark.parametrize("avail_gib,nvfp4,fast", [(6.0, "WARN", "WARN"), (9.0, "PASS", "WARN"), (12.0, "PASS", "PASS")])
def test_free_ram_floors(avail_gib, nvfp4, fast):
    checks = by_name(preflight.check_free_ram(sample(avail_mib=avail_gib * 1024), None))
    assert checks["free-ram-nvfp4"].status == nvfp4
    assert checks["free-ram-fast-coding"].status == fast


def test_missing_ram_probe_is_a_warn():
    assert preflight.check_free_ram(Sample(), None)[0].status == "WARN"


def test_nvfp4_retry_is_host_ram_gated_below_8_gib():
    assert preflight.nvfp4_retry_gate(sample(avail_mib=7984.0))["status"] == "host_ram_gated"
    assert preflight.nvfp4_retry_gate(sample(avail_mib=8192.0))["status"] == "eligible"
    assert preflight.nvfp4_retry_gate(Sample())["status"] == "unknown"


def test_deep_preflight_survives_a_raising_probe():
    def boom():
        raise OSError("no powershell")

    checks = preflight.deep_preflight(probe=boom, env={})
    assert {c.status for c in checks} == {"WARN"}
    assert any("unavailable" in c.detail for c in checks)


def test_deep_preflight_never_fails():
    checks = preflight.deep_preflight(profiles.get("6gb-vram"), sample=sample(avail_mib=2000.0), env={})
    assert {c.status for c in checks} <= {"PASS", "WARN"}
    assert {"sysmem-fallback", "vram-overhead", "free-ram-nvfp4", "free-ram-fast-coding", "nvfp4-retry"} <= set(by_name(checks))


def test_run_preflight_prints_and_returns_checks(monkeypatch, capsys):
    monkeypatch.setattr(daemon, "deep_preflight", lambda profile=None: preflight.deep_preflight(profile, sample=sample(2000.0), env={}))
    checks = cli.run_preflight("4gb-vram")
    out = capsys.readouterr().out
    assert "-- preflight (4gb-vram) --" in out and "WARN free-ram-nvfp4" in out and checks


@pytest.mark.skipif(sys.platform != "win32" or not cli.DEFAULT_MODEL.is_file(),
                    reason="release gate runs on the target Windows host with the local GGUF")
def test_doctor_deep_exits_zero_even_with_warnings(monkeypatch):
    monkeypatch.setattr(daemon, "deep_preflight", lambda profile=None: preflight.deep_preflight(profile, sample=sample(2000.0), env={}))
    assert cli.main(["doctor", "--deep"]) == 0

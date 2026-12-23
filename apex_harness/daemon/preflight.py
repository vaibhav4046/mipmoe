"""`apex doctor --deep` pre-flight: host conditions that decide whether a profile can run.

Every check returns PASS or WARN, never a failure, and a probe that cannot be read becomes a WARN that says
so (the doctor must still exit 0 on a host where a probe is missing). Pure given a Sample and an env mapping.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from apex_harness.daemon.policy import DEFAULT_OTHER_VRAM_WARN_MIB, GIB
from apex_harness.daemon.probes import Sample, read_sample
from apex_harness.daemon.profiles import Profile

PASS, WARN = "PASS", "WARN"
NVFP4_MIN_FREE_GIB = 8.0
FAST_CODING_RECOMMENDED_FREE_GIB = 11.5
IDLE_DESKTOP_VRAM_WARN_MIB = 600.0      # dedicated VRAM in use with no engine of ours running
SYSMEM_CONFIRMED_ENV = "APEX_SYSMEM_FALLBACK_CONFIRMED"
SYSMEM_STEPS = ("NVIDIA Control Panel > Manage 3D settings > Program Settings: add strata-poly.exe, "
                "llama-server.exe and python.exe, set 'CUDA - Sysmem Fallback Policy' to "
                "'Prefer No Sysmem Fallback'; then export APEX_SYSMEM_FALLBACK_CONFIRMED=1.")


@dataclass(frozen=True)
class Check:
    status: str
    name: str
    detail: str

    def line(self) -> str:
        return f"{self.status} {self.name}: {self.detail}"


def check_sysmem_fallback(env: Mapping[str, str]) -> Check:
    if env.get(SYSMEM_CONFIRMED_ENV, "").strip() == "1":
        return Check(PASS, "sysmem-fallback", f"user confirmed 'Prefer No Sysmem Fallback' ({SYSMEM_CONFIRMED_ENV}=1)")
    return Check(WARN, "sysmem-fallback", "cannot be read from outside the NVIDIA driver profile database, so it is "
                 "unverified; without it a full card spills into shared GPU memory (host RAM). " + SYSMEM_STEPS)


def check_vram_overhead(sample: Sample, profile: Profile | None) -> Check:
    total, used, other = sample.gpu.vram_total_mib, sample.gpu.vram_used_mib, sample.other_vram_mib
    if total is None or used is None:
        return Check(WARN, "vram-overhead", "nvidia-smi probe unavailable; desktop/other-process VRAM not checked")
    held = other if other is not None else used
    source = "other processes" if other is not None else "all processes (per-process counters unavailable)"
    holders = ", ".join(f"{p.name or 'pid ' + str(p.pid)} {p.dedicated_mib:.0f} MiB" for p in sample.other_vram_top)
    cap = profile.vram_cap_mib if profile else None
    headroom = total - held
    problems = []
    if other is not None and other > DEFAULT_OTHER_VRAM_WARN_MIB:
        problems.append(f"{other:.0f} MiB held by other processes ({holders or 'not listed'})")
    if other is None and used > IDLE_DESKTOP_VRAM_WARN_MIB:
        problems.append(f"{used:.0f} MiB in use before launch (an engine of ours may be running)")
    if cap is not None and headroom < cap:
        problems.append(f"{headroom:.0f} MiB free of {total:.0f} is under the profile budget {cap} MiB")
    if problems:
        return Check(WARN, "vram-overhead", "; ".join(problems) + f" [{source}]")
    return Check(PASS, "vram-overhead", f"{held:.0f} MiB held by {source}; {headroom:.0f} MiB of {total:.0f} MiB free")


def check_free_ram(sample: Sample, profile: Profile | None) -> list[Check]:
    if sample.ram is None:
        return [Check(WARN, "free-ram", "RAM probe unavailable (psutil missing)")]
    free_gib = sample.ram.available_mib / GIB
    need = profile.min_free_ram_gib if profile else NVFP4_MIN_FREE_GIB
    rec = profile.recommended_free_ram_gib if profile else FAST_CODING_RECOMMENDED_FREE_GIB
    return [
        Check(PASS if free_gib >= NVFP4_MIN_FREE_GIB else WARN, "free-ram-nvfp4",
              f"{free_gib:.1f} GiB available, nvfp4 expert pool needs >= {NVFP4_MIN_FREE_GIB:g} GiB"),
        Check(PASS if free_gib >= rec else WARN, "free-ram-fast-coding",
              f"{free_gib:.1f} GiB available, >= {rec:g} GiB recommended (>= {need:g} GiB required) for fast coding"),
    ]


def nvfp4_retry_gate(sample: Sample) -> dict:
    """Item 9: retry the nvfp4 expert pool only with >= 8 GiB free at this moment; otherwise it is host-RAM-gated."""
    if sample.ram is None:
        return {"status": "unknown", "reason": "RAM probe unavailable"}
    free_gib = sample.ram.available_mib / GIB
    status = "eligible" if free_gib >= NVFP4_MIN_FREE_GIB else "host_ram_gated"
    return {"status": status, "free_ram_gib": round(free_gib, 2), "required_gib": NVFP4_MIN_FREE_GIB}


def deep_preflight(profile: Profile | None = None, *, sample: Sample | None = None,
                   env: Mapping[str, str] | None = None,
                   probe: Callable[[], Sample] = read_sample) -> list[Check]:
    """All pre-flight checks. A raising probe degrades to a WARN instead of an exception."""
    if sample is None:
        try:
            sample = probe()
        except Exception as exc:  # noqa: BLE001 - a probe must never take the doctor down
            return [Check(WARN, "preflight", f"probes unavailable ({type(exc).__name__}: {exc})"),
                    check_sysmem_fallback(os.environ if env is None else env)]
    checks = [check_sysmem_fallback(os.environ if env is None else env),
              check_vram_overhead(sample, profile), *check_free_ram(sample, profile)]
    gate = nvfp4_retry_gate(sample)
    checks.append(Check(PASS if gate["status"] == "eligible" else WARN, "nvfp4-retry",
                        gate["status"] + (f" ({gate['free_ram_gib']} GiB free, needs {gate['required_gib']:g})"
                                          if "free_ram_gib" in gate else f": {gate['reason']}")))
    return checks

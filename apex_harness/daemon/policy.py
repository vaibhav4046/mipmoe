"""Pure decision logic of the daemon: samples in, findings and one action out.

Nothing here touches the OS, so it runs under test with hand-made samples.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from apex_harness.daemon.probes import Sample

GIB = 1024.0
REFERENCE_RAM_GIB = 16          # the host the 4 GiB floor was stated for
REFERENCE_KEEP_GIB = 4
MIN_KEEP_GIB = 2
MAX_KEEP_GIB = 8
DEFAULT_TEMP_LIMIT_C = 82.0
DEFAULT_OTHER_VRAM_WARN_MIB = 400.0
DEFAULT_SHARED_SPILL_MIB = 256.0      # growth of NVIDIA shared memory since backend start
DEFAULT_PAGEFILE_GROWTH_MIB = 1024.0  # growth of pagefile use since backend start

# findings that call for an action; other_vram only warns
RAM_LOW, GPU_HOT, SHARED_SPILL, PAGEFILE_GROWTH, OTHER_VRAM = (
    "ram_low", "gpu_hot", "shared_spill", "pagefile_growth", "other_vram")
MEMORY_PRESSURE = frozenset({RAM_LOW, SHARED_SPILL, PAGEFILE_GROWTH})

# actions, least destructive first
OK, WARN, SHRINK, LOWER_SLOTS, PAUSE, RESTART, RESUME = (
    "ok", "warn", "shrink_caches", "lower_slots", "pause_admission", "restart", "resume")

IGPU_STEPS = (
    "Settings > System > Display > Graphics: add the browser (chrome.exe, msedge.exe, "
    "firefox.exe), open Options, choose 'Power saving' (the integrated GPU), Save, and "
    "restart the browser.",
    "NVIDIA Control Panel > Manage 3D settings > Program Settings: select the same "
    "program and set 'Preferred graphics processor' to 'Integrated graphics'.",
    "The desktop compositor (dwm.exe) draws on the GPU that drives the display: use the "
    "laptop panel or a port wired to the integrated GPU, and on a laptop with a display "
    "switch choose 'Optimus' / hybrid mode rather than 'NVIDIA GPU only' (NVIDIA Control "
    "Panel > Manage Display Mode, or the vendor's utility), then sign out and in.",
    "If a browser must stay on the NVIDIA GPU, turn off its hardware acceleration "
    "(chrome://settings/system > 'Use graphics acceleration when available').",
)


def ram_keep_mib(total_ram_mib: float) -> float:
    """RAM to keep available: 4 GiB on a 16 GB host, in proportion elsewhere, 2 to 8 GiB."""
    scaled = round(total_ram_mib / GIB * REFERENCE_KEEP_GIB / REFERENCE_RAM_GIB)
    return GIB * min(MAX_KEEP_GIB, max(MIN_KEEP_GIB, scaled))


@dataclass(frozen=True)
class Policy:
    ram_keep_mib: float = REFERENCE_KEEP_GIB * GIB
    temp_limit_c: float = DEFAULT_TEMP_LIMIT_C
    other_vram_warn_mib: float = DEFAULT_OTHER_VRAM_WARN_MIB
    shared_spill_mib: float = DEFAULT_SHARED_SPILL_MIB
    pagefile_growth_mib: float = DEFAULT_PAGEFILE_GROWTH_MIB

    @classmethod
    def for_host(cls, total_ram_mib: float | None, **overrides: float) -> Policy:
        keep = ram_keep_mib(total_ram_mib) if total_ram_mib else REFERENCE_KEEP_GIB * GIB
        return cls(**{"ram_keep_mib": keep, **overrides})


@dataclass(frozen=True)
class Finding:
    code: str
    message: str
    steps: tuple[str, ...] = ()


def _growth(now: float | None, start: float | None) -> float | None:
    return None if now is None or start is None else now - start


def evaluate(sample: Sample, baseline: Sample | None, policy: Policy) -> tuple[Finding, ...]:
    """Everything the sample breaches. A value that was not measured breaches nothing."""
    found: list[Finding] = []
    ram, base_ram = sample.ram, baseline.ram if baseline else None
    if ram is not None and ram.available_mib < policy.ram_keep_mib:
        found.append(Finding(RAM_LOW, f"{ram.available_mib:.0f} MiB of RAM available, under "
                                      f"the {policy.ram_keep_mib:.0f} MiB floor"))
    temp = sample.gpu.temperature_c
    if temp is not None and temp > policy.temp_limit_c:
        found.append(Finding(GPU_HOT, f"GPU at {temp:.0f} C, over the "
                                      f"{policy.temp_limit_c:.0f} C limit"))
    spill = _growth(sample.shared_gpu_mib, baseline.shared_gpu_mib if baseline else None)
    if spill is not None and spill > policy.shared_spill_mib:
        found.append(Finding(SHARED_SPILL, f"shared GPU memory grew {spill:.0f} MiB since the "
                                           "backend started: VRAM is spilling into RAM"))
    paged = _growth(ram.pagefile_used_mib if ram else None,
                    base_ram.pagefile_used_mib if base_ram else None)
    if paged is not None and paged > policy.pagefile_growth_mib:
        found.append(Finding(PAGEFILE_GROWTH, f"pagefile use grew {paged:.0f} MiB since the "
                                              "backend started"))
    other = sample.other_vram_mib
    if other is not None and other > policy.other_vram_warn_mib:
        holders = ", ".join(f"{p.name or 'pid ' + str(p.pid)} {p.dedicated_mib:.0f} MiB"
                            for p in sample.other_vram_top)
        found.append(Finding(OTHER_VRAM, f"other processes hold {other:.0f} MiB of dedicated "
                                         f"VRAM ({holders or 'holders not listed'})", IGPU_STEPS))
    return tuple(found)


def admission(sample: Sample, baseline: Sample | None, policy: Policy) -> tuple[bool, str]:
    """Whether new work may be dispatched now: the RAM floor and the pagefile rule."""
    blocking = [f for f in evaluate(sample, baseline, policy) if f.code in (RAM_LOW, PAGEFILE_GROWTH)]
    return (not blocking, "; ".join(f.message for f in blocking) or "within limits")


@dataclass(frozen=True)
class LadderState:
    """Where the daemon stands on the action ladder."""

    shrunk: bool = False
    slots: int = 1
    paused: bool = False
    restarted: bool = False


def next_action(findings: tuple[Finding, ...], state: LadderState, *, can_shrink: bool,
                full_slots: int, min_slots: int = 1,
                can_restart: bool = True) -> tuple[str, LadderState]:
    """The least destructive step not yet taken, and the state after it.

    Memory pressure: shrink idle caches, then drop one slot at a time, then pause
    admission, then restart. Heat: lower slots, then pause (a restart cools nothing
    and shrinking a cache does not either). When the pressure is gone: one resume.
    """
    codes = {f.code for f in findings}
    memory, hot = bool(codes & MEMORY_PRESSURE), GPU_HOT in codes
    if not memory and not hot:
        if state.shrunk or state.paused or state.restarted or state.slots < full_slots:
            return RESUME, LadderState(slots=full_slots)
        return (WARN if codes else OK), state
    if memory and can_shrink and not state.shrunk:
        return SHRINK, replace(state, shrunk=True)
    if state.slots > min_slots:
        return LOWER_SLOTS, replace(state, slots=state.slots - 1)
    if not state.paused:
        return PAUSE, replace(state, paused=True)
    if memory and can_restart and not state.restarted:
        return RESTART, replace(state, paused=True, restarted=True)
    return WARN, state

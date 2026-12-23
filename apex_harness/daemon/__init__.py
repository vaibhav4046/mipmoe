"""apex_harness.daemon - the 24/7 supervisor for constrained hardware.

probes.py reads the OS, policy.py decides (pure), supervisor.py keeps the engine
process alive, governor.py ties them together, sampling.py holds request defaults.
"""
from apex_harness.daemon.actions import shrink_idle_slots
from apex_harness.daemon.governor import Decision, Governor
from apex_harness.daemon.policy import (
    IGPU_STEPS,
    Finding,
    LadderState,
    Policy,
    admission,
    evaluate,
    next_action,
    ram_keep_mib,
)
from apex_harness.daemon.preflight import Check, deep_preflight, nvfp4_retry_gate
from apex_harness.daemon.probes import GpuProcess, GpuSample, RamSample, Sample, read_sample
from apex_harness.daemon.profiles import MODES, PROFILES, Profile
from apex_harness.daemon.sampling import (
    apply_sampling_defaults,
    is_low_bit,
    low_bit_sampling_defaults,
)
from apex_harness.daemon.supervisor import BackendSupervisor

__all__ = [
    "IGPU_STEPS",
    "MODES",
    "PROFILES",
    "BackendSupervisor",
    "Check",
    "Decision",
    "Finding",
    "Governor",
    "GpuProcess",
    "GpuSample",
    "LadderState",
    "Policy",
    "Profile",
    "RamSample",
    "Sample",
    "admission",
    "apply_sampling_defaults",
    "deep_preflight",
    "evaluate",
    "is_low_bit",
    "low_bit_sampling_defaults",
    "next_action",
    "nvfp4_retry_gate",
    "ram_keep_mib",
    "read_sample",
    "shrink_idle_slots",
]

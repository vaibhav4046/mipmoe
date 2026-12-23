"""Backend adapters for the Apex harness."""
from apex_harness.backends.base import (
    Backend,
    BackendUnavailable,
    Capabilities,
    LaunchCommand,
)
from apex_harness.backends.betelgeuse_backend import BetelgeuseBackend
from apex_harness.backends.deimos_backend import DeimosBackend
from apex_harness.backends.llama_backend import LlamaBackend
from apex_harness.backends.magnitude_backend import MagnitudeBackend
from apex_harness.backends.mantissa_backend import MantissaBackend
from apex_harness.backends.pithos_backend import PithosBackend
from apex_harness.backends.polystrata_backend import PolyStrataBackend
from apex_harness.backends.strata_backend import StrataBackend
from apex_harness.backends.vllm_backend import VllmBackend

__all__ = [
    "Backend", "BackendUnavailable", "BetelgeuseBackend", "Capabilities", "DeimosBackend",
    "LaunchCommand", "LlamaBackend", "MagnitudeBackend", "MantissaBackend", "PithosBackend",
    "PolyStrataBackend", "StrataBackend", "VllmBackend", "all_backends", "detect_backends",
]


def detect_backends() -> list[Backend]:
    """The seven local-engine backends with their availability, in preference order."""
    return [
        LlamaBackend(), MantissaBackend(), PolyStrataBackend(), StrataBackend(),
        BetelgeuseBackend(), MagnitudeBackend(), PithosBackend(),
    ]


def all_backends() -> list[Backend]:
    """detect_backends() plus the engines that are detection-and-hint only."""
    return [*detect_backends(), DeimosBackend(), VllmBackend()]

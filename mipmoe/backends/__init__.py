"""Backend adapters for the MipMoE harness."""
from mipmoe.backends.base import (
    Backend,
    BackendUnavailable,
    Capabilities,
    LaunchCommand,
)
from mipmoe.backends.betelgeuse_backend import BetelgeuseBackend
from mipmoe.backends.deimos_backend import DeimosBackend
from mipmoe.backends.llama_backend import LlamaBackend
from mipmoe.backends.magnitude_backend import MagnitudeBackend
from mipmoe.backends.mantissa_backend import MantissaBackend
from mipmoe.backends.pithos_backend import PithosBackend
from mipmoe.backends.polystrata_backend import PolyStrataBackend
from mipmoe.backends.strata_backend import StrataBackend
from mipmoe.backends.vllm_backend import VllmBackend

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

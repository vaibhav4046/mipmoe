"""Backend adapter tests: command construction only.

No test starts a real server or writes a file; launch commands are just built
and inspected, and availability is pinned with monkeypatch where it matters.
"""
import pytest

from apex_harness.backends import (
    Backend,
    BetelgeuseBackend,
    LlamaBackend,
    MagnitudeBackend,
    MantissaBackend,
    PithosBackend,
    PolyStrataBackend,
    StrataBackend,
    detect_backends,
)
from apex_harness.backends.base import BackendUnavailable  # noqa: F401  (public interface)

ALL_NAMES = [
    "llama", "mantissa", "polystrata", "strata", "betelgeuse", "magnitude", "pithos"
]


def _ready(monkeypatch, backend):
    """Mark a backend available without needing its binary on this machine."""
    monkeypatch.setattr(backend, "available", lambda: True)
    if backend.binary is None:
        backend.binary = "mock-engine.exe"
    return backend


def test_detect_backends_lists_all():
    names = [b.name for b in detect_backends()]
    assert names == ALL_NAMES
    assert all(isinstance(b, Backend) for b in detect_backends())


def test_detect_backends_order_is_stable():
    # two calls must agree; the order is the harness preference order
    first = [b.name for b in detect_backends()]
    second = [b.name for b in detect_backends()]
    assert first == second == ALL_NAMES
    assert len(set(first)) == 7


@pytest.mark.skipif(not LlamaBackend().available(), reason="llama-server is not installed")
def test_installed_llama_backend_builds_a_command():
    b = LlamaBackend()
    cmd = b.launch_command("model.gguf", 1048576, 8088)
    assert "1048576" in cmd
    assert "model.gguf" in cmd


@pytest.mark.parametrize("ctx", [4096, 131072])
def test_llama_launch_command_passes_ctx(monkeypatch, ctx):
    b = _ready(monkeypatch, LlamaBackend())
    cmd = b.launch_command("model.gguf", ctx, 8088)
    assert "-c" in cmd
    assert cmd[cmd.index("-c") + 1] == str(ctx)


def test_polystrata_launch_command_flags(monkeypatch):
    b = _ready(monkeypatch, PolyStrataBackend())
    cmd = b.launch_command("model.gguf", 4096, 8088)
    assert cmd[cmd.index("--max-context") + 1] == "4096"
    assert cmd[cmd.index("--kv") + 1] == "q4_0"
    assert "--serve" in cmd
    # the engine has no port/ctx flags; the HTTP wrapper owns the port
    assert "--port" not in cmd
    assert "--ctx" not in cmd


def test_unavailable_backend_refuses_to_launch(monkeypatch):
    # force unavailability so the check does not depend on installed binaries
    for b in detect_backends():
        monkeypatch.setattr(b, "available", lambda: False)
        with pytest.raises(FileNotFoundError) as exc:
            b.launch_command("model.gguf", 4096, 8088)
        # the hint must say exactly what to install
        assert b.install_hint() in str(exc.value)


def test_install_hints_name_their_sources():
    assert "github.com/Rccrd12/mantissa" in MantissaBackend().install_hint()
    assert "tools" in PolyStrataBackend().install_hint()
    assert "github.com/Niko1221/Strata" in StrataBackend().install_hint()
    assert "github.com/Betelgeuse-AI/Betelgeuse" in BetelgeuseBackend().install_hint()
    assert "github.com/magnitudedev/magnitude" in MagnitudeBackend().install_hint()
    assert "github.com/benmaster82/Pithos" in PithosBackend().install_hint()

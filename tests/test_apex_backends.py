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


@pytest.mark.parametrize(("free", "asked", "cram"), [(9000, None, "1024"), (2000, None, "0"), (2000, "2048", "2048"), (9000, "0", "0")])
def test_the_ram_prompt_cache_is_bounded_and_needs_free_ram(monkeypatch, tmp_path, free, asked, cram):
    from apex_harness.backends import llama_backend

    monkeypatch.setattr(llama_backend, "_ram_free_mib", lambda: free)
    monkeypatch.delenv("APEX_CACHE_RAM_MIB", raising=False)
    if asked is not None:
        monkeypatch.setenv("APEX_CACHE_RAM_MIB", asked)
    b = _ready(monkeypatch, LlamaBackend())
    drafter = tmp_path / "mtp.gguf"
    drafter.write_bytes(b"x")
    paths = ({}, {"resident_cpu_moe_layers": 26}, {"draft_type": "draft-mtp", "drafter": str(drafter)})
    for opts in paths:
        cmd = b.launch_command("model.gguf", 32768, 8088, **opts)
        assert cmd.count("-cram") == 1 and cmd[cmd.index("-cram") + 1] == cram
        # one saved state holds its checkpoints: with the default of 32 it would pass the limit and be skipped
        assert ("--ctx-checkpoints" in cmd) == (cram != "0")


def test_a_wrong_cache_size_is_refused(monkeypatch):
    monkeypatch.setenv("APEX_CACHE_RAM_MIB", "lots")
    with pytest.raises(ValueError, match="APEX_CACHE_RAM_MIB"):
        _ready(monkeypatch, LlamaBackend()).launch_command("model.gguf", 4096, 8088)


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

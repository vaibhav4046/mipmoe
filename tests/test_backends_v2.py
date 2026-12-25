"""Backend adapter v2 tests: capabilities, real launch commands, health, auto selection.

No engine is started. Where an engine binary is installed, its own --help is read to
check that every flag the adapter emits is one the binary documents.
"""
import json
import re
import subprocess
from pathlib import Path

import httpx
import pytest

from apex_harness.backends import (
    BetelgeuseBackend,
    Capabilities,
    DeimosBackend,
    LaunchCommand,
    LlamaBackend,
    MagnitudeBackend,
    MantissaBackend,
    PithosBackend,
    PolyStrataBackend,
    StrataBackend,
    VllmBackend,
    all_backends,
    detect_backends,
    select,
)
from apex_harness.backends.base import Backend, find_binary

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen4-35B-A3B-UD-IQ2_XXS.gguf"


def ready(monkeypatch, backend, binary="mock-engine.exe"):
    monkeypatch.setattr(backend, "available", lambda: True)
    backend.binary = binary
    return backend


def flags(argv):
    return [a for a in argv if re.fullmatch(r"--?[A-Za-z][\w-]*", str(a))]


def run_config(tmp_path, model_flag, name="run.json", ctx="65536"):
    path = tmp_path / name
    path.write_text(json.dumps({
        "exe": "elsewhere/engine.exe", "tokenizer": "tok.json", "model_name": "m",
        "args": [model_flag, f"some/dir/{MODEL}", "--max-context", ctx, "--kv", "int8", "--serve"],
        "env": {"KEEP": "1"},
    }), encoding="utf-8")
    return path


def wrapped(monkeypatch, tmp_path, cls):
    """A wrapped backend whose server script and config folder live in tmp_path."""
    script = tmp_path / "server.py"
    script.write_text("", encoding="utf-8")
    monkeypatch.setattr(cls, "server_script", script)
    monkeypatch.setattr(cls, "config_dir", tmp_path / "configs")
    monkeypatch.delenv(cls.config_env, raising=False)
    return ready(monkeypatch, cls())


# -- the set of backends -----------------------------------------------------------------

def test_all_backends_adds_deimos_and_vllm_after_the_seven():
    seven = [b.name for b in detect_backends()]
    assert seven == ["llama", "mantissa", "polystrata", "strata", "betelgeuse", "magnitude", "pithos"]
    assert [b.name for b in all_backends()] == [*seven, "deimos", "vllm"]


@pytest.mark.parametrize("backend", all_backends(), ids=lambda b: b.name)
def test_every_backend_declares_the_interface(backend):
    caps = backend.capabilities
    assert isinstance(caps, Capabilities)
    assert isinstance(caps.openai_http, bool)
    assert caps.max_parallel is None or caps.max_parallel >= 1
    assert isinstance(caps.kv_quant, tuple)
    hint = backend.install_hint()
    assert hint.startswith(backend.name + ":") and "\n" not in hint      # one command line
    found = backend.detect()
    assert found is None or Path(found).is_file()
    assert backend.available() is (found is not None)
    if not backend.available():
        assert backend.http_ready() is False


@pytest.mark.parametrize("backend", all_backends(), ids=lambda b: b.name)
def test_an_engine_that_is_not_installed_raises_with_its_hint(monkeypatch, backend):
    monkeypatch.setattr(backend, "available", lambda: False)
    with pytest.raises(FileNotFoundError) as caught:
        backend.launch_command(MODEL, 4096, 8088)
    assert backend.install_hint() in str(caught.value)


def test_launch_command_is_a_list_with_env_and_notes():
    cmd = LaunchCommand(["engine", "--x", "1"], env={"A": "1"}, notes=("n",))
    assert cmd == ["engine", "--x", "1"] and cmd.index("--x") == 1
    assert cmd.env == {"A": "1"} and cmd.notes == ("n",)
    assert cmd.full_env({"PATH": "p", "A": "0"}) == {"PATH": "p", "A": "1"}
    assert LaunchCommand(["engine"]).env == {}


def test_find_binary_prefers_the_env_override_then_candidates(monkeypatch, tmp_path):
    override, candidate = tmp_path / "o.exe", tmp_path / "c.exe"
    override.write_text("")
    candidate.write_text("")
    monkeypatch.setenv("APEX_TEST_BIN", str(override))
    assert find_binary([str(candidate)], [], env_var="APEX_TEST_BIN") == str(override)
    monkeypatch.setenv("APEX_TEST_BIN", str(tmp_path / "missing.exe"))
    assert find_binary([str(candidate)], [], env_var="APEX_TEST_BIN") == str(candidate)
    assert find_binary([], ["no-such-engine-binary-xyz"]) is None


# -- engines whose command is real --------------------------------------------------------

LLAMA_FLAGS = {"-m", "--host", "--port", "-c", "-t", "--cache-type-k", "--cache-type-v",
               "--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share", "-b", "-ub",
               "--flash-attn", "-np", "-nkvo", "-cram", "--ctx-checkpoints"}
POLY_ENGINE_FLAGS = {"--model", "--max-context", "--kv", "--batch", "--serve"}
POLY_SERVER_FLAGS = {"--engine", "--config", "--host", "--port", "--parallel"}
PITHOS_FLAGS = {"-m", "--server", "--host", "--port", "-c"}
STRATA_FLAGS = {"--model-path", "--context", "--kv", "--parallel", "--mtp", "--port", "--yes", "--no-tui"}
STRATA_SERVE_FLAGS = {"--profile", "--host", "--port", "--parallel"}


def test_llama_command_serves_the_model_on_the_port(monkeypatch):
    backend = ready(monkeypatch, LlamaBackend())
    cmd = backend.launch_command(MODEL, 65536, 8090, kv="q8_0", slots=3, threads=6)
    assert backend.launch_real and backend.http_ready()
    assert cmd[0] == "mock-engine.exe" and cmd[cmd.index("-m") + 1] == MODEL
    assert cmd[cmd.index("--port") + 1] == "8090" and cmd[cmd.index("-c") + 1] == "65536"
    assert cmd[cmd.index("--cache-type-k") + 1] == cmd[cmd.index("--cache-type-v") + 1] == "q8_0"
    assert cmd[cmd.index("-np") + 1] == "3" and cmd[cmd.index("-t") + 1] == "6"
    assert set(flags(cmd)) <= LLAMA_FLAGS
    assert backend.capabilities.slot_erase_api and backend.capabilities.health_path == "/health"
    with pytest.raises(ValueError, match="cache-type-k"):
        backend.launch_command(MODEL, 4096, 8088, kv="q3_0")


def test_polystrata_low_ram_profile_as_the_engine_spells_it(monkeypatch):
    backend = ready(monkeypatch, PolyStrataBackend())
    cmd = backend.launch_command(MODEL, 131072, 8088)
    assert cmd == ["mock-engine.exe", "--model", MODEL, "--max-context", "131072",
                   "--kv", "q4_0", "--serve"]
    assert cmd.env == {"STRATA_RAM_KEEP_GIB": "4"}
    assert any("no port" in note for note in cmd.notes)
    # told-of spellings that strata-poly --help does not have
    for absent in ("--kv-grow", "--ram-keep-gib", "--parallel", "--port", "--no-draft"):
        assert absent not in cmd
    batched = backend.launch_command(MODEL, 4096, 8088, slots=4, kv="int8", ram_keep_gib=3)
    assert batched[batched.index("--batch") + 1] == "4" and batched[batched.index("--kv") + 1] == "int8"
    assert batched.env == {"STRATA_RAM_KEEP_GIB": "3"}
    assert set(flags(batched)) <= POLY_ENGINE_FLAGS
    assert backend.capabilities.max_parallel == 16 and "q4_0" in backend.capabilities.kv_quant
    with pytest.raises(ValueError, match="at most 16"):
        backend.launch_command(MODEL, 4096, 8088, slots=17)
    with pytest.raises(ValueError, match="--kv accepts"):
        backend.launch_command(MODEL, 4096, 8088, kv="q2_0")


def test_polystrata_http_command_wraps_its_own_server_with_a_run_config(monkeypatch, tmp_path):
    backend = wrapped(monkeypatch, tmp_path, PolyStrataBackend)
    config = run_config(tmp_path, "--model")
    assert backend.http_ready() is False                    # no run config discovered yet
    with pytest.raises(RuntimeError, match="no run config found"):
        backend.serve_command(MODEL, 65536, 8091)

    cmd = backend.serve_command(MODEL, 65536, 8091, config=config, slots=4)
    assert cmd[1:] == [str(PolyStrataBackend.server_script), "--engine", "strata", "--config",
                       str(config), "--host", "127.0.0.1", "--port", "8091", "--parallel", "4"]
    assert set(flags(cmd[2:])) <= POLY_SERVER_FLAGS
    assert cmd.env == {"STRATA_RAM_KEEP_GIB": "4"} and cmd.notes == ()

    monkeypatch.setenv("APEX_POLYSTRATA_CONFIG", str(config))       # found through the env var
    assert backend.http_ready() is True
    other_ctx = backend.serve_command(MODEL, 4096, 8091)
    assert "--parallel" not in other_ctx
    assert "--max-context 65536, not 4096" in other_ctx.notes[0]


def test_wrapped_backend_derives_a_config_for_the_requested_context(monkeypatch, tmp_path):
    backend = wrapped(monkeypatch, tmp_path, PolyStrataBackend)
    config = run_config(tmp_path, "--model")
    cmd = backend.launch_command(MODEL, 1048576, 8092, config=config, derive_to=tmp_path / "out")
    derived_path = Path(cmd[cmd.index("--config") + 1])
    derived = json.loads(derived_path.read_text(encoding="utf-8"))
    assert derived_path == tmp_path / "out" / "polystrata-1048576.json" and cmd.notes == ()
    assert derived["exe"] == "mock-engine.exe"                       # this host's binary
    assert derived["args"] == ["--model", f"some/dir/{MODEL}", "--max-context", "1048576",
                               "--kv", "q4_0", "--serve"]
    assert derived["env"] == {"KEEP": "1", "STRATA_RAM_KEEP_GIB": "4"}
    assert derived["tokenizer"] == "tok.json"                        # the rest is kept
    assert json.loads(config.read_text(encoding="utf-8"))["args"][3] == "65536"   # source untouched


def test_wrapped_backend_refuses_a_config_for_another_model(monkeypatch, tmp_path):
    backend = wrapped(monkeypatch, tmp_path, PolyStrataBackend)
    with pytest.raises(RuntimeError, match="is for Qwen4.*not other.gguf"):
        backend.launch_command("other.gguf", 4096, 8088, config=run_config(tmp_path, "--model"))


def test_mantissa_needs_its_pack_config_and_only_changes_confirmed_args(monkeypatch, tmp_path):
    backend = wrapped(monkeypatch, tmp_path, MantissaBackend)
    with pytest.raises(RuntimeError, match="needs a model pack"):
        backend.launch_command(MODEL, 4096, 8088)
    assert backend.http_ready() is False
    config = run_config(tmp_path, "--native")
    cmd = backend.launch_command(MODEL, 131072, 8093, config=config, derive_to=tmp_path / "d", kv="k8v4")
    assert cmd[2:6] == ["--engine", "mantissa", "--config", str(tmp_path / "d" / "mantissa-131072.json")]
    assert cmd[cmd.index("--port") + 1] == "8093"
    derived = json.loads((tmp_path / "d" / "mantissa-131072.json").read_text(encoding="utf-8"))
    assert derived["args"] == ["--native", f"some/dir/{MODEL}", "--max-context", "131072",
                               "--kv", "k8v4", "--serve"]
    for absent in ("--parallel", "--vram-reserve-mib", "--adapt-every", "--adapt-swaps"):
        assert absent not in cmd and absent not in derived["args"]
    with pytest.raises(ValueError, match="--kv accepts"):
        backend.launch_command(MODEL, 4096, 8088, config=config, derive_to=tmp_path / "d", kv="q8_0")


def test_strata_launch_applies_the_low_ram_profile_in_the_clis_own_spelling(monkeypatch):
    monkeypatch.delenv("APEX_STRATA_CONFIG", raising=False)
    backend = ready(monkeypatch, StrataBackend())
    cmd = backend.launch_command(MODEL, 65536, 8094, slots=2)
    assert cmd == ["mock-engine.exe", "launch", "--model-path", MODEL, "--context", "65536",
                   "--kv", "q4_0", "--parallel", "2", "--port", "8094", "--yes", "--no-tui"]
    assert cmd.env == {"STRATA_RAM_KEEP_GIB": "4", "STRATA_KV_GROW": "1"}
    assert set(flags(cmd)) <= STRATA_FLAGS
    for absent in ("--kv-grow", "--ram-keep-gib", "--mtp"):      # not `strata launch` flags / not forced
        assert absent not in cmd
    single = backend.launch_command(MODEL, 4096, 8094, kv_grow=False, mtp="on", ram_keep_gib=5)
    assert "--parallel" not in single and single[single.index("--mtp") + 1] == "on"
    assert single.env == {"STRATA_RAM_KEEP_GIB": "5"}
    assert "returns once the server is up" in single.notes[0]
    assert backend.capabilities.max_parallel == 64
    for bad in ({"slots": 65}, {"slots": 0}, {"kv": "q2_0"}, {"mtp": "maybe"}):   # "--parallel 0" is no spelling
        with pytest.raises(ValueError):
            backend.launch_command(MODEL, 4096, 8094, **bad)


def test_strata_with_a_run_config_is_the_foreground_server(monkeypatch):
    backend = ready(monkeypatch, StrataBackend())
    cmd = backend.launch_command(MODEL, 65536, 8094, config="run.json", slots=3)
    assert cmd == ["mock-engine.exe", "serve", "--profile", "run.json", "--host", "127.0.0.1",
                   "--port", "8094", "--parallel", "3"]
    assert set(flags(cmd)) <= STRATA_SERVE_FLAGS and "are not passed" in cmd.notes[0]
    monkeypatch.setenv("APEX_STRATA_CONFIG", "from-env.json")
    assert backend.launch_command(MODEL, 4096, 8094)[1:4] == ["serve", "--profile", "from-env.json"]


def test_pithos_command_and_its_context_ceiling(monkeypatch):
    backend = ready(monkeypatch, PithosBackend())
    cmd = backend.launch_command(MODEL, 131072, 8095)
    assert cmd == ["mock-engine.exe", "-m", MODEL, "--server", "--host", "127.0.0.1",
                   "--port", "8095", "-c", "131072"]
    assert set(flags(cmd)) <= PITHOS_FLAGS and backend.capabilities.max_ctx == 131072
    with pytest.raises(RuntimeError, match="at most 131072"):
        backend.launch_command(MODEL, 262144, 8095)


def test_betelgeuse_only_launches_a_server_binary(monkeypatch):
    backend = ready(monkeypatch, BetelgeuseBackend(), "betelgeuse-server.exe")
    cmd = backend.launch_command(MODEL, 4096, 8096, slots=2)
    assert backend.http_ready() and cmd[cmd.index("-np") + 1] == "2"
    assert cmd[cmd.index("--port") + 1] == "8096" and cmd[cmd.index("-c") + 1] == "4096"
    backend.binary = "betelgeuse.exe"
    assert backend.http_ready() is False
    with pytest.raises(RuntimeError, match="not verified"):
        backend.launch_command(MODEL, 4096, 8096)
    assert "12 GiB VRAM" in backend.capabilities.notes


# -- engines without a real launch --------------------------------------------------------

def test_magnitude_command_is_marked_as_not_serving_the_request(monkeypatch):
    backend = ready(monkeypatch, MagnitudeBackend())
    cmd = backend.launch_command(MODEL, 4096, 8097)
    assert cmd == ["mock-engine.exe", "serve"]
    assert backend.launch_real is False and backend.http_ready() is False
    assert "8097 is ignored" in cmd.notes[0] and "is not loaded" in cmd.notes[1]
    assert backend.capabilities.health_path == "/inference/v1/models"


@pytest.mark.parametrize("cls, package", [(DeimosBackend, "deimos-stream[cuda]"),
                                          (VllmBackend, "vllm vllm-gguf-plugin")])
def test_deimos_and_vllm_are_detection_and_an_honest_hint(monkeypatch, cls, package):
    backend = cls()
    assert backend.launch_real is False and backend.http_ready() is False
    assert backend.capabilities.native_windows is False
    assert "not installed or measured on this host" in backend.capabilities.notes
    hint = backend.install_hint()
    assert "pip install" in hint and package in hint and "WSL2" in hint
    ready(monkeypatch, backend)               # even installed, no unchecked flag is emitted
    with pytest.raises(RuntimeError, match="serve --help"):
        backend.launch_command(MODEL, 4096, 8088)
    assert backend.http_ready() is False


def test_deimos_and_vllm_detect_through_path(monkeypatch, tmp_path):
    exe = tmp_path / "vllm.exe"
    exe.write_text("")
    monkeypatch.setattr("apex_harness.backends.base.shutil.which",
                        lambda name: str(exe) if name == "vllm" else None)
    monkeypatch.delenv("APEX_VLLM_BIN", raising=False)
    monkeypatch.delenv("APEX_DEIMOS_BIN", raising=False)
    assert VllmBackend().detect() == str(exe)
    assert DeimosBackend().detect() is None


# -- health --------------------------------------------------------------------------------

def test_health_probes_the_engines_own_endpoint():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200 if "8088" in str(request.url) else 503)

    transport = httpx.MockTransport(handler)
    assert LlamaBackend().health("http://127.0.0.1:8088/", transport=transport) == {
        "ok": True, "url": "http://127.0.0.1:8088/health", "status": 200, "error": None}
    loading = PithosBackend().health("http://127.0.0.1:9000", transport=transport)
    assert loading["ok"] is False and loading["status"] == 503
    MagnitudeBackend().health("http://127.0.0.1:10100", transport=transport)
    assert seen[-1] == "http://127.0.0.1:10100/inference/v1/models"


def test_health_reports_an_unreachable_server_and_a_missing_endpoint():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    down = LlamaBackend().health("http://127.0.0.1:8088", transport=httpx.MockTransport(refuse))
    assert down["ok"] is False and down["status"] is None and down["error"].startswith("ConnectError")
    unknown = DeimosBackend().health("http://127.0.0.1:8088")
    assert unknown["ok"] is None and "no health endpoint" in unknown["error"]


# -- auto selection ------------------------------------------------------------------------

class Stub(Backend):
    def __init__(self, name, detected=True, real=True):
        super().__init__(None)
        self.name, self._detected, self._real = name, detected, real

    def detect(self):
        return "engine.exe" if self._detected else None

    def http_ready(self):
        return self._detected and self._real

    def install_hint(self):
        return f"{self.name}: install it"


def shootout(tmp_path, rows):
    path = tmp_path / "shootout.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return path


def row(backend, n_ctx, tok_s, **extra):
    return {"backend": backend, "n_ctx": n_ctx, "server_tok_s": tok_s, "supported": True,
            "needle_recall": "PASS", **extra}


def test_auto_prefers_a_measured_engine_among_those_with_a_real_launch(tmp_path):
    backends = [Stub("llama"), Stub("mantissa", real=False), Stub("strata", detected=False),
                Stub("pithos")]
    path = shootout(tmp_path, [
        row("llama", 65536, 3.9), row("pithos", 65536, 5.5),
        row("mantissa", 65536, 40.0),            # fastest, but its launch is not real here
        row("strata", 65536, 60.0),              # fastest of all, but not detected
        row("pithos", 131072, 2.0), row("llama", 131072, 7.5),
        {**row("pithos", 65536, 99.0), "needle_recall": "FAIL"},
    ])
    picked = select.auto_backend(65536, path, backends)
    assert picked["name"] == "pithos" and picked["backend"] is backends[3]
    assert picked["selected_by"] == select.EXACT
    assert picked["measured"] == {"backend": "pithos", "n_ctx": 65536, "server_tok_s": 5.5,
                                  "needle_recall": "PASS", "source": "rows"}
    assert select.auto_backend(200000, path, backends)["name"] == "llama"      # 131072 row
    assert select.auto_backend(200000, path, backends)["selected_by"] == select.LARGEST_LE
    assert select.auto_backend(1024, path, backends)["selected_by"] == select.SMALLEST


def test_auto_never_returns_a_recorded_command_or_path(tmp_path):
    recorded = {"server": r"X:\someone\else\llama-server.exe", "engine_args": ["--pack", r"X:\p"],
                "model": r"X:\models\m.gguf"}
    picked = select.auto_backend(4096, shootout(tmp_path, [row("llama", 4096, 9.0, **recorded)]),
                                 [Stub("llama")])
    assert set(picked) == {"backend", "name", "measured", "selected_by"}
    assert set(picked["measured"]) <= set(select.MEASURED_FIELDS)
    assert "X:" not in json.dumps({k: v for k, v in picked.items() if k != "backend"})


def test_auto_without_a_measurement_takes_the_first_real_candidate(tmp_path):
    backends = [Stub("mantissa", real=False), Stub("pithos"), Stub("llama")]
    for path in (shootout(tmp_path, [row("strata", 4096, 50.0)]), tmp_path / "missing.json"):
        picked = select.auto_backend(4096, path, backends)
        assert (picked["name"], picked["measured"], picked["selected_by"]) == (
            "pithos", None, "preference_order")


def test_auto_with_nothing_launchable_says_what_to_install(tmp_path):
    backends = [Stub("llama", detected=False), Stub("magnitude", real=False)]
    with pytest.raises(LookupError, match="llama: install it"):
        select.auto_backend(4096, shootout(tmp_path, []), backends)


def test_auto_on_this_host_returns_a_detected_engine_or_refuses():
    try:
        picked = select.auto_backend(65536)
    except LookupError:
        assert not any(b.http_ready() for b in all_backends())
        return
    assert picked["backend"].detect() is not None and picked["backend"].http_ready()


# -- flags against the installed binaries, and no personal paths ---------------------------

def help_text(binary, *args):
    done = subprocess.run([binary, *args], capture_output=True, text=True, timeout=60,
                          errors="replace", stdin=subprocess.DEVNULL, check=False)
    return done.stdout + done.stderr


@pytest.mark.parametrize("cls, help_args, kwargs", [
    (LlamaBackend, ["--help"], {"slots": 2}),
    (PolyStrataBackend, ["--help"], {"slots": 2}),
    (PithosBackend, ["--help"], {}),
    (StrataBackend, ["launch", "--help"], {"slots": 2, "mtp": "on"}),
    (StrataBackend, ["serve", "--help"], {"slots": 2, "config": "run.json"}),
], ids=["llama", "polystrata", "pithos", "strata-launch", "strata-serve"])
def test_every_emitted_flag_is_in_the_installed_binarys_own_help(cls, help_args, kwargs):
    backend = cls()
    if backend.detect() is None:
        pytest.skip(f"{backend.name} is not installed here")
    text = help_text(backend.binary, *help_args)
    cmd = backend.launch_command(MODEL, 4096, 8088, **kwargs)
    assert help_args[0] == "--help" or cmd[1] == help_args[0]
    missing = [f for f in flags(cmd) if not re.search(rf"(?<![\w-]){re.escape(f)}(?![\w-])", text)]
    assert missing == [], f"{backend.name} --help does not list {missing}"


OWNED = [ROOT / "apex_harness" / "backends", ROOT / "apex_harness" / "daemon", ROOT / "apex_harness" / "swarm",
         ROOT / "apex_harness" / "watchdog.py"]


def test_no_personal_absolute_paths_in_these_packages():
    personal = re.compile(r"[A-Za-z]:[\\/]+(Users|tmp|project)\b|/home/\w+|/Users/\w+", re.IGNORECASE)
    files = [p for target in OWNED for p in ([target] if target.is_file() else target.rglob("*.py"))]
    assert len(files) > 15
    hits = [f"{p.relative_to(ROOT)}:{n}" for p in files
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if personal.search(line)]
    assert hits == []

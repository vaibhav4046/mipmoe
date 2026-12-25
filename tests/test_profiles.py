"""Serve presets: `--profile 4gb-vram|6gb-vram` and `--mode raw-1m|fast-coding`."""
import json
from pathlib import Path

import pytest

from apex_harness import cli
from apex_harness.backends.base import LaunchCommand
from apex_harness.daemon import profiles

MODEL_ARG = ["--model", "x.gguf"]


class FakeBackend:
    """Records what serve_command was asked for; stands in for an engine that may not be installed."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[dict] = []

    def serve_command(self, model, ctx, port, **opts):
        self.calls.append({"ctx": ctx, "port": port, **opts})
        return LaunchCommand(["engine", "-m", model, "-c", str(ctx), "--moe-cache-mib", "128", "-b", "256", "-ub", "128"])


@pytest.fixture
def fake_backend(monkeypatch):
    holder = {}

    def install(name):
        backend = FakeBackend(name)
        holder["backend"] = backend
        monkeypatch.setattr(cli, "_serve_backend", lambda args: (backend, None, "requested"))
        return backend

    return install


def test_4gb_profile_stays_under_3_5_gib_with_host_kv_and_virtual_1m():
    p = profiles.get("4gb-vram")
    assert p.vram_cap_mib is not None and p.vram_cap_mib <= 3.5 * 1024
    assert dict(p.env)["MIPMOE_KV_TIER"] == "1"
    assert p.pager_mode == "virtual-1m"
    assert p.verified is False   # no saved run measured this configuration


def test_6gb_profile_and_modes_exist():
    assert profiles.get("6gb-vram").vram_cap_mib == 4608
    assert profiles.get("fast-coding").backend == "polystrata" and profiles.get("fast-coding").slots == 4
    assert profiles.get("raw-1m").ctx == 1048576


def test_raw_1m_mode_keeps_kv_in_host_ram_next_to_resident_experts(fake_backend, capsys):
    fake_backend("llama")
    p = profiles.get("raw-1m")
    assert p.kv_in_host and p.resident_cpu_moe_layers == 30
    assert dict(p.env)["MIPMOE_KV_TIER"] == "1"
    assert cli._profile_opts(p)["kv_in_host"] is True
    assert "kv_in_host" not in cli._profile_opts(profiles.get("resident-full"))


def test_unknown_profile_is_rejected():
    with pytest.raises(KeyError):
        profiles.get("2gb-vram")


def test_serve_without_preset_keeps_the_1m_default(fake_backend, capsys):
    backend = fake_backend("llama")
    assert cli.main(["serve", *MODEL_ARG]) == 0
    assert backend.calls[0]["ctx"] == 1048576 and backend.calls[0]["slots"] == 1
    assert "MIPMOE_KV_TIER" not in capsys.readouterr().out


def test_serve_4gb_profile_applies_overrides_env_and_pager_hint(fake_backend, capsys):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--profile", "4gb-vram", *MODEL_ARG]) == 0
    out = capsys.readouterr().out
    assert backend.calls[0]["ctx"] == 65536
    assert "--moe-cache-mib 64" in out and "-ub 64" in out
    assert "# env MIPMOE_KV_TIER=1" in out
    assert "--ctx-mode virtual-1m" in out and "3584" in out
    assert "verified on this host: no" in out


def test_explicit_ctx_beats_the_profile(fake_backend):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--profile", "4gb-vram", "--ctx", "16384", *MODEL_ARG]) == 0
    assert backend.calls[0]["ctx"] == 16384


def test_mode_raw_1m_uses_the_full_context(fake_backend, capsys):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--mode", "raw-1m", *MODEL_ARG]) == 0
    assert backend.calls[0]["ctx"] == 1048576
    assert "profile raw-1m" in capsys.readouterr().out


def test_mode_fast_coding_selects_polystrata_with_four_32k_slots(monkeypatch, capsys):
    seen = {}
    backend = FakeBackend("polystrata")

    def serve_backend(args):
        seen["backend"] = args.backend
        return backend, None, "requested"

    monkeypatch.setattr(cli, "_serve_backend", serve_backend)
    monkeypatch.setattr(profiles, "FAST_CODING_JSON", Path("does-not-exist.json"))
    assert cli.main(["serve", "--mode", "fast-coding", *MODEL_ARG]) == 0
    out = capsys.readouterr().out
    assert seen["backend"] == "polystrata"
    assert "-c 32768" in out
    assert backend.calls[0]["slots"] == 4 and backend.calls[0]["ram_keep_gib"] == 4.0 and backend.calls[0]["kv"] == "q4_0"
    assert "virtual-1m" in out                       # the long-context fallback is the 1M pager
    assert "no tok/s is claimed" in out              # nothing saved -> nothing printed


def test_mode_fast_leaves_the_rollback_budget_off(fake_backend, capsys):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--mode", "fast"]) == 0
    assert backend.calls[0]["ngram_rollback"] is False and backend.calls[0]["resident_cpu_moe_layers"] == 26
    assert "Cascade-3" in capsys.readouterr().out
    assert ("--spec-ngram-mod-n-max", "192") in profiles.get("fast").engine_overrides

def test_mode_resident_edit_uses_its_own_model_and_keeps_experts_in_vram(fake_backend, capsys):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--mode", "resident-edit"]) == 0
    assert backend.calls[0]["resident_cpu_moe_layers"] == 8
    out = capsys.readouterr().out
    assert "REAP128" in out and "pruned model" in out
    assert cli.main(["serve", "--mode", "resident-edit", *MODEL_ARG]) == 0
    assert "REAP128" not in capsys.readouterr().out.splitlines()[0]   # an explicit --model wins


def test_resident_run_settles_the_experts_once_the_engine_is_healthy(fake_backend, monkeypatch, capsys):
    backend, settled, answers = fake_backend("llama"), [], [False, True]

    class Engine:
        pid, returncode = 4321, None

        def poll(self):
            return self.returncode

    engine = Engine()
    monkeypatch.setattr(backend, "health", lambda url: {"ok": answers.pop(0)}, raising=False)
    monkeypatch.setattr(cli, "run_preflight", lambda name: [])
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: engine)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr("apex_harness.daemon.workingset.settle_experts", lambda pid, model, layers: settled.append((pid, layers)) or 3 << 30)
    assert cli.main(["serve", "--mode", "resident-full", "--run", *MODEL_ARG]) == 0
    out = capsys.readouterr().out
    assert settled == [(4321, 26)] and answers == [] and "ready in" in out and "3.0 GiB" in out

    answers[:], engine.returncode = [False], 3            # an engine that dies while loading is an error, not a success
    assert cli.main(["serve", "--mode", "resident-full", "--run", *MODEL_ARG]) == 1
    assert len(settled) == 1 and "exited with code 3" in capsys.readouterr().err


@pytest.mark.parametrize("mode, ctx, cpu_layers", [("resident-full", 32768, 26), ("resident-128k", 131072, 29)])
def test_unpruned_resident_modes_keep_the_default_model(fake_backend, capsys, mode, ctx, cpu_layers):
    backend = fake_backend("llama")
    assert cli.main(["serve", "--mode", mode]) == 0
    assert backend.calls[0]["resident_cpu_moe_layers"] == cpu_layers and backend.calls[0]["ctx"] == ctx
    assert "drafter" not in backend.calls[0]
    out = capsys.readouterr().out
    assert "REAP" not in out and cli.DEFAULT_MODEL.name in out


def test_llama_resident_command_replaces_the_expert_streaming_flags(monkeypatch):
    from apex_harness.backends import LlamaBackend

    engine = LlamaBackend()
    engine.binary = "llama-server"
    monkeypatch.setattr(engine, "_require", lambda: None)   # no engine build on CI
    cmd = engine.launch_command("m.gguf", 8192, 8080, slots=2, resident_cpu_moe_layers=10)
    argv = list(cmd)
    assert argv[argv.index("-ncmoe") + 1] == "10" and argv[argv.index("-c") + 1] == "16384"
    assert "--cpu-moe" not in argv and "-nkvo" not in argv and argv[argv.index("--host") + 1] == "127.0.0.1"
    assert cmd.env["MIPMOE_NGRAM_RS"] == "1"


def test_resident_write_swaps_the_ngram_drafter_for_dflash2(monkeypatch, tmp_path, fake_backend):
    from apex_harness.backends import LlamaBackend

    engine = LlamaBackend()
    engine.binary = "llama-server"
    monkeypatch.setattr(engine, "_require", lambda: None)
    with pytest.raises(ValueError, match="drafter .* not found"):
        engine.launch_command("m.gguf", 4096, 8080, resident_cpu_moe_layers=10, drafter=str(tmp_path / "no.gguf"))
    draft = tmp_path / "d.gguf"
    draft.write_bytes(b"x")
    argv = list(engine.launch_command("m.gguf", 4096, 8080, resident_cpu_moe_layers=10, drafter=str(draft)))
    assert argv[argv.index("-md") + 1] == str(draft) and argv[argv.index("--spec-draft-n-max") + 1] == "4"
    assert argv.count("--spec-type") == 1 and "ngram-mod" not in argv

    backend = fake_backend("llama")
    assert cli.main(["serve", "--mode", "resident-write"]) == 0
    assert backend.calls[0]["drafter"].endswith("DFlash2-Q4_0.gguf") and backend.calls[0]["resident_cpu_moe_layers"] == 10


def test_mode_and_profile_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--mode", "fast-coding", "--profile", "4gb-vram"])
    assert exc.value.code == 2


def _row(mode, **extra):
    return {"n_ctx": 131072, "mode": mode, "server_tok_s": 20.0, "client_tok_s": 10.0, "peak_vram_mib": 4400,
            "shared_gpu_mib": 340.0, "peak_ram_mb": 4000, "pagefile_delta_mib": 0, **extra}


def test_single_sample_json_is_labelled_not_a_median(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps([_row("single"), _row("swarm4")]))
    measured = profiles.measured_fast_coding(path)
    assert measured["status"] == "single_sample"
    text = "\n".join(profiles.describe_measured(measured))
    assert "ONE sample" in text and "20.0 tok/s" in text and "128K swarm4" in text


def test_three_run_json_is_reported_as_median(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps([_row("single", n_runs=3), _row("swarm4", n_runs=3)]))
    measured = profiles.measured_fast_coding(path)
    assert measured["status"] == "median"
    assert "median of n_runs" in "\n".join(profiles.describe_measured(measured))
    assert set(measured["rows"]) == {(131072, "single"), (131072, "swarm4")}


def test_missing_or_broken_json_claims_nothing(tmp_path):
    assert profiles.measured_fast_coding(tmp_path / "nope.json")["status"] == "missing"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert profiles.measured_fast_coding(bad)["status"] == "unreadable"
    assert "no tok/s is claimed" in profiles.describe_measured({"status": "missing", "rows": {}})[0]


def test_no_unmeasured_speed_claim_in_any_preset_text():
    for p in {**profiles.MODES, **profiles.PROFILES}.values():
        text = " ".join(profiles.profile_notes(p))
        assert "100 tok/s" not in text and "40-70" not in text


def test_light_mode_is_a_small_model_wholly_on_the_card_with_its_own_drafter(monkeypatch, tmp_path):
    from apex_harness.backends.llama_backend import LlamaBackend

    engine = LlamaBackend()
    engine.binary = "llama-server"
    monkeypatch.setattr(engine, "_require", lambda: None)
    draft = tmp_path / "mtp.gguf"
    draft.write_bytes(b"x")
    prof = profiles.get("light")
    assert prof.model == profiles.LIGHT and prof.drafter.endswith(".gguf")
    opts = {**cli._profile_opts(prof), "drafter": str(draft)}
    argv = list(engine.launch_command("m.gguf", prof.ctx, 8080, slots=prof.slots, **opts))
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp" and argv[argv.index("-md") + 1] == str(draft)
    assert argv[argv.index("-ngl") + 1] == "99" and argv[argv.index("-c") + 1] == "32768"
    assert "-ncmoe" not in argv and "--cpu-moe" not in argv and "ngram-mod" not in argv
    with pytest.raises(ValueError, match="drafter"):
        engine.launch_command("m.gguf", prof.ctx, 8080, **{**opts, "drafter": str(tmp_path / "no.gguf")})


@pytest.mark.parametrize(("free_gib", "locked"), [(6.0, True), (4.0, False)])
def test_fast_mode_locks_the_processor_experts_only_when_they_fit(monkeypatch, free_gib, locked):
    """Without the lock Windows moves them to disk when other programs need memory: 26.9 against 50.2 tok/s (memory_lock.json)."""
    from types import SimpleNamespace

    from apex_harness.backends.base import LaunchCommand
    from apex_harness.daemon import workingset

    monkeypatch.setattr(workingset, "cpu_expert_ranges", lambda model, layers: [(model, 0, int(3.7 * 2**30))] if layers == 26 else [])
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=int(free_gib * 2**30)))
    argv = list(cli._apply_profile(LaunchCommand(["llama-server", "-m", "m.gguf", "--load-mode", "mmap", "--lazy-mode", "on"], cwd="engine"), profiles.get("fast")))
    assert argv[argv.index("--load-mode") + 1] == ("mlock" if locked else "mmap")
    assert argv[argv.index("--lazy-mode") + 1] == ("off" if locked else "on") and argv.count("--load-mode") == 1


def test_a_profile_keeps_the_folder_that_the_engine_starts_in():
    from apex_harness.backends.base import LaunchCommand

    assert cli._apply_profile(LaunchCommand(["x"], cwd="engine"), profiles.get("fast")).cwd == "engine"

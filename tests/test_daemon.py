"""Daemon tests: pure policy with hand-made samples, fake probes, clock and processes."""
import subprocess

import httpx
import pytest

from apex_harness.daemon import (
    BackendSupervisor,
    Governor,
    Policy,
    apply_sampling_defaults,
    is_low_bit,
    low_bit_sampling_defaults,
    probes,
    shrink_idle_slots,
)
from apex_harness.daemon import policy as rules
from apex_harness.daemon.probes import GpuProcess, GpuSample, RamSample, Sample
from apex_harness.daemon.supervisor import FAILED, READY, RESTARTING, STARTING, STOPPED
from apex_harness.watchdog import DEFAULT_TEMP_C, Metrics, WatchdogGuard

HOST_16GB_MIB = 16092.0      # what psutil reports on a "16 GB" laptop


def sample(available=8000.0, pagefile=1000.0, temp=60.0, shared=0.0, other=0.0, top=()):
    return Sample(
        ram=RamSample(HOST_16GB_MIB, available, pagefile, HOST_16GB_MIB),
        gpu=GpuSample(vram_used_mib=3000.0, vram_total_mib=6144.0, temperature_c=temp, power_w=40.0),
        shared_gpu_mib=shared, other_vram_mib=other, other_vram_top=top)


def codes(findings):
    return [f.code for f in findings]


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


# -- policy ---------------------------------------------------------------------------

@pytest.mark.parametrize("total_mib, keep_mib", [
    (HOST_16GB_MIB, 4096), (8040, 2048), (32600, 8192), (65000, 8192), (3900, 2048), (24400, 6144),
])
def test_ram_floor_is_4_gib_on_16_gb_and_scales(total_mib, keep_mib):
    assert rules.ram_keep_mib(total_mib) == keep_mib
    assert Policy.for_host(total_mib).ram_keep_mib == keep_mib


def test_defaults_are_the_stated_limits():
    policy = Policy()
    assert policy.temp_limit_c == 82.0
    assert policy.other_vram_warn_mib == 400.0
    assert policy.ram_keep_mib == 4096.0
    assert Policy.for_host(None).ram_keep_mib == 4096.0      # unknown host: the reference floor


def test_healthy_sample_has_no_findings():
    assert rules.evaluate(sample(), sample(), Policy()) == ()


def test_ram_under_the_floor_is_found():
    found = rules.evaluate(sample(available=4095), None, Policy())
    assert codes(found) == [rules.RAM_LOW]
    assert "4095 MiB" in found[0].message and "4096 MiB floor" in found[0].message
    assert rules.evaluate(sample(available=4096), None, Policy()) == ()


def test_temperature_limit_is_82_and_exclusive():
    assert rules.evaluate(sample(temp=82.0), None, Policy()) == ()
    assert codes(rules.evaluate(sample(temp=82.5), None, Policy())) == [rules.GPU_HOT]


def test_spill_and_pagefile_are_growth_since_the_baseline():
    base = sample(shared=500, pagefile=4000)
    # high absolute values, but nothing grew: not a finding
    assert rules.evaluate(sample(shared=600, pagefile=4500), base, Policy()) == ()
    grown = rules.evaluate(sample(shared=900, pagefile=5100), base, Policy())
    assert codes(grown) == [rules.SHARED_SPILL, rules.PAGEFILE_GROWTH]
    assert "400 MiB" in grown[0].message and "1100 MiB" in grown[1].message
    # without a baseline growth cannot be known, so it is not claimed
    assert rules.evaluate(sample(shared=9000, pagefile=9000), None, Policy()) == ()


def test_other_processes_over_400_mib_warn_with_the_windows_steps():
    top = (GpuProcess(1200, "luid", 310.0, 0.0, "dwm.exe"), GpuProcess(77, "luid", 150.0, 0.0, None))
    assert rules.evaluate(sample(other=400.0, top=top), None, Policy()) == ()
    found = rules.evaluate(sample(other=460.0, top=top), None, Policy())
    assert codes(found) == [rules.OTHER_VRAM]
    assert "460 MiB" in found[0].message
    assert "dwm.exe 310 MiB" in found[0].message and "pid 77 150 MiB" in found[0].message
    assert found[0].steps == rules.IGPU_STEPS
    assert "Settings > System > Display > Graphics" in found[0].steps[0]
    # a warning only: it never starts the action ladder
    action, _ = rules.next_action(found, rules.LadderState(slots=2), can_shrink=True, full_slots=2)
    assert action == rules.WARN


def test_unmeasured_values_breach_nothing():
    assert rules.evaluate(Sample(), Sample(), Policy()) == ()
    assert rules.admission(Sample(), None, Policy()) == (True, "within limits")


def test_admission_follows_ram_and_pagefile_only():
    policy = Policy()
    assert rules.admission(sample(), sample(), policy) == (True, "within limits")
    ok, reason = rules.admission(sample(available=1000), sample(), policy)
    assert not ok and "1000 MiB of RAM available" in reason
    ok, reason = rules.admission(sample(pagefile=3000), sample(pagefile=1000), policy)
    assert not ok and "pagefile use grew 2000 MiB" in reason
    assert rules.admission(sample(temp=95, shared=5000), sample(), policy)[0] is True


def _walk(findings, state, steps, **kwargs):
    actions = []
    for _ in range(steps):
        action, state = rules.next_action(findings, state, **kwargs)
        actions.append(action)
    return actions, state


def test_memory_pressure_climbs_the_ladder_least_destructive_first():
    pressure = rules.evaluate(sample(available=500), None, Policy())
    actions, state = _walk(pressure, rules.LadderState(slots=3), 7, can_shrink=True, full_slots=3)
    assert actions == [rules.SHRINK, rules.LOWER_SLOTS, rules.LOWER_SLOTS, rules.PAUSE,
                       rules.RESTART, rules.WARN, rules.WARN]       # one restart, never a loop
    assert state == rules.LadderState(shrunk=True, slots=1, paused=True, restarted=True)


def test_ladder_skips_what_the_backend_cannot_do():
    pressure = rules.evaluate(sample(available=500), None, Policy())
    actions, _ = _walk(pressure, rules.LadderState(slots=1), 3, can_shrink=False, full_slots=1,
                       can_restart=False)
    assert actions == [rules.PAUSE, rules.WARN, rules.WARN]


def test_heat_lowers_slots_then_pauses_and_never_restarts():
    hot = rules.evaluate(sample(temp=90), None, Policy())
    actions, state = _walk(hot, rules.LadderState(slots=2), 4, can_shrink=True, full_slots=2)
    assert actions == [rules.LOWER_SLOTS, rules.PAUSE, rules.WARN, rules.WARN]
    assert not state.shrunk and not state.restarted


def test_pressure_gone_resumes_once():
    state = rules.LadderState(shrunk=True, slots=1, paused=True, restarted=True)
    action, state = rules.next_action((), state, can_shrink=True, full_slots=4)
    assert action == rules.RESUME and state == rules.LadderState(slots=4)
    assert rules.next_action((), state, can_shrink=True, full_slots=4)[0] == rules.OK


# -- probes ---------------------------------------------------------------------------

COUNTERS = "\n".join([
    r"\\host\gpu process memory(pid_500_luid_0x00000000_0x0001ad37_phys_0)\dedicated usage|314572800",
    r"\\host\gpu process memory(pid_500_luid_0x00000000_0x0001ad37_phys_0)\shared usage|1048576",
    r"\\host\gpu process memory(pid_900_luid_0x00000000_0x0001ad37_phys_0)\dedicated usage|3221225472",
    r"\\host\gpu process memory(pid_900_luid_0x00000000_0x0001ad37_phys_0)\shared usage|0",
    r"\\host\gpu process memory(pid_500_luid_0x00000000_0x00019c48_phys_0)\shared usage|734003200",
    r"\\host\gpu process memory(pid_611_luid_0x00000000_0x0001ad37_phys_0)\dedicated usage|157286400",
    r"\\host\gpu adapter memory(luid_0x00000000_0x0001ad37_phys_0)\dedicated usage|3693084672",
    r"\\host\gpu adapter memory(luid_0x00000000_0x0001ad37_phys_0)\shared usage|524288000",
    r"\\host\gpu adapter memory(luid_0x00000000_0x00019c48_phys_0)\shared usage|734003200",
    "garbage line",
])
NVIDIA = "0x00000000_0x0001ad37"


def test_nvidia_smi_parsing_keeps_unreported_fields_as_none():
    assert probes.parse_nvidia_smi("3285, 6144, 71, 48.20\n") == GpuSample(3285.0, 6144.0, 71.0, 48.2)
    assert probes.parse_nvidia_smi("3285, 6144, 71, [N/A]\n") == GpuSample(3285.0, 6144.0, 71.0, None)
    assert probes.parse_nvidia_smi("") == GpuSample()
    assert probes.parse_nvidia_smi("no devices were found") == GpuSample()


def test_probes_return_none_when_the_tool_is_missing():
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    assert probes.read_gpu(run=missing) == GpuSample()
    assert probes.read_gpu_counters(run=missing) is None

    def failing(*args, **kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="no such counter")

    assert probes.read_gpu_counters(run=failing) is None


def test_gpu_counters_are_split_per_process_and_adapter():
    processes, adapters = probes.parse_gpu_counters(COUNTERS)
    assert adapters[NVIDIA] == {"dedicated": 3522.0, "shared": 500.0}
    by_key = {(p.pid, p.luid): p for p in processes}
    assert by_key[(500, NVIDIA)].dedicated_mib == 300.0 and by_key[(500, NVIDIA)].shared_mib == 1.0
    assert by_key[(500, "0x00000000_0x00019c48")].shared_mib == 700.0
    assert len(processes) == 4


def test_nvidia_adapter_is_picked_by_luid_or_not_at_all():
    _, adapters = probes.parse_gpu_counters(COUNTERS)
    assert probes.nvidia_luid(adapters, frozenset({NVIDIA, "0xstale"})) == NVIDIA
    assert probes.nvidia_luid(adapters, frozenset()) is None
    assert probes.nvidia_luid(adapters, frozenset(adapters)) is None      # two candidates: no guess


def test_other_vram_excludes_our_own_backend_and_the_integrated_gpu():
    processes, _ = probes.parse_gpu_counters(COUNTERS)
    names = {500: "dwm.exe", 611: "chrome.exe"}
    total, top = probes.other_vram(processes, NVIDIA, frozenset({900}), name_of=names.get)
    assert total == 450.0                                   # 300 + 150; pid 900 is ours
    assert [(p.name, p.dedicated_mib) for p in top] == [("dwm.exe", 300.0), ("chrome.exe", 150.0)]
    assert probes.other_vram(processes, None, frozenset()) == (None, ())   # adapter unknown


# -- supervisor -----------------------------------------------------------------------

class FakeProc:
    next_pid = 4000

    def __init__(self, argv, env=None):
        FakeProc.next_pid += 1
        self.pid, self.argv, self.env = FakeProc.next_pid, argv, env
        self.exit_code = None
        self.terminated = 0

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.terminated += 1
        self.exit_code = -15

    def wait(self, timeout=None):
        return self.exit_code

    def kill(self):
        self.exit_code = -9


class Harness:
    def __init__(self, **kwargs):
        self.clock, self.spawned, self.healthy = FakeClock(), [], False
        self.supervisor = BackendSupervisor(
            lambda: ["engine", "--port", "8088"], lambda: self.healthy,
            env=lambda: {"STRATA_RAM_KEEP_GIB": "4"}, popen=self._popen, clock=self.clock, **kwargs)

    def _popen(self, argv, env=None):
        self.spawned.append(FakeProc(argv, env))
        return self.spawned[-1]


def test_supervisor_reports_starting_then_ready():
    h = Harness()
    assert h.supervisor.state == STOPPED and not h.supervisor.accepting
    h.supervisor.start()
    assert h.supervisor.state == STARTING and h.supervisor.pid == h.spawned[0].pid
    assert h.spawned[0].argv == ["engine", "--port", "8088"]
    assert h.spawned[0].env == {"STRATA_RAM_KEEP_GIB": "4"}
    assert h.supervisor.poll() == STARTING          # not healthy yet: the gateway holds requests
    h.healthy = True
    assert h.supervisor.poll() == READY and h.supervisor.accepting
    h.supervisor.start()                            # already running: no second process
    assert len(h.spawned) == 1


def test_on_ready_runs_after_every_start_including_a_restart():
    ready = []
    h = Harness(backoff_s=(1.0,), on_ready=ready.append)
    h.supervisor.start()
    h.supervisor.poll()
    assert ready == []                               # still loading
    h.healthy = True
    h.supervisor.poll()
    h.supervisor.poll()
    assert ready == [h.spawned[0].pid]               # once per start, not once per poll
    h.spawned[0].exit_code = 3
    h.supervisor.poll()
    h.clock.now += 2
    h.supervisor.poll()
    h.supervisor.poll()
    assert len(h.spawned) == 2 and ready == [p.pid for p in h.spawned]


def test_a_failing_on_ready_leaves_the_engine_running():
    def fail(pid):
        raise OSError("disk")
    h = Harness(on_ready=fail)
    h.supervisor.start()
    h.healthy = True
    assert h.supervisor.poll() == READY and h.supervisor.accepting
    assert "on_ready failed: OSError: disk" in h.supervisor.status()["reason"]


def test_crashed_backend_restarts_with_growing_backoff():
    h = Harness(backoff_s=(1.0, 4.0))
    h.supervisor.start()
    h.healthy = True
    h.supervisor.poll()
    h.spawned[0].exit_code, h.healthy = 3, False     # it crashed

    assert h.supervisor.poll() == RESTARTING
    status = h.supervisor.status()
    assert status["last_exit_code"] == 3 and status["pid"] is None
    assert status["next_start_in_s"] == 1.0 and "code 3" in status["reason"]
    h.clock.advance(0.5)
    assert h.supervisor.poll() == RESTARTING and len(h.spawned) == 1    # still backing off
    h.clock.advance(0.6)
    assert h.supervisor.poll() == STARTING and len(h.spawned) == 2

    h.spawned[1].exit_code = 1                       # crashed again before it was ready
    h.supervisor.poll()
    assert h.supervisor.status()["next_start_in_s"] == 4.0             # the next backoff step
    h.clock.advance(4.0)
    h.supervisor.poll()
    h.healthy = True
    assert h.supervisor.poll() == READY
    h.supervisor.poll()                              # healthy while ready: backoff starts over
    assert h.supervisor.restarts == 0 and h.supervisor.total_restarts == 2


def test_supervisor_gives_up_after_max_restarts():
    h = Harness(backoff_s=(0.0,), max_restarts=1)
    h.supervisor.start()
    h.spawned[0].exit_code = 1
    h.supervisor.poll()
    h.supervisor.poll()                              # the one allowed restart
    h.spawned[1].exit_code = 1
    assert h.supervisor.poll() == FAILED
    assert h.supervisor.poll() == FAILED and len(h.spawned) == 2


def test_a_start_that_never_gets_healthy_is_restarted():
    h = Harness(start_timeout_s=30.0)
    h.supervisor.start()
    h.clock.advance(31)
    assert h.supervisor.poll() == RESTARTING
    assert h.spawned[0].terminated == 1
    assert "not healthy after 30 s" in h.supervisor.status()["reason"]


def test_supervisor_only_ever_stops_the_process_it_started():
    h = Harness()
    h.supervisor.stop()                              # nothing started: nothing to stop
    assert h.spawned == [] and h.supervisor.state == STOPPED
    h.supervisor.start()
    ours = h.spawned[0]
    h.supervisor.restart("policy")
    assert ours.terminated == 1 and h.supervisor.state == RESTARTING and h.supervisor.pid is None
    h.supervisor.stop()
    assert ours.terminated == 1                      # the handle was dropped: not signalled twice
    # there is no attribute or argument through which a foreign pid could be handed in
    assert not hasattr(h.supervisor, "attach")
    assert "pid" not in BackendSupervisor.__init__.__code__.co_varnames


# -- governor -------------------------------------------------------------------------

class Feed:
    """A probe that returns whatever the test set last."""

    def __init__(self, first):
        self.current, self.calls = first, 0

    def __call__(self):
        self.calls += 1
        return self.current


def test_governor_escalates_one_settled_step_at_a_time_then_resumes():
    clock, feed, shrinks = FakeClock(), Feed(sample()), []
    h = Harness()
    h.healthy = True
    governor = Governor(probe=feed, policy=Policy(), supervisor=h.supervisor, slots=2,
                        shrink=lambda: shrinks.append(1) or 3, clock=clock, settle_s=30)
    governor.start()
    assert governor.tick().action == rules.OK and governor.admit() == (True, "within limits")

    feed.current = sample(available=1500)             # RAM pressure begins
    first = governor.tick()
    assert first.action == rules.SHRINK and "erased 3 idle slot caches" in first.reason
    clock.advance(5)
    waiting = governor.tick()                         # too soon for the next step
    assert waiting.action == rules.WARN and "settle" in waiting.reason and shrinks == [1]
    clock.advance(30)
    assert governor.tick().action == rules.LOWER_SLOTS and governor.slot_limit == 1
    clock.advance(31)
    assert governor.tick().action == rules.PAUSE
    assert governor.admit() == (False, "admission paused by the daemon")
    clock.advance(31)
    restart = governor.tick()
    assert restart.action == rules.RESTART and h.spawned[0].terminated == 1
    assert h.supervisor.state == RESTARTING and governor.baseline is None

    feed.current = sample()                           # pressure gone
    resumed = governor.tick()
    assert resumed.action == rules.RESUME and governor.slot_limit == 2
    assert governor.baseline is feed.current          # baseline retaken for the new start
    assert [d.action for d in governor.decisions][-1] == rules.RESUME
    assert resumed.to_dict()["sample"]["ram"]["available_mib"] == 8000.0


def test_governor_holds_admission_while_the_backend_is_not_ready():
    h = Harness()
    governor = Governor(probe=Feed(sample()), policy=Policy(), supervisor=h.supervisor)
    governor.start()
    assert governor.admit() == (False, "backend is starting")
    h.healthy = True
    governor.tick()
    assert governor.admit()[0] is True


def test_governor_without_a_cache_api_says_so_and_moves_on():
    feed = Feed(sample(available=1000))
    governor = Governor(probe=feed, policy=Policy(), shrink=lambda: None, clock=FakeClock(), settle_s=0)
    assert "backend has no cache-erase API" in governor.tick().reason
    assert governor.tick().action == rules.PAUSE      # one slot only: nothing to lower


def test_governor_derives_the_policy_from_the_host():
    governor = Governor(probe=Feed(sample()), clock=FakeClock())
    governor.tick()
    assert governor.policy.ram_keep_mib == 4096.0


# -- actuators, sampling, watchdog layer -----------------------------------------------

def test_shrink_erases_idle_slots_only():
    posts = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=[{"id": 0, "is_processing": True},
                                             {"id": 1, "is_processing": False},
                                             {"id": 2, "is_processing": False}])
        posts.append(str(request.url))
        return httpx.Response(200, json={"n_erased": 100})

    assert shrink_idle_slots("http://engine/", httpx.MockTransport(handler)) == 2
    assert posts == ["http://engine/slots/1?action=erase", "http://engine/slots/2?action=erase"]


def test_shrink_reports_none_when_the_engine_has_no_slots_api():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    assert shrink_idle_slots("http://e", httpx.MockTransport(lambda r: httpx.Response(404))) is None
    assert shrink_idle_slots("http://e", httpx.MockTransport(refuse)) is None


@pytest.mark.parametrize("name, low", [
    ("Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", True), ("model-IQ1_M.gguf", True),
    ("Inkling-2-Mini-UD-Q2_K_XL.gguf", True), ("model.Q2_K.gguf", True), ("iq2_xxs", True),
    ("Qwen4-35B-A3B-UD-Q3_K_XL.gguf", False), ("model-IQ3_XXS.gguf", False),
    ("LFM2.5-24B-A2B-Q4_K_M.gguf", False), ("Inkling-2-Mini-Q8_0.gguf", False),
    ("model-Q20.gguf", False), ("", False), (None, False),
])
def test_low_bit_quantisations_are_recognised_by_name(name, low):
    assert is_low_bit(name) is low
    assert low_bit_sampling_defaults(name) == ({"min_p": 0.01, "presence_penalty": 1.5} if low else {})


def test_sampling_defaults_never_override_the_client():
    model = "Qwen4-35B-A3B-UD-IQ2_XXS.gguf"
    payload = {"messages": [], "min_p": 0.2}
    filled = apply_sampling_defaults(payload, model)
    assert filled == {"messages": [], "min_p": 0.2, "presence_penalty": 1.5}
    assert payload == {"messages": [], "min_p": 0.2}                   # the input is not mutated
    assert apply_sampling_defaults({"presence_penalty": 0.0}, model)["presence_penalty"] == 0.0
    assert apply_sampling_defaults({"min_p": None}, model)["min_p"] == 0.01
    assert apply_sampling_defaults({"messages": []}, "model-Q4_K_M.gguf") == {"messages": []}


def test_watchdog_layer_recovers_through_a_supervisor_instead_of_stopping():
    h = Harness()
    h.supervisor.start()

    class External:
        terminated = 0

        def terminate(self):
            self.terminated += 1

    external = External()
    guard = WatchdogGuard(metrics_provider=lambda: Metrics(vram_mib=1000, temperature_c=90),
                          supervisor=h.supervisor, process=external)

    decision = guard.tick()

    assert DEFAULT_TEMP_C == 82.0 and guard.temp_limit_c == 82.0
    assert decision.action == "restart" and "temperature 90.0 C over cap 82 C" in decision.reason
    assert h.supervisor.state == RESTARTING and h.spawned[0].terminated == 1
    assert external.terminated == 0


def test_watchdog_layer_shrinks_through_the_backend_url_when_idle():
    clock = FakeClock()
    guard = WatchdogGuard(metrics_provider=lambda: Metrics(), idle_s=10, clock=clock,
                          backend_url="http://127.0.0.1:9")       # nothing listens: shrink gives None
    assert guard.on_idle_shrink is not None
    clock.advance(11)
    decision = guard.tick()
    assert decision.action == "shrink_kv" and "callback failed" not in decision.reason

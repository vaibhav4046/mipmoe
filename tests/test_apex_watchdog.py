"""Watchdog policy tests with fake metrics, a fake clock and a fake process."""
import json
import subprocess
import sys
from pathlib import Path

from apex_harness.watchdog import Metrics, WatchdogGuard

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeProcess:
    def __init__(self) -> None:
        self.terminated = 0

    def terminate(self) -> None:
        self.terminated += 1


def _normal() -> Metrics:
    return Metrics(vram_mib=2000, temperature_c=60, ram_percent=50)


def test_normal_metrics_keeps_running():
    process = FakeProcess()
    guard = WatchdogGuard(metrics_provider=_normal, process=process)

    decision = guard.tick()

    assert decision.action == "ok"
    assert decision.reason == "within limits"
    assert process.terminated == 0
    assert guard.recent == [decision]


def test_vram_cap_stops_server_once():
    process = FakeProcess()
    guard = WatchdogGuard(
        metrics_provider=lambda: Metrics(vram_mib=6000, temperature_c=60),
        vram_limit_mib=5600,
        process=process,
    )

    decision = guard.tick()
    assert decision.action == "stop"
    assert "vram" in decision.reason
    assert process.terminated == 1

    # a second breach does not terminate an already stopped process again
    guard.tick()
    assert process.terminated == 1


def test_thermal_cap_stops_server():
    process = FakeProcess()
    guard = WatchdogGuard(
        metrics_provider=lambda: Metrics(vram_mib=1000, temperature_c=91),
        temp_limit_c=85,
        process=process,
    )

    decision = guard.tick()

    assert decision.action == "stop"
    assert "temperature" in decision.reason
    assert process.terminated == 1


def test_idle_timeout_requests_kv_shrink_once():
    clock = FakeClock()
    calls = []
    guard = WatchdogGuard(
        metrics_provider=_normal,
        idle_s=600,
        clock=clock,
        on_idle_shrink=lambda: calls.append(clock.now),
    )

    clock.advance(599)
    assert guard.tick().action == "ok"

    clock.advance(2)
    decision = guard.tick()
    assert decision.action == "shrink_kv"
    assert calls == [1601.0]

    # no repeated shrink while still idle
    assert guard.tick().action == "ok"
    assert len(calls) == 1

    # activity re-arms it
    guard.note_activity()
    clock.advance(601)
    assert guard.tick().action == "shrink_kv"
    assert len(calls) == 2


def test_policy_limits_come_from_env(monkeypatch):
    monkeypatch.setenv("APEX_WATCHDOG_VRAM_MIB", "100")
    monkeypatch.setenv("APEX_WATCHDOG_TEMP_C", "70")
    monkeypatch.setenv("APEX_WATCHDOG_IDLE_S", "5")

    guard = WatchdogGuard(metrics_provider=lambda: Metrics())

    assert guard.vram_limit_mib == 100
    assert guard.temp_limit_c == 70
    assert guard.idle_s == 5


def test_history_is_a_ring():
    guard = WatchdogGuard(metrics_provider=lambda: Metrics(), history=3)

    for _ in range(5):
        guard.tick()

    assert len(guard.recent) == 3


def test_cli_check_prints_one_decision():
    result = subprocess.run(
        [sys.executable, "-m", "apex_harness", "watchdog", "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["action"] in {"ok", "shrink_kv", "stop"}
    assert set(payload["metrics"]) == {"vram_mib", "temperature_c", "ram_percent"}

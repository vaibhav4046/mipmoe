"""Apex command line interface: model registry, doctor, bench, serve, UI, connectors."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from apex_harness import auth, connectors, engine_release, offline, registry
from apex_harness.daemon import profiles as serve_profiles

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "registry" / "models.json"
BENCH_SCRIPT = ROOT / "scripts" / "measure_1m_port.py"
DEFAULT_MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
DEFAULT_SERVER = ROOT / "tools" / "llama_src" / "build" / "bin" / "llama-server.exe"
MIN_PYTHON = (3, 10)
WORK_DIR = Path(os.environ.get("APEX_WORK_DIR", ROOT / ".apex_work"))
DEFAULT_CTX = 1048576


PULL_CONFIRM_GIB = 10.0  # a larger download needs an explicit flag


def load_registry() -> list[dict]:
    return registry.load(REGISTRY)["models"]


def resolve_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def find_server_binary() -> Path | None:
    for candidate in (DEFAULT_SERVER, DEFAULT_SERVER.with_suffix("")):
        if candidate.is_file():
            return candidate
    if installed := engine_release.installed_binary():
        return installed
    found = shutil.which("llama-server")
    return Path(found) if found else None


def report(ok: bool, label: str, detail: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'} {label}: {detail}")
    return ok


# Artifacts a working install builds up at runtime (relative to the repo root).
RUNTIME_ARTIFACTS = (
    ".apex",
    ".apex_slots",
    ".apex_slots_prefix",
    "registry/models.json",
    "tools/models",
    "tools/llama_src/build/bin/llama-server.exe",
    "benchmarks/results",
    "ASTRA_BUILD_LEDGER.json",
    "VERIFICATION_EVIDENCE.json",
)
REGISTRY_ENTRY_KEYS = ("id", "name", "repo", "variants", "speed")


def display_path(path: Path) -> str:
    """Home-relative where possible, so no user path has to be printed."""
    try:
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(path)


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def check_registry() -> bool:
    """Validate schema_version, ids and the fields the CLI and hub rely on."""
    try:
        data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return report(False, "registry", f"{REGISTRY}: {exc}")
    problems: list[str] = []
    if data.get("schema_version") != 1:
        problems.append(f"schema_version={data.get('schema_version')!r} (want 1)")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        problems.append("models is not a non-empty list")
        models = []
    seen: set[str] = set()
    for i, entry in enumerate(models):
        if not isinstance(entry, dict):
            problems.append(f"models[{i}] is not an object")
            continue
        missing = [key for key in REGISTRY_ENTRY_KEYS if key not in entry]
        if missing:
            problems.append(f"models[{i}] missing {','.join(missing)}")
        entry_id = entry.get("id")
        if not entry_id:
            problems.append(f"models[{i}] has no id")
        elif entry_id in seen:
            problems.append(f"duplicate id {entry_id}")
        else:
            seen.add(entry_id)
        if not isinstance(entry.get("variants"), list):
            problems.append(f"{entry_id or i}: variants is not a list")
        speed = entry.get("speed")
        if not isinstance(speed, dict) or not isinstance(speed.get("measured"), bool):
            problems.append(f"{entry_id or i}: speed.measured missing")
    ok = not problems
    return report(ok, "registry", f"{len(models)} entries valid" if ok else "; ".join(problems))


def check_backend_matrix() -> None:
    from apex_harness.backends import detect_backends

    backends = detect_backends()
    available = [b.name for b in backends if b.available()]
    missing = [b.name for b in backends if not b.available()]
    print(f"INFO backend matrix: {len(available)}/{len(backends)} available ({', '.join(available) or 'none'})")
    if missing:
        print(f"INFO backend matrix: optional adapters not installed: {', '.join(missing)}")


def check_connectors() -> None:
    items = connectors.list_connectors()
    connected = 0
    for item in items:
        connected += 1 if item["connected"] else 0
        state = "connected" if item["connected"] else "not connected"
        print(
            f"INFO connector {item['target']}: {state} "
            f"({display_path(Path(item['config_path']))}, {len(item['backups'])} backups)"
        )
    print(f"INFO connectors: {connected}/{len(items)} connected")


def list_runtime_artifacts() -> None:
    found = 0
    for rel in RUNTIME_ARTIFACTS:
        path = ROOT / rel
        if not path.exists():
            continue
        found += 1
        if path.is_dir():
            detail = f"dir, {len(list(path.iterdir()))} entries"
        else:
            detail = _human_size(path.stat().st_size)
        print(f"INFO artifact {rel}: {detail}")
    print(f"INFO artifacts: {found}/{len(RUNTIME_ARTIFACTS)} runtime artifacts found")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        while block := data.read(2**22):
            digest.update(block)
    return digest.hexdigest()


def cmd_pull(args: argparse.Namespace) -> int:
    data = registry.load(REGISTRY)
    entries = {e["id"]: e for e in [*data["models"], *registry.library(data)]}
    entry = entries.get(args.model_id)
    if entry is None:
        print(f"error: unknown model id: {args.model_id}", file=sys.stderr)
        return 1
    variants = entry.get("variants") or []
    if args.variant:
        variants = [v for v in variants if v["name"].lower() == args.variant.lower()]
        if not variants:
            print(f"error: unknown variant: {args.variant}", file=sys.stderr)
            return 1
    if not variants:
        print(f"error: {args.model_id} has no downloadable variant", file=sys.stderr)
        return 1
    variant = variants[0]  # without --variant: the first one listed is the one the presets use
    out_dir = registry.entry_dir(entry, data["models"], resolve_path(args.dir))
    if registry.is_local(variant, out_dir):
        print(f"already local: {variant['name']}")
        return 0
    # a split GGUF is several files: every shard is needed, not only the first
    pending = [f for f in registry.variant_files(variant) if not registry.is_local({"files": [f]}, out_dir)]
    total_gib = sum(f.get("size_bytes") or 0 for f in pending) / 2**30
    if total_gib > PULL_CONFIRM_GIB and not args.allow_large:
        print(f"error: {variant['name']} is {total_gib:.1f} GiB in {len(pending)} files; "
              f"a download over {PULL_CONFIRM_GIB:.0f} GiB needs --allow-large", file=sys.stderr)
        return 1
    if offline.on():
        print(f"error: {offline.REFUSED.format('huggingface.co')} No model was downloaded.", file=sys.stderr)
        return 1
    from huggingface_hub import hf_hub_download

    for file in pending:
        pinned = {"revision": entry["revision"]} if entry.get("revision") else {}
        got = Path(hf_hub_download(repo_id=entry["repo"], filename=file["path"], local_dir=str(out_dir), **pinned))
        target = registry.local_path(file, out_dir)
        if got != target:
            got.replace(target)  # the repository keeps shards in a subfolder; serve looks in the models folder
        if file.get("sha256") and _sha256(target) != file["sha256"]:
            target.replace(target.with_name(target.name + ".bad"))    # kept for a look, never used
            print(f"error: {target.name} does not match its SHA-256; it is now {target.name}.bad", file=sys.stderr)
            return 1
        print(f"pulled {variant['name']}: {target}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    if not REGISTRY.is_file():
        print(f"error: registry not found: {REGISTRY}", file=sys.stderr)
        return 1
    for entry in load_registry():
        variants = ",".join(v["name"] for v in entry["variants"]) or "-"
        speed = entry["speed"]
        if speed.get("measured"):
            speed_text = f"measured {speed['tok_s']} tok/s ({speed.get('source', '')})"
        else:
            speed_text = speed["note"]
        ctx = entry.get("context_length") or "unknown"
        print(f"{entry['id']}  {entry['name']}  [{entry['repo']}]  ctx={ctx}  variants={variants}  speed={speed_text}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    v = sys.version_info
    ok &= report(v >= MIN_PYTHON, "python", f"{v.major}.{v.minor}.{v.micro} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")

    model = resolve_path(args.model)
    exists = model.is_file()
    size = f"{model.stat().st_size / 2**30:.1f} GiB" if exists else "missing"
    ok &= report(exists, "gguf", f"{model} ({size})")

    probe = model.parent if model.parent.exists() else ROOT
    free_gb = shutil.disk_usage(probe).free / 2**30
    ok &= report(
        free_gb >= args.min_free_gb,
        "disk",
        f"{free_gb:.1f} GiB free on {probe.drive or probe} (need >= {args.min_free_gb:.1f} GiB)",
    )

    server = find_server_binary()
    ok &= report(server is not None, "llama-server", str(server) if server else f"not found at {DEFAULT_SERVER} or on PATH")

    # other backends are informational, they do not fail the doctor
    from apex_harness.backends import all_backends

    for backend in all_backends():
        path = backend.detect()
        if path is None:
            print(f"INFO backend {backend.name}: {backend.install_hint()}")
            continue
        ready = "serve-ready" if backend.http_ready() else "installed, no direct HTTP launch yet: see `apex serve --backend NAME`"
        print(f"PASS backend {backend.name}: {path} ({ready})")

    if getattr(args, "deep", False):
        print("-- deep checks --")
        ok &= check_registry()
        check_backend_matrix()
        check_connectors()
        list_runtime_artifacts()
        run_preflight(getattr(args, "profile", None))
    return 0 if ok else 1


def run_preflight(profile_name: str | None) -> list:
    """Print the host pre-flight checks. They only warn: the doctor's exit code never depends on them."""
    from apex_harness.daemon import deep_preflight

    profile = serve_profiles.get(profile_name) if profile_name else None
    print(f"-- preflight{' (' + profile.name + ')' if profile else ''} --")
    checks = deep_preflight(profile)
    for check in checks:
        print(check.line())
    return checks


def build_serve_command(
    model: Path, port: int, server: Path | None = None, ctx: int = 1048576
) -> list[str]:
    return [
        str(server or DEFAULT_SERVER),
        "-m", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-t", "8",
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q4_0",
        "--cpu-moe",
        "--moe-cache-mib", "128",
        "--moe-cache-cpu-share", "0.9",
        "-b", "256",
        "-ub", "128",
        "--flash-attn", "on",
        "-np", "1",
        "-nkvo",
    ]


def _cmdline(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd) if sys.platform == "win32" else shlex.join(cmd)


def _print_command(cmd: list[str]) -> None:
    print(_cmdline(cmd))


def _serve_backend(args: argparse.Namespace):
    """(backend, measured row or None, how it was chosen) for the requested --backend."""
    from apex_harness.backends import LlamaBackend, all_backends
    from apex_harness.backends.select import auto_backend

    if args.backend != "auto":
        return {b.name: b for b in all_backends()}[args.backend], None, "requested"
    try:
        pick = auto_backend(args.ctx)
    except LookupError as exc:
        print(f"# no engine with a real launch command detected ({exc}); showing llama", file=sys.stderr)
        return LlamaBackend(), None, "fallback"
    return pick["backend"], pick["measured"], pick["selected_by"]


def _supervise(backend, cmd, port: int, slots: int, interval: float, policy=None, on_ready=None) -> int:
    """Run the engine under the daemon: restart on crash, shed load before the RAM/VRAM cliff."""
    from apex_harness.daemon import BackendSupervisor, Governor, shrink_idle_slots

    base_url = f"http://127.0.0.1:{port}"
    # an engine that documents no health endpoint counts as up while its process lives
    supervisor = BackendSupervisor(
        lambda: list(cmd), lambda: backend.health(base_url)["ok"] is not False, env=cmd.full_env,
        on_ready=on_ready)
    shrink = (lambda: shrink_idle_slots(base_url)) if backend.capabilities.slot_erase_api else None
    governor = Governor(supervisor=supervisor, shrink=shrink, slots=slots, policy=policy)
    governor.start()
    try:
        while True:
            print(json.dumps(governor.tick().to_dict(), ensure_ascii=True), flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    finally:
        supervisor.stop()


def _wait_and_settle(proc, healthy, settle, timeout_s: float = 300.0) -> bool:
    """Wait for the engine to load, then swap its RAM copies of weights now in VRAM for the experts that stay in RAM."""
    start = time.monotonic()
    while not healthy():
        if proc.poll() is not None:
            print(f"error: the engine exited with code {proc.returncode} while loading", file=sys.stderr)
            return False
        if time.monotonic() - start > timeout_s:
            print(f"# not ready after {timeout_s:.0f} s; still loading", file=sys.stderr)
            return True
        time.sleep(0.5)
    try:
        gib = settle(proc.pid) / 2**30 if settle else 0
    except (OSError, ValueError, EOFError) as exc:   # the engine runs without this step, only its first answer is slower
        print(f"# could not preload the CPU experts: {exc}", file=sys.stderr)
        gib = 0
    print(f"ready in {time.monotonic() - start:.0f} s{f'; {gib:.1f} GiB of CPU experts read into RAM' if gib else ''}")
    return True


def _profile_opts(prof) -> dict:
    """Engine options a profile sets; a polystrata run config is looked for in the work dir too."""
    opts: dict = {"kv": prof.kv, "ram_keep_gib": prof.ram_keep_gib}
    if prof.resident_cpu_moe_layers is not None:
        opts["resident_cpu_moe_layers"] = prof.resident_cpu_moe_layers
    if prof.ubatch:
        opts["ubatch"] = prof.ubatch
    if prof.kv_in_host:
        opts["kv_in_host"] = True
    if not prof.ngram_rollback:
        opts["ngram_rollback"] = False
    if prof.drafter is not None:
        opts["drafter"] = str(ROOT / prof.drafter)
    if prof.draft_type != "draft-dflash2":
        opts["draft_type"] = prof.draft_type
    if prof.backend == "polystrata":
        saved = sorted(WORK_DIR.glob("poly_cfg_*.json"))
        if saved:
            opts["config"] = saved[0]
        opts["derive_to"] = WORK_DIR
    return opts


def _with_key(cmd):
    """The launch command with the sign-in key in its environment. Engines that do not know the variable ignore it."""
    from apex_harness.backends.base import LaunchCommand

    return LaunchCommand(list(cmd), env={**cmd.env, **auth.engine_env()}, notes=cmd.notes, cwd=cmd.cwd)


def _apply_profile(cmd, prof):
    """The launch command with the profile's flag overrides, its environment and the sign-in key."""
    from apex_harness.backends.base import LaunchCommand, set_arg
    from apex_harness.daemon import workingset

    argv, overrides = list(cmd), prof.engine_overrides
    if prof.lock_experts and "-m" in argv and workingset.lock_fits(Path(argv[argv.index("-m") + 1]), prof.resident_cpu_moe_layers or 0):
        overrides = (*overrides, ("--load-mode", "mlock"), ("--lazy-mode", "off"))
    for flag, value in overrides:
        argv = set_arg(argv, flag, value)
    return _with_key(LaunchCommand(argv, env={**cmd.env, **prof.env_dict()}, notes=cmd.notes, cwd=cmd.cwd))


def _print_profile(prof, ctx: int) -> None:
    for line in serve_profiles.profile_notes(prof):
        print(f"# {line}")
    if prof.name == "fast-coding":
        for line in serve_profiles.describe_measured(serve_profiles.measured_fast_coding()):
            print(f"# {line}")
    if prof.pager_mode:
        print(f"# long context: apex pager plan <repo> \"<query>\" --ctx-mode {prof.pager_mode} "
              f"--hot-window-tokens {prof.hot_window_tokens} --backend-ctx {ctx}")


def cmd_serve(args: argparse.Namespace) -> int:
    prof = serve_profiles.get(args.mode or args.profile) if (args.mode or args.profile) else None
    model = resolve_path(args.model or (prof.model if prof else None) or DEFAULT_MODEL)
    if prof is not None and args.backend == "auto" and prof.backend != "auto":
        args.backend = prof.backend
    ctx = args.ctx if args.ctx is not None else (prof.ctx if prof else DEFAULT_CTX)
    slots = args.slots if args.slots is not None else (prof.slots if prof else 1)
    args.ctx, args.slots = ctx, slots
    opts = _profile_opts(prof) if prof else {}
    backend, measured, chosen = _serve_backend(args)
    try:
        cmd = backend.serve_command(str(model), ctx, args.port, slots=slots, **opts)
    except FileNotFoundError as exc:
        if backend.name != "llama" or args.run:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        # print-only still shows what a default build would run
        _print_command(build_serve_command(model, args.port, None, ctx))
        print(f"# llama-server is not installed: {exc}")
        return 0
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        hint = ("; `python benchmarks/polystrata_fast_coding_matrix.py --write-config-only` writes a run config to "
                "$APEX_WORK_DIR" if prof is not None and prof.backend == "polystrata" else "")
        print(f"error: backend {backend.name}: {exc}{hint}", file=sys.stderr)
        return 1
    cmd = _apply_profile(cmd, prof) if prof is not None else _with_key(cmd)
    _print_command(cmd)
    for key, value in cmd.env.items():
        print(f"# env {key}={auth.redact(value)}")
    for note in cmd.notes:
        print(f"# {note}")
    detail = f", measured on this host: {json.dumps(measured, sort_keys=True)}" if measured else ", not measured"
    print(f"# backend {backend.name} ({chosen}){detail}")
    if prof is not None:
        _print_profile(prof, ctx)
    if not args.run:
        return 0
    if prof is not None:
        for check in run_preflight(prof.name if prof.name in serve_profiles.PROFILES else None):
            print(f"# {check.line()}")
    settle = None
    if prof is not None and prof.resident_cpu_moe_layers is not None:
        from apex_harness.daemon import workingset

        settle = lambda pid: workingset.settle_experts(pid, Path(model), prof.resident_cpu_moe_layers)  # noqa: E731
    if args.supervise:
        from apex_harness.daemon import Policy

        policy = Policy.for_host(None, ram_keep_mib=prof.ram_keep_gib * 1024) if prof else None
        return _supervise(backend, cmd, args.port, slots, args.interval, policy, settle)
    log = open(args.log, "wb") if args.log else None    # noqa: SIM115 - the engine keeps it
    try:
        proc = subprocess.Popen(list(cmd), env=cmd.full_env(), cwd=cmd.cwd, stdout=log, stderr=log)
    finally:
        if log:
            log.close()
    print(f"started PID {proc.pid}", flush=True)
    if (settle or args.log) and not _wait_and_settle(proc, lambda: backend.health(f"http://127.0.0.1:{args.port}")["ok"], settle):
        return 1
    return 0


def _open_page(port: int, server=None) -> None:
    """Open the Web UI in the browser. With ``server``: only after that server really has the port."""
    deadline = time.monotonic() + 60
    while server is not None and not server.started:
        if server.should_exit or time.monotonic() > deadline:
            return
        time.sleep(0.1)
    # ponytail: the link is on the browser's command line for a moment; it works once, and the browser uses it first
    url = auth.login_url(port) if auth.enabled() else f"http://127.0.0.1:{port}{auth.HOME_PAGE}"
    if not webbrowser.open(url):
        print(f"Open this link in a browser. It works once, within 5 minutes:\n{url}", flush=True)


def run_servers(host: str, ports: list[int], open_port: int | None = None) -> int:
    """Serve the gateway and the Web UI (one app) on every port, until Ctrl+C."""
    import asyncio

    import uvicorn

    from apex_harness import library_scout
    from apex_harness.server import remote_api, schedule_api
    from apex_harness.server.app import app

    if auth.enabled():
        auth.token()    # stop here, with a clear message, when it cannot be saved
    servers = {port: uvicorn.Server(uvicorn.Config(app, host=host, port=port)) for port in ports}
    if open_port:
        threading.Thread(target=_open_page, args=(open_port, servers[open_port]), daemon=True).start()

    schedule_api.start(open_port or ports[0])      # scheduled tasks run only while a server runs
    remote_api.start(open_port or ports[0])
    library_scout.start()      # the weekly library search, only if the person turned it on

    async def serve_all() -> None:
        await asyncio.gather(*(server.serve() for server in servers.values()))

    try:
        asyncio.run(serve_all())
    except KeyboardInterrupt:
        pass
    finally:
        remote_api.phones.close()
    return 0


def cmd_serve_api(args: argparse.Namespace) -> int:
    if args.backend:
        os.environ["APEX_BACKEND_URL"] = args.backend
    # the gateway keys low-bit sampling defaults on the served file's quant tag
    os.environ.setdefault("APEX_MODEL_FILE", Path(args.model_file).name)
    from apex_harness.server import app as gateway

    ports = [args.port] + ([args.ollama_port] if args.ollama_port else [])
    listeners = ", ".join(f"http://{args.host}:{port}" for port in ports)
    print(f"apex API server on {listeners} (backend {gateway.BACKEND_URL})")
    return run_servers(args.host, ports)


def cmd_bench(args: argparse.Namespace) -> int:
    cmd = [sys.executable, str(BENCH_SCRIPT), str(args.port), args.tag]
    headers = auth.client_options(f"http://127.0.0.1:{args.port}").get("headers", {})
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "APEX_ENGINE_HEADERS": json.dumps(headers)})
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
    return result.returncode


def cmd_ui(args: argparse.Namespace) -> int:
    if args.workspace:
        folder = Path(args.workspace).expanduser().resolve()
        if not folder.is_dir():
            print(f"error: not a folder: {folder}", file=sys.stderr)
            return 2
        os.environ["APEX_WORKSPACE"] = str(folder)
    print(f"apex UI on http://{args.host}:{args.port}/ui/")
    if auth.enabled():
        print(f"To sign in from another browser, run: {auth.LINK_COMMAND} --port {args.port}")
    return run_servers(args.host, [args.port], None if args.no_browser else args.port)


def cmd_connectors(args: argparse.Namespace) -> int:
    if args.action == "list":
        for item in connectors.list_connectors():
            state = "connected" if item["connected"] else "not connected"
            print(f"{item['target']:<12} {state:<14} {item['config_path']}")
        return 0
    if not args.target:
        print("error: target required for status/connect/disconnect/restore", file=sys.stderr)
        return 2
    try:
        if args.action == "status":
            print(json.dumps(connectors.status(args.target), indent=2))
            return 0
        result = getattr(connectors, args.action)(args.target)
    except connectors.ConnectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{result['action']} {result['target']}: {result['message']}")
    if result.get("backup_path"):
        print(f"backup: {result['backup_path']}")
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    from apex_harness import discovery

    return discovery.wizard(yes=args.yes, dry_run=args.dry_run, onboarding=args.onboarding)


def cmd_mcp_server(args: argparse.Namespace) -> int:
    from apex_harness.mcp_server import main as mcp_main

    return mcp_main(args.mcp_args)


def _print_app_result(result: dict) -> None:
    mode = f" [{result['mode']}]" if result.get("mode") else ""
    dry = " (dry run, nothing written)" if result.get("dry_run") else ""
    print(f"{result.get('action', '')} {result['app']}{mode}: {result.get('message', '')}{dry}")
    if result.get("diff"):
        print(result["diff"].rstrip("\n"))
    for item in result.get("files") or []:
        for key in ("backup_path", "pre_restore_copy"):
            if item.get(key):
                print(f"{key.replace('_', ' ')}: {item[key]}")
        if item.get("sha256"):
            print(f"sha256 {item['sha256']} verified={item.get('verified')}: {item.get('path')}")
    paste = result.get("copy_paste")
    if paste:
        print("paste into the app's own settings:")
        print(paste if isinstance(paste, str) else json.dumps(paste, indent=2))
    for label in ("warnings", "next_steps"):
        for line in result.get(label) or []:
            print(f"{label[:-1].replace('_', ' ')}: {line}")


def cmd_app(args: argparse.Namespace) -> int:
    """connect / disconnect / restore / probe / status for one app, on the v2 connectors."""
    try:
        if args.command == "status":
            print(json.dumps(connectors.status_app(args.app, args.mode), indent=2))
            return 0
        if args.command == "probe":
            report_ = connectors.probe(args.app, args.mode, base_url=args.base_url)
            print(json.dumps(report_, indent=2))
            return 0 if report_.get("protocol_ok") else 1
        if args.command == "restore":
            result = connectors.restore_app(args.app, args.mode, backup=args.backup, dry_run=args.dry_run)
        else:
            result = getattr(connectors, f"{args.command}_app")(args.app, args.mode, dry_run=args.dry_run)
    except connectors.ConnectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_app_result(result)
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    from apex_harness import discovery

    if not args.yes:
        print(discovery.EXPLANATION)
        print("Nothing was scanned. Re-run with --yes to allow the read-only scan.")
        return 0
    found = discovery.discover(consent=True)
    print(json.dumps(found, indent=2) if args.json else discovery.render_discovery(found))
    return 0


def cmd_watchdog(args: argparse.Namespace) -> int:
    from apex_harness.watchdog import WatchdogGuard

    process = None
    if args.pid is not None:
        import psutil

        process = psutil.Process(args.pid)
    guard = WatchdogGuard(process=process)
    if args.check:
        print(json.dumps(guard.tick().to_dict(), ensure_ascii=True))
        return 0
    try:
        while True:
            print(json.dumps(guard.tick().to_dict(), ensure_ascii=True), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


def cmd_pager(args: argparse.Namespace) -> int:
    from apex_harness.context_pager import edit_verify, ledger, pager

    if args.pager_command in ("index", "select"):
        root = resolve_path(args.path)
    if args.pager_command == "index":
        index_path = resolve_path(args.index) if args.index else pager.default_index_path(root)
        index = pager.index_repository(root, index_path=index_path, force=args.force)
        payload = {
            "index": str(index_path),
            "files": len(index["files"]),
            "symbols": sum(len(record["symbols"]) for record in index["files"].values()),
        }
        if args.full:
            payload["entries"] = index
        print(json.dumps(payload, indent=2))
        return 0
    if args.pager_command == "plan":
        plan = pager.plan_context(
            resolve_path(args.path), args.query, mode=args.ctx_mode,
            hot_window_tokens=args.hot_window_tokens, backend_ctx_tokens=args.backend_ctx)
        print(json.dumps(plan, indent=2))
        return 0
    if args.pager_command == "select":
        index_path = resolve_path(args.index) if args.index else pager.default_index_path(root)
        index = pager.load_index(index_path)
        print(json.dumps(pager.selection_payload(index, args.query, args.budget_tokens), indent=2))
        return 0
    if args.pager_command == "ledger":
        ledger_path = resolve_path(args.ledger)
        if args.ledger_command == "show":
            entries = [entry.to_dict() for entry in ledger.read_ledger(ledger_path)]
            print(json.dumps(entries, indent=2))
            return 0
        entry = ledger.append_entry(ledger_path, args.section, args.text)
        print(json.dumps(entry.to_dict(), indent=2))
        return 0
    if args.pager_command == "verify":
        context = Path(args.context).read_text(encoding="utf-8")
        verdict = edit_verify.verify_edit(
            context, args.replacement, args.continuation, max_draft=args.max_draft
        )
        print(json.dumps(verdict.to_dict(), indent=2))
        return 0 if verdict.accepted else 1
    return 2


def cmd_meta(args: argparse.Namespace) -> int:
    from apex_harness import meta_loop

    if not args.real and not args.dry_run:
        print(
            "error: choose --real (measure the backend) or --dry-run (synthetic verifier)",
            file=sys.stderr,
        )
        return 2
    if args.real:
        verifier = meta_loop.RealVerifier()
        print("verifier: real (pytest + swarm tok/s; unmeasurable metrics stay None)")
    else:
        verifier = meta_loop.synthetic_verifier
        print(
            "verifier: synthetic (deterministic toy metrics for --dry-run; "
            "no model, GPU or pytest is run)"
        )
    loop = meta_loop.MetaLoop()
    summary = loop.run(verifier, rounds=args.rounds, max_flat=args.max_flat)
    for entry in summary["round_log"]:
        metrics = entry["metrics"]
        patch = json.dumps(entry["mutation"], sort_keys=True)
        print(
            f"round {entry['round']}: {entry['decision']:<11} "
            f"tok_s={metrics.get('tok_s')} mutation={patch} ({entry['reason']})"
        )
    print(
        f"done: {summary['rounds']} rounds, {summary['kept']} kept, "
        f"{summary['rolled_back']} rolled back, stop={summary['stop_reason']}"
    )
    print(f"best config: {json.dumps(summary['best_config'], sort_keys=True)}")
    if summary["artifact"]:
        print(f"ledger: {summary['ledger']}")
        print(f"artifact: {summary['artifact']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apex", description="Apex harness CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    from apex_harness.governance.cli import register as register_governance
    from apex_harness.setup_wizard import register as register_setup
    from apex_harness.agent.entry import register as register_agent
    from apex_harness.agent.openbook import register as register_openbook
    from apex_harness.agent.solve import register as register_solve
    from apex_harness.model3d import register as register_model3d
    from apex_harness.mcp_tools.jobs.cli import register as register_jobs
    from apex_harness.pool import register as register_pool
    from apex_harness.research import add_parser as register_research
    from apex_harness.sites import register as register_sites
    from apex_harness.swarm.cli import add_parser as register_swarm
    from apex_harness.swarm.team_cli import add_parser as register_team
    from apex_harness.vault.cli import register as register_vault
    from apex_harness.workflows.cli import register as register_workflow

    for register in (
        register_governance, register_vault, register_jobs, register_workflow, register_pool, register_agent, register_solve, register_openbook, register_model3d,
        register_research, register_swarm, register_team, auth.register, register_sites, register_setup,
    ):
        register(sub)

    p_models = sub.add_parser("models", help="list the model registry")
    p_models.set_defaults(func=cmd_models)

    p_doctor = sub.add_parser("doctor", help="check local runtime prerequisites")
    p_doctor.add_argument("--model", default=str(DEFAULT_MODEL), help="GGUF model file to check")
    p_doctor.add_argument("--min-free-gb", type=float, default=5.0, help="minimum free GiB on the model drive")
    p_doctor.add_argument(
        "--deep",
        action="store_true",
        help="also check every backend, connector status, registry validity and runtime artifacts",
    )
    p_doctor.add_argument("--profile", choices=sorted(serve_profiles.PROFILES), default=None,
                          help="with --deep: judge the pre-flight against this profile's VRAM and RAM budget")
    p_doctor.set_defaults(func=cmd_doctor)

    p_bench = sub.add_parser("bench", help="measure 1M generation against a running server")
    p_bench.add_argument("--port", type=int, default=8087, help="llama-server port")
    p_bench.add_argument("--tag", default="run", help="tag for the result file")
    p_bench.set_defaults(func=cmd_bench)

    p_pull = sub.add_parser("pull", help="download a model variant from Hugging Face")
    p_pull.add_argument("model_id", help="registry id, e.g. qwen4-35b-a3b")
    p_pull.add_argument("--variant", default=None, help="variant name, default the first one listed")
    p_pull.add_argument("--dir", default="tools/models", help="download directory")
    p_pull.add_argument("--allow-large", action="store_true", help="permit a download over 10 GiB")
    p_pull.set_defaults(func=cmd_pull)

    p_serve = sub.add_parser("serve", help="print (or with --run start) an inference backend's serve command")
    p_serve.add_argument("--model", default=None, help=f"GGUF model file, default {DEFAULT_MODEL.name} (a mode may set its own)")
    p_serve.add_argument("--port", type=int, default=8080, help="engine port (the gateway's default upstream)")
    p_serve.add_argument("--ctx", type=int, default=None, help="context length, default 1048576 (a mode/profile sets its own)")
    p_serve.add_argument("--slots", type=int, default=None, help="parallel decode slots, default 1 (a mode/profile sets its own)")
    preset = p_serve.add_mutually_exclusive_group()
    preset.add_argument("--mode", choices=sorted(serve_profiles.MODES), default=None,
                        help="raw-1m: fill the full 1M context; fast-coding: PolyStrata, 4 streams of 32K "
                             "with the virtualized 1M pager as the long-context fallback; "
                             "fast: Cascade-3 30B, one stream, 32K window, the fastest unpruned mode; "
                             "resident-full: unpruned Qwen4 35B, one stream, 32K window; resident-128k: the same with a 128K window; "
                             "resident-edit: pruned model in VRAM, fast only when the output repeats the prompt; "
                             "resident-write: the same model with a DFlash2 drafter, for new text")
    preset.add_argument("--profile", choices=sorted(serve_profiles.PROFILES), default=None,
                        help="hardware preset: 4gb-vram (<= 3.5 GiB VRAM, host KV tier, virtual 1M) or 6gb-vram")
    p_serve.add_argument("--run", action="store_true", help="actually start the server")
    p_serve.add_argument("--log", default=None, help="with --run: write the engine's output to this file, and return when the engine is ready")
    p_serve.add_argument("--supervise", action="store_true",
                         help="with --run: stay attached, restart on crash, enforce RAM/VRAM/temperature policy")
    p_serve.add_argument("--interval", type=float, default=5.0, help="supervisor tick seconds")
    p_serve.add_argument("--backend", default="auto",
                         choices=["auto", "llama", "mantissa", "polystrata", "strata", "betelgeuse",
                                  "magnitude", "pithos", "deimos", "vllm"],
                         help="auto picks a detected engine with a real launch command, "
                              "preferring one measured on this host")
    p_serve.set_defaults(func=cmd_serve)

    p_serve_api = sub.add_parser(
        "serve-api", help="run the OpenAI/Anthropic compatible API server"
    )
    p_serve_api.add_argument("--host", default="127.0.0.1", help="bind host")
    p_serve_api.add_argument("--port", type=int, default=8081, help="bind port")
    p_serve_api.add_argument(
        "--backend", default=None, help="engine base URL (default http://127.0.0.1:8080)"
    )
    p_serve_api.add_argument(
        "--ollama-port", type=int, default=None, const=11434, nargs="?",
        help="also listen on the Ollama port (11434 when given without a value) for Ollama-native apps",
    )
    p_serve_api.add_argument(
        "--model-file", default=str(DEFAULT_MODEL), help="GGUF the engine serves (its quant tag picks sampling defaults)"
    )
    p_serve_api.set_defaults(func=cmd_serve_api)

    p_connectors = sub.add_parser(
        "connectors", help="connect/disconnect/restore coding-harness configs"
    )
    p_connectors.add_argument(
        "action", choices=["list", "status", "connect", "disconnect", "restore"]
    )
    p_connectors.add_argument(
        "target", nargs="?", choices=list(connectors.CONNECTOR_IDS)
    )
    p_connectors.set_defaults(func=cmd_connectors)

    p_wizard = sub.add_parser(
        "wizard", help="opt-in discovery of local coding harnesses and guided connect"
    )
    p_wizard.add_argument(
        "--yes", action="store_true", help="connect the recommended connectors without asking"
    )
    p_wizard.add_argument(
        "--dry-run", action="store_true", help="print the plan and write nothing"
    )
    p_wizard.add_argument(
        "--onboarding", choices=["customized", "chief-of-staff"], default=None,
        help="customized: choose a mode per app; chief-of-staff: frontier apps keep their own "
             "login and call Apex through MCP",
    )
    p_wizard.set_defaults(func=cmd_wizard)

    p_discover = sub.add_parser("discover", help="report installed AI apps and their connection state (opt-in)")
    p_discover.add_argument("--yes", action="store_true", help="consent to the read-only scan")
    p_discover.add_argument("--json", action="store_true", help="print the raw report")
    p_discover.set_defaults(func=cmd_discover)

    for name, text in (("connect", "point an app at Apex (timestamped backup first)"),
                       ("disconnect", "remove only what connect added"),
                       ("restore", "put an app's config backup back, SHA-256 verified"),
                       ("probe", "send one request in the protocol the app will use"),
                       ("status", "show an app's connection state")):
        p_app = sub.add_parser(name, help=text)
        p_app.add_argument("app", choices=connectors.APP_IDS)
        p_app.add_argument("--mode", default=None, help="connection mode, default the app's recommended one")
        if name in ("connect", "disconnect", "restore"):
            p_app.add_argument("--dry-run", action="store_true", help="show the diff, write nothing")
        if name == "restore":
            p_app.add_argument("--backup", default=None, help="newest (default), oldest, or a backup file name")
        if name == "probe":
            p_app.add_argument("--base-url", default=connectors.API_BASE, help="gateway base URL")
        p_app.set_defaults(func=cmd_app)

    p_ui = sub.add_parser("ui", help="serve the web UI on port 8088")
    p_ui.add_argument("--host", default="127.0.0.1", help="bind host")
    p_ui.add_argument("--port", type=int, default=8088, help="bind port")
    p_ui.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p_ui.add_argument("--workspace", help="folder that the agent on the Chat page works in (default: APEX_WORKSPACE; "
                      "without a folder the page is a plain chat)")
    p_ui.set_defaults(func=cmd_ui)

    p_mcp = sub.add_parser(
        "mcp-server", help="run the MCP server for coding agents (stdio, or --transport http)",
        add_help=False,
    )
    p_mcp.add_argument("mcp_args", nargs=argparse.REMAINDER, help="passed to apex_harness.mcp_server (try --help)")
    p_mcp.set_defaults(func=cmd_mcp_server)

    p_watchdog = sub.add_parser(
        "watchdog", help="24/7 VRAM/thermal guard with idle KV shrink"
    )
    mode = p_watchdog.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="print one decision and exit")
    mode.add_argument("--run", action="store_true", help="loop until interrupted")
    p_watchdog.add_argument(
        "--interval", type=float, default=5.0, help="seconds between ticks"
    )
    p_watchdog.add_argument(
        "--pid", type=int, default=None, help="server process id to stop on a cap breach"
    )
    p_watchdog.set_defaults(func=cmd_watchdog)

    p_meta = sub.add_parser(
        "meta", help="self-recursing meta-optimization loop over runtime configs"
    )
    p_meta.add_argument("--rounds", type=int, default=8, help="maximum mutation rounds")
    p_meta.add_argument(
        "--max-flat", type=int, default=3, help="stop after this many rounds without a win"
    )
    meta_mode = p_meta.add_mutually_exclusive_group()
    meta_mode.add_argument(
        "--real", action="store_true", help="measure for real (pytest + swarm tok/s)"
    )
    meta_mode.add_argument(
        "--dry-run", action="store_true", help="use the synthetic deterministic verifier"
    )
    p_meta.set_defaults(func=cmd_meta)

    p_pager = sub.add_parser(
        "pager", help="context pager: symbol index, selection, ledger, edit verification"
    )
    pager_sub = p_pager.add_subparsers(dest="pager_command", required=True)

    p_pager_index = pager_sub.add_parser("index", help="index a repository into .apex/context_index.json")
    p_pager_index.add_argument("path", nargs="?", default=".", help="repository root")
    p_pager_index.add_argument("--index", default=None, help="index file (default <path>/.apex/context_index.json)")
    p_pager_index.add_argument("--force", action="store_true", help="rebuild every file")
    p_pager_index.add_argument("--full", action="store_true", help="include the full index in the output")
    p_pager_index.set_defaults(func=cmd_pager)

    p_pager_plan = pager_sub.add_parser("plan", help="plan the context for one request and say why")
    p_pager_plan.add_argument("path", help="repository root")
    p_pager_plan.add_argument("query", nargs="?", default="", help="what the request is about")
    p_pager_plan.add_argument("--ctx-mode", choices=["virtual-1m", "raw-1m"], default="virtual-1m",
                              help="virtual-1m: index plus a hot window; raw-1m: fill the engine's context")
    p_pager_plan.add_argument("--hot-window-tokens", type=int, default=32768, help="clamped to 32K-128K")
    p_pager_plan.add_argument("--backend-ctx", type=int, default=None, help="engine context length")
    p_pager_plan.set_defaults(func=cmd_pager)

    p_pager_select = pager_sub.add_parser("select", help="rank symbols and fit them into a token budget")
    p_pager_select.add_argument("query", help="symbol or path terms")
    p_pager_select.add_argument("path", nargs="?", default=".", help="repository root holding the index")
    p_pager_select.add_argument("--index", default=None, help="index file (default <path>/.apex/context_index.json)")
    p_pager_select.add_argument("--budget-tokens", type=int, default=8192, help="token budget, default 8192 (32 KiB)")
    p_pager_select.set_defaults(func=cmd_pager)

    p_pager_ledger = pager_sub.add_parser("ledger", help="read or append the memory ledger")
    ledger_sub = p_pager_ledger.add_subparsers(dest="ledger_command", required=True)
    p_ledger_show = ledger_sub.add_parser("show", help="print parsed ledger entries")
    p_ledger_show.add_argument("--ledger", default=".apex/memory_ledger.md", help="ledger file")
    p_ledger_show.set_defaults(func=cmd_pager)
    p_ledger_add = ledger_sub.add_parser("add", help="append an entry with a timestamp")
    p_ledger_add.add_argument("section", choices=["invariants", "gotchas", "decisions"])
    p_ledger_add.add_argument("text")
    p_ledger_add.add_argument("--ledger", default=".apex/memory_ledger.md", help="ledger file")
    p_ledger_add.set_defaults(func=cmd_pager)

    p_pager_verify = pager_sub.add_parser("verify", help="verify a proposed edit with the suffix drafter")
    p_pager_verify.add_argument("context", help="file holding the code buffer before the edit")
    p_pager_verify.add_argument("replacement", help="replacement text at the edit point")
    p_pager_verify.add_argument("continuation", help="tokens expected after the edit")
    p_pager_verify.add_argument("--max-draft", type=int, default=8, help="maximum drafted tokens")
    p_pager_verify.set_defaults(func=cmd_pager)

    def _cmd_hw_probe(args: argparse.Namespace) -> int:
        from profiler.hw_probe import main as hw_main

        argv = ["--out", str(args.out)]
        return hw_main(argv)

    p_hw = sub.add_parser("hw-probe", help="report GPU, RAM, CUDA and free disk space, and suggest VRAM and RAM budgets")
    p_hw.add_argument("--out", default="hardware_profile.json", help="output JSON path")
    p_hw.set_defaults(func=_cmd_hw_probe)

    def _cmd_tabular_rank(args: argparse.Namespace) -> int:
        try:
            from apex_harness.workflows.kumo_tabular import (
                KumoTabularClassifier,
                KumoTabularConfig,
                rank_meta_harness_proposals,
            )
        except ImportError as exc:
            raise SystemExit(f'tabular-rank needs more packages: python -m pip install -e ".[tabular]" ({exc.name} is missing)') from exc

        proposals = json.loads(Path(args.proposals_json).read_text(encoding="utf-8"))
        if not isinstance(proposals, list):
            raise SystemExit("proposals_json must hold a JSON array of config objects")
        clf = KumoTabularClassifier(KumoTabularConfig(backend=args.backend))
        ranked = rank_meta_harness_proposals(args.candidates_dir, proposals, classifier=clf)
        print(json.dumps(ranked, indent=2))
        return 0

    p_tab = sub.add_parser("tabular-rank", help="rank Meta-Harness config proposals using Kumo Tabular (CPU)")
    p_tab.add_argument("candidates_dir", help="directory containing candidate config.json and metrics.json")
    p_tab.add_argument("proposals_json", help="JSON file containing a list of proposal objects")
    p_tab.add_argument("--backend", default="auto", choices=["auto", "kumo_sdm_local", "sklearn_fallback"])
    p_tab.set_defaults(func=_cmd_tabular_rank)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except auth.AuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

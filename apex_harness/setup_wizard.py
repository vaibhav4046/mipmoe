"""`apex setup`: from a fresh install to a first answer. `apex start`: the one step after that, and the first step too.

`start` says what is missing, runs setup when it must, and opens the chat page for one folder. Each step looks at what is there first, so it is safe to run setup twice, or again after a failed download. It asks before
each download and names the size.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import engine_release, registry
from .daemon import profiles

GIB = 2**30
SPARE_DISK_GIB = 2.0
ENGINE_PORT, API_PORT, UI_PORT = 8080, 8081, 8088
LOAD_TIMEOUT_S = 900.0
MIN_DRIVER = 580            # CUDA 13
MIN_COMPUTE = 7.5           # the oldest cards the prebuilt engine is compiled for (GTX 16 and RTX 20)
SMALL_VRAM_GIB = 5.5
MAX_CHOICES = 4
MEASURED_ON = "measured on a laptop with an RTX 3050 6 GB and 16 GB of RAM"
QUESTION = "What is the capital of France? Answer with one short sentence."
AGAIN = "To try again, double-click Start-Apex.cmd (or run `apex setup`): it continues where it stopped."


class Stop(RuntimeError):
    """Setup cannot go on. The text says what to do next."""


@dataclass(frozen=True)
class Machine:
    ram_gib: float
    disk_free_gib: float
    gpu: str | None = None
    vram_gib: float = 0.0
    driver: str = ""
    compute: float = 0.0


@dataclass(frozen=True)
class Choice:
    model_id: str
    name: str
    variant: str
    size_gib: float
    tok_s: float | None
    local: bool
    path: Path
    files: tuple = ()      # every file of a split model, as the repository names it

    def line(self) -> str:
        speed = f"{self.tok_s:g} tokens per second" if self.tok_s else "speed not measured"
        return f"{self.name} ({self.variant}), {self.size_gib:.1f} GiB, {speed}{', already downloaded' if self.local else ''}"


# --- questions ----------------------------------------------------------------------------------------------------------


def _interactive() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def _ask(question: str, args: argparse.Namespace) -> bool:
    if args.yes:
        print(f"{question} yes (--yes)")
        return True
    if not _interactive():
        print(f"{question} no (nobody can answer here; --yes accepts)")
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _progress(label: str):
    last = [-1]

    def show(done: int, total: int | None) -> None:
        step = done * 100 // total if total else done // (50 * 2**20)
        if step != last[0]:
            last[0] = step
            text = f"{step}%" if total else f"{done / 2**20:.0f} MiB"
            print(f"\r{label}: {text}", end="\n" if total and done >= total else "", flush=True)
    return show


# --- what is here -------------------------------------------------------------------------------------------------------


def look(models_dir: Path = registry.MODELS_DIR, run=subprocess.run) -> Machine:
    import psutil

    folder = next(p for p in (models_dir, *models_dir.parents) if p.is_dir())
    ram, disk = psutil.virtual_memory().total / GIB, shutil.disk_usage(folder).free / GIB
    try:
        out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=20).stdout
        name, memory, driver, compute = (part.strip() for part in out.splitlines()[0].rsplit(",", 3))
        return Machine(ram, disk, name, float(memory) / 1024, driver, float(compute))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return Machine(ram, disk)


def _print_machine(machine: Machine) -> None:
    if machine.gpu is None:
        print("GPU:  no NVIDIA card found. The engine then uses the processor only. That is slow, and we have not measured it.")
    else:
        print(f"GPU:  {machine.gpu}, {machine.vram_gib:.1f} GiB, driver {machine.driver}")
        if machine.compute < MIN_COMPUTE:
            print("      This card is too old for the prebuilt engine, which needs a GTX 16, an RTX 20 or newer. The processor does the work.")
        elif machine.driver.split(".")[0].isdigit() and int(machine.driver.split(".")[0]) < MIN_DRIVER:
            print(f"      The engine needs driver {MIN_DRIVER} or newer. Update it first: https://www.nvidia.com/drivers")
    print(f"RAM:  {machine.ram_gib:.1f} GiB")
    print(f"Disk: {machine.disk_free_gib:.0f} GiB free")


def choices(machine: Machine, models_dir: Path = registry.MODELS_DIR, path: Path = registry.REGISTRY) -> list[Choice]:
    """Models that fit, measured ones first and fastest first. A speed is shown only for the file that was measured."""
    from .pool.catalog import Profile, fit_variant, load_catalog

    vram = machine.vram_gib
    key = "4gb" if vram < SMALL_VRAM_GIB else "6gb" if vram < 7.5 else "8gb"
    profile = Profile("this computer", vram, machine.ram_gib, key if vram else None)
    raw = {entry["id"]: entry for entry in registry.load(path, models_dir)["models"]}
    found = []
    for model in load_catalog(path):
        fit = fit_variant(model, profile)
        if fit is None or (fit.fit_class == "ssd-paged" and fit.basis != "benchmark"):
            continue
        variants = raw[model.id]["variants"]
        # the first file of a measured model is the one that was measured, and the one that the presets use
        variant = variants[0] if model.speed_measured else next(v for v in variants if v["name"] == fit.variant)
        if registry.variant_files(variant):
            found.append(Choice(model.id, model.name, variant["name"], variant["size_gib"], model.tok_s, bool(variant["local"]),
                                registry.local_path(registry.variant_files(variant)[0], models_dir), tuple(registry.variant_files(variant))))
    # A small model is the quickest, but weaker: it comes first only where the card is too small for the others.
    later = {name for name, entry in raw.items() if entry.get("light") and vram >= SMALL_VRAM_GIB}
    return sorted(found, key=lambda c: (c.tok_s is None, c.model_id in later, -(c.tok_s or 0), c.size_gib))


# --- steps --------------------------------------------------------------------------------------------------------------


def _engine() -> tuple[str | None, str | None]:
    """(the engine to use, one that is there and is not used)."""
    from .backends import LlamaBackend

    ready = LlamaBackend().detect()
    if ready and ready == shutil.which("llama-server") and not os.environ.get("APEX_LLAMA_BIN"):
        return None, ready
    return ready, None


def _get_engine(machine: Machine, args: argparse.Namespace) -> None:
    ready, other = _engine()
    if other:
        print(f"Engine: {other} is not used, because another build does not know all of our options. APEX_LLAMA_BIN names one to use.")
    if ready:
        print(f"Engine: {ready}")
    else:
        try:
            item = engine_release.asset()
        except engine_release.DownloadError as exc:
            raise Stop("the engine (the program that runs the model) is not on this computer, and Apex cannot download it: "
                       f"{exc}.\nWhat to do: build the engine once with the four commands in README.md (you need Git, the NVIDIA CUDA "
                       f"Toolkit and Visual Studio 2022 Build Tools). {AGAIN}") from exc
        size = f"{item.size_bytes / 2**20:.0f} MiB" if item.size_bytes else "size unknown"
        if args.dry_run:
            print(f"Engine: would download {item.file} ({size})")
            return
        if not _ask(f"Download the engine ({item.file}, {size})?", args):
            raise Stop(f"setup needs the engine. {AGAIN} Or {engine_release.BUILD_HINT}.")
        ready = engine_release.install_engine(_progress("engine"))
        print(f"Engine: {ready}")
    if Path(ready) == engine_release.installed_binary() and machine.gpu and machine.compute >= MIN_COMPUTE:
        _get_nvidia(args)


def _get_nvidia(args: argparse.Namespace) -> None:
    if engine_release.nvidia_dirs() is not None:
        return
    if args.dry_run:
        print("NVIDIA libraries: would download them from PyPI (about 420 MiB), because the CUDA Toolkit 13 is not installed")
        return
    files = engine_release.nvidia_files()
    size = sum(f["size"] for f in files) / 2**20
    print("The engine needs NVIDIA's CUDA libraries for the graphics card. They come from NVIDIA's own packages on pypi.org, under "
          "NVIDIA's licence: https://docs.nvidia.com/cuda/eula/index.html")
    if not _ask(f"Download them ({size:.0f} MiB)?", args):
        raise Stop(f"without these libraries the engine cannot use the graphics card. {AGAIN} "
                   "Or install the NVIDIA CUDA Toolkit 13: https://developer.nvidia.com/cuda-downloads")
    engine_release.install_nvidia(files, _progress("NVIDIA libraries"))


def _pick(machine: Machine, args: argparse.Namespace) -> Choice:
    fitting = choices(machine)
    if args.model:
        wanted = next((c for c in fitting if c.model_id == args.model), None)
        if wanted is None:
            raise Stop(f"{args.model} is not in the list for this computer. These fit: {', '.join(c.model_id for c in fitting) or 'none'}")
        return wanted
    if not fitting:
        raise Stop("no model in our list fits this computer. `apex pool fit` shows the sizes")
    short = fitting[:MAX_CHOICES]
    print(f"\nModels that fit. Speeds are {MEASURED_ON}; another computer gives other speeds.")
    for number, choice in enumerate(short, 1):
        print(f"  {number}. {choice.line()}")
    if args.yes or args.dry_run or not _interactive():
        return short[0]
    answer = input(f"Which one? [1-{len(short)}, Enter for 1] ").strip() or "1"
    if not answer.isdigit() or not 1 <= int(answer) <= len(short):
        raise Stop(f"{answer!r} is not a number from 1 to {len(short)}. Run setup again.")
    return short[int(answer) - 1]


def _get_model(choice: Choice, machine: Machine, args: argparse.Namespace) -> None:
    from . import cli

    if choice.local:
        print(f"Model: {choice.path.name} is here")
        return
    here = registry.on_disk(choice.files or [{"path": choice.path.name}], choice.path.parent) / GIB      # a stopped download continues
    if machine.disk_free_gib < choice.size_gib - here + SPARE_DISK_GIB:
        raise Stop(f"{choice.name} needs {choice.size_gib - here + SPARE_DISK_GIB:.0f} GiB of free disk space, and {machine.disk_free_gib:.0f} GiB is free. "
                   "Free some space or choose a smaller model with --model, then run setup again")
    if args.dry_run:
        print(f"Model: would download {choice.line()}")
        return
    if not _ask(f"Download {choice.name} ({choice.size_gib:.1f} GiB)?", args):
        raise Stop(f"setup needs a model. {AGAIN}")
    try:
        code = cli.main(["pull", choice.model_id, "--variant", choice.variant, "--dir", str(choice.path.parent), "--allow-large"])
    except Exception as exc:    # the download library raises many kinds of errors, and each one means the same here
        raise Stop(f"the download of {choice.name} stopped: {type(exc).__name__}: {str(exc)[:300]}. Check the network. {AGAIN}") from exc
    if code:
        raise Stop(f"the download of {choice.name} failed, see the message above. {AGAIN}")


def serve_args(path: Path, vram_gib: float) -> list[str]:
    """The `serve` options for a model file: its own preset, or the general one for its card."""
    from . import cli

    own = next((name for name, p in profiles.MODES.items() if p.model and Path(p.model).name == path.name), None)
    if not own and path.name in _library_files():
        # the longer list and added models: the engine fits the layers to the card, the tuned presets would not
        return ["--ctx", "16384", "--model", str(path)]
    preset = ["--profile", "4gb-vram"] if vram_gib < SMALL_VRAM_GIB and own != "light" else ["--mode", own or "resident-full"]
    return [*preset, *([] if path == cli.DEFAULT_MODEL else ["--model", str(path)])]


def _library_files() -> set[str]:
    """The first file names of the models of the longer list and of those added by address."""
    data = registry.load()
    entries = [*(data.get("more") or {}).get("entries", []), *registry.added()]
    return {Path(registry.variant_files(v)[0]["path"]).name for e in entries for v in e["variants"]}


def _answers(port: int) -> bool:
    import httpx

    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=3.0, trust_env=False).status_code == 200
    except httpx.HTTPError:
        return False


def _is_engine(port: int) -> bool:
    """A llama-server, not some other program with a /health page: chats must not go to a stranger.

    /health is the one page that an engine with a key gives without it, and no key is sent here.
    """
    import httpx

    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=3.0, trust_env=False).headers.get("server") == "llama.cpp"
    except httpx.HTTPError:
        return False


def _port_free(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(2.0)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _start_engine(path: Path, vram_gib: float) -> None:
    from . import cli

    if _answers(ENGINE_PORT) and _is_engine(ENGINE_PORT):
        print(f"An engine runs already on port {ENGINE_PORT}. Setup uses it.")
        return
    if not _port_free(ENGINE_PORT):
        raise Stop(f"another program uses port {ENGINE_PORT}. Close it (or restart the computer), then start Apex again")
    log = engine_release.home() / "engine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("\nStarting the engine. This takes one to two minutes.", flush=True)
    with contextlib.redirect_stdout(io.StringIO()) as printed:     # `serve` prints its long command; errors still show
        code = cli.main(["serve", *serve_args(path, vram_gib), "--backend", "llama", "--run", "--log", str(log)])
    _remember_engine(printed.getvalue())
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while not code and not _answers(ENGINE_PORT):
        if time.monotonic() > deadline:
            code = 1
        time.sleep(1.0)
    if code:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:] if log.is_file() else []
        raise Stop("the engine did not start. Close other programs that use the graphics card or a lot of memory, then start Apex again.\n"
                   f"The last lines of {log}:\n  " + "\n  ".join(tail))


def _remember_engine(printed: str) -> None:
    """Which process we started, so that only that one is ever stopped."""
    import psutil

    if found := re.search(r"^started PID (\d+)", printed, re.M):
        with contextlib.suppress(psutil.Error):
            _save(engine=[int(found[1]), psutil.Process(int(found[1])).create_time()])


def own_engine():
    """The running engine that Apex started (a psutil.Process), or None."""
    import psutil

    try:
        pid, created = _read_saved()["engine"]
        process = psutil.Process(pid)
        return process if abs(process.create_time() - created) < 1.0 else None     # a number is used again
    except (KeyError, TypeError, ValueError, psutil.Error):
        return None


def _first_answer() -> str:
    from .agent.client import ENGINE_URL, ChatError, HttpChatClient, reply_message, reply_text

    async def ask() -> dict:
        return await HttpChatClient(ENGINE_URL, timeout=600.0)({"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 1024})

    started = time.monotonic()
    try:
        reply = asyncio.run(ask())
        text = reply_text(reply) or str(reply_message(reply).get("reasoning_content") or "").strip()
    except ChatError as exc:
        raise Stop(f"the engine runs but does not answer: {exc}. Restart the computer, then start Apex again") from exc
    if not text:
        raise Stop("the engine gave an empty answer. Stop it, then run setup again and choose another model")
    print(f"Test question: {QUESTION}\nAnswer after {time.monotonic() - started:.0f} s: {text[:200]}")
    return text


# --- start menu ----------------------------------------------------------------------------------------------------------

_SHORTCUT = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:APEX_LNK); $s.TargetPath = $env:APEX_PY; "
             "$s.Arguments = $env:APEX_ARGS; $s.WorkingDirectory = $env:USERPROFILE; $s.Description = 'Start Apex'; $s.Save()")


def shortcut_path() -> Path | None:
    base = os.environ.get("APPDATA")
    return Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Apex.lnk" if sys.platform == "win32" and base else None


def _make_shortcut(args: argparse.Namespace) -> None:
    path = shortcut_path()
    if path is None or path.exists():
        return
    # --yes is about downloads: an entry in the Start menu needs its own word
    if not args.shortcut and (args.yes or not _ask("Add Apex to the Start menu?", args)):
        return
    launcher = Path(__file__).resolve().parents[1] / "Start-Apex.cmd"
    target, options = (str(launcher), "") if launcher.is_file() else (sys.executable, "-m apex_harness start")
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _SHORTCUT], capture_output=True, text=True, check=False,
                          env={**os.environ, "APEX_LNK": str(path), "APEX_PY": target, "APEX_ARGS": options})
    print(f"Start menu: added {path.name}. To remove it, delete {path}" if done.returncode == 0 else
          "The Start menu entry could not be made. To start Apex, double-click Start-Apex.cmd (or run `apex start`).")


# --- commands ----------------------------------------------------------------------------------------------------------


def _saved() -> Path:
    return engine_release.home() / "setup.json"


def _open_ui() -> int:
    from . import cli

    if _answers(UI_PORT):
        cli._open_page(UI_PORT)
        print(f"The Web UI runs already: http://127.0.0.1:{UI_PORT}/ui/")
        return 0
    ports = [port for port in (UI_PORT, API_PORT) if _port_free(port)]
    if UI_PORT not in ports:
        raise Stop(f"another program uses port {UI_PORT}. Close it (or restart the computer), then start Apex again")
    if API_PORT not in ports:
        print(f"Port {API_PORT} is in use, so connected tools keep using what runs there.")
    print(f"\nApex is ready. Apex opens in your browser now (http://127.0.0.1:{UI_PORT}/app).\n"
          f"API for other tools: http://127.0.0.1:{API_PORT}\n"
          "Keep this window open while you use Apex. To stop Apex, close this window or press Ctrl+C.", flush=True)
    return cli.run_servers("127.0.0.1", ports, UI_PORT)


def _setup(args: argparse.Namespace) -> int:
    from . import discovery

    machine = look()
    _print_machine(machine)
    print()
    _get_engine(machine, args)
    choice = _pick(machine, args)
    _get_model(choice, machine, args)
    if args.dry_run:
        print("Then: start the engine, ask one test question, offer to connect the coding tools, and open the Web UI.\nDry run: nothing changed.")
        return 0
    _save(model=str(choice.path), vram_gib=machine.vram_gib)
    _start_engine(choice.path, machine.vram_gib)
    _first_answer()
    if not args.no_connect:
        print()
        if discovery.wizard(yes=args.yes):
            print("Some tools could not be connected, see above. Try one again with: apex connect <tool>")
    _make_shortcut(args)
    if getattr(args, "then_start", False):
        return 0
    if args.no_ui:
        print("\nApex is ready. To open the chat page, double-click Start-Apex.cmd (or run `apex start`).")
        return 0
    _use_folder(None)
    return _open_ui()


def _read_saved() -> dict:
    try:
        saved = json.loads(_saved().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _save(**values) -> None:
    _saved().parent.mkdir(parents=True, exist_ok=True)
    _saved().write_text(json.dumps({**_read_saved(), **values}, indent=2), encoding="utf-8")


def _saved_model() -> tuple[Path, float] | None:
    saved = _read_saved()
    try:
        path, vram = Path(saved["model"]), float(saved["vram_gib"])
    except (KeyError, ValueError, TypeError):
        return None
    return (path, vram) if path.is_file() else None


def _folder_problem(folder: Path) -> str | None:
    if not folder.is_dir():
        return f"{folder} is not a folder."
    if engine_release.home().resolve().is_relative_to(folder):    # the agent reads its folder without a question
        return f"{folder} holds the key of Apex itself. Choose a folder that has only your work files."
    return None


def _use_folder(wanted: str | None) -> Path:
    """The folder that the agent on the chat page works in: the one that was named, the one from before, or one to choose."""
    default = engine_release.home().parent / "Apex"
    named = wanted or os.environ.get("APEX_WORKSPACE") or _read_saved().get("folder")
    if named and (wanted or Path(named).is_dir()):
        folder = Path(named).expanduser().resolve()
        if problem := _folder_problem(folder):
            raise Stop(f"{problem} Drag another folder onto Start-Apex.cmd (or run `apex start FOLDER`).")
    else:
        print("\nApex works with the files of one folder. It reads them, and it asks you before it changes one.")
        while True:
            answer = ""
            if _interactive():
                answer = input(f"Drag a folder onto this window and press Enter, or press Enter for {default}: ").strip().strip("\"'")
            folder = Path(answer or default).expanduser().resolve()
            if not answer:
                folder.mkdir(parents=True, exist_ok=True)
            if not (problem := _folder_problem(folder)):
                break
            if not answer:
                raise Stop(f"{problem} Drag a folder onto Start-Apex.cmd (or run `apex start FOLDER`).")
            print(problem)
    _save(folder=str(folder))
    os.environ["APEX_WORKSPACE"] = str(folder)
    print(f"Folder: {folder}\n  To use another folder, drag it onto Start-Apex.cmd (or run `apex start FOLDER`).")
    return folder


def _missing() -> list[str]:
    """What stands between this computer and a first answer, in plain words."""
    if _answers(ENGINE_PORT):
        return []
    missing = [] if _engine()[0] else ["the engine (the program that runs the model)"]
    return missing if _saved_model() else [*missing, "a model"]


def _start(args: argparse.Namespace) -> int:
    if not _answers(UI_PORT):
        _use_folder(args.folder)        # first, so that nobody has to come back after a long load
    elif args.folder:
        print("Apex runs already, with the folder that it started with. To change it, close the other Apex window and start again.")
    if missing := _missing():
        print(f"\nNot on this computer yet: {' and '.join(missing)}. Setup runs now. It asks before each download.\n")
        code = _setup(argparse.Namespace(yes=False, model=None, no_connect=True, no_ui=True, shortcut=False, dry_run=False,
                                         then_start=True))
        if code:
            return code
    elif saved := _saved_model():
        _start_engine(*saved)
    return _open_ui()


def _guarded(command):
    def run(args: argparse.Namespace) -> int:
        try:
            return command(args)
        except (Stop, engine_release.DownloadError) as exc:
            print(f"\nerror: {exc}", file=sys.stderr)
            return 1
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Start Apex again to continue.", file=sys.stderr)
            return 130
    return run


def register(subparsers) -> None:
    p = subparsers.add_parser("setup", help="get the engine and a model, test them, and connect your coding tools")
    p.add_argument("--yes", action="store_true", help="accept every question: downloads and connecting tools (backups are made)")
    p.add_argument("--model", default=None, help="model id from `apex models`, instead of a question")
    p.add_argument("--no-connect", action="store_true", help="do not look for coding tools")
    p.add_argument("--no-ui", action="store_true", help="stop after the test; do not open the Web UI")
    p.add_argument("--shortcut", action="store_true", help="Windows: add a Start menu entry without a question")
    p.add_argument("--dry-run", action="store_true", help="show what setup would do and change nothing")
    p.set_defaults(func=_guarded(_setup))
    s = subparsers.add_parser("start", help="one step: set up what is missing, start Apex and open the chat page")
    s.add_argument("folder", nargs="?", help="the folder that the agent works in (default: the one from before, or a question)")
    s.set_defaults(func=_guarded(_start))

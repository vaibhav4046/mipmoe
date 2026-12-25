"""One-click setup with fakes and a server on this computer: no real download, no engine start, no real settings."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from apex_harness import cli, discovery, engine_release, registry, setup_wizard
from apex_harness.engine_release import Asset, DownloadError
from apex_harness.setup_wizard import Machine
from scripts import pack_engine

LAPTOP = Machine(15.7, 200.0, "NVIDIA GeForce RTX 3050 6GB Laptop GPU", 6.0, "621.40", 8.6)
SERVER_NAME = "llama-server.exe" if sys.platform == "win32" else "llama-server"


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    # as before the first release, so that no test can fetch the real file; the tests that need a file set their own
    monkeypatch.setattr(engine_release, "ASSETS", {key: Asset(item.file) for key, item in engine_release.ASSETS.items()})
    monkeypatch.setenv("APEX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("APEX_WORKSPACE", "")        # `start` sets it, and the change must not stay
    return tmp_path / "home" / ".apex"


def make_zip(files: dict[str, bytes], links: tuple[str, ...] = ()) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as bundle:
        for name, data in files.items():
            item = zipfile.ZipInfo("placeholder")
            item.filename = item.orig_filename = name       # ZipInfo() would clean the name
            if name in links:
                item.external_attr = (stat.S_IFLNK | 0o777) << 16
            bundle.writestr(item, data)
    return out.getvalue()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Files(BaseHTTPRequestHandler):
    content: dict[str, bytes] = {}
    ranges: list = []
    cut: int | None = None      # send only this many bytes, then close
    redirect: dict[str, str] = {}

    def do_GET(self) -> None:
        self.ranges.append(self.headers.get("Range"))
        if self.path in self.redirect:
            self.send_response(302)
            self.send_header("Location", self.redirect[self.path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = self.content.get(self.path)
        if data is None:
            self.send_error(404)
            return
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        body = data[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body if self.cut is None else body[: self.cut])

    def log_message(self, *_args) -> None:
        pass


@pytest.fixture
def web():
    Files.content, Files.ranges, Files.cut, Files.redirect = {}, [], None, {}
    server = HTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


# --- download -----------------------------------------------------------------------------------------------------------


def test_a_download_is_checked_and_not_repeated(web: str, tmp_path: Path) -> None:
    data = os.urandom(5000)
    Files.content["/a"] = data
    seen: list = []
    path = engine_release.download(f"{web}/a", tmp_path / "x" / "a.zip", digest(data), len(data), lambda *p: seen.append(p))
    assert path.read_bytes() == data and seen[-1] == (5000, 5000)
    engine_release.download(f"{web}/a", path, digest(data), len(data))
    assert len(Files.ranges) == 1


def test_a_wrong_hash_deletes_the_file(web: str, tmp_path: Path) -> None:
    Files.content["/a"] = b"not the engine"
    with pytest.raises(DownloadError, match="wrong SHA-256"):
        engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(b"the engine"))
    assert list(tmp_path.glob("a.zip*")) == []


def test_a_stopped_download_continues(web: str, tmp_path: Path) -> None:
    data = os.urandom(3 * 2**20)
    Files.content["/a"], Files.cut = data, 2**20
    with pytest.raises(DownloadError, match="it continues"):
        engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(data), len(data))
    have = (tmp_path / "a.zip.part").stat().st_size
    assert 0 < have <= 2**20
    Files.cut = None
    assert engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(data), len(data)).read_bytes() == data
    assert Files.ranges == [None, f"bytes={have}-"]


def test_a_bad_part_file_is_thrown_away(web: str, tmp_path: Path) -> None:
    data = b"0123456789" * 100
    Files.content["/a"] = data
    (tmp_path / "a.zip.part").write_bytes(b"x" * 100)
    with pytest.raises(DownloadError, match="SHA-256"):
        engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(data), len(data))
    assert engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(data), len(data)).read_bytes() == data


def test_a_file_that_is_too_large_stops_the_download(web: str, tmp_path: Path) -> None:
    Files.content["/a"] = b"x" * 5000
    with pytest.raises(DownloadError, match="larger than expected"):
        engine_release.download(f"{web}/a", tmp_path / "a.zip", digest(b""), 100)


def test_plain_http_to_another_host_is_refused_also_after_a_redirect(web: str, tmp_path: Path) -> None:
    Files.redirect["/a"] = "http://files.example/engine.zip"
    for url in ("http://files.example/engine.zip", f"{web}/a"):
        with pytest.raises(DownloadError, match="without encryption"):
            engine_release.download(url, tmp_path / "a.zip", digest(b""))


# --- unpack ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "../evil.txt", "a/../../evil.txt", "/etc/evil", "C:/evil.txt", "C:evil.txt", "..\\evil.txt", "a\\..\\..\\evil.txt", "\\\\host\\share\\evil",
    "file.txt:stream", "a\x00../evil", "a /evil", "evil.", "..",
])
def test_no_path_can_leave_the_folder(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "in" / "a.zip"
    archive.parent.mkdir()
    archive.write_bytes(make_zip({"good.txt": b"1", name: b"evil"}))
    with pytest.raises(DownloadError, match="unsafe path"):
        engine_release.unpack(archive, tmp_path / "out" / "engine")
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [archive]


def test_links_and_huge_archives_are_refused(tmp_path: Path, monkeypatch) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(make_zip({"link": b"/etc/passwd"}, links=("link",)))
    with pytest.raises(DownloadError, match="unsafe path"):
        engine_release.unpack(archive, tmp_path / "engine")
    archive.write_bytes(make_zip({"big": b"x" * 1000}))
    monkeypatch.setattr(engine_release, "MAX_UNPACKED", 999)
    with pytest.raises(DownloadError, match="larger than expected"):
        engine_release.unpack(archive, tmp_path / "engine")


def test_a_broken_archive_leaves_the_old_engine(tmp_path: Path) -> None:
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "old").write_text("works")
    (tmp_path / "a.zip").write_bytes(b"no zip")
    with pytest.raises(DownloadError, match="could not unpack"):
        engine_release.unpack(tmp_path / "a.zip", engine)
    assert (engine / "old").read_text() == "works" and sorted(p.name for p in tmp_path.iterdir()) == ["a.zip", "engine"]


# --- the engine and the NVIDIA libraries --------------------------------------------------------------------------------


@pytest.fixture
def published(web: str, monkeypatch) -> str:
    data = make_zip({SERVER_NAME: b"engine", "ggml-base.dll": b"x"})
    Files.content[f"/{engine_release.TAG}/engine.zip"] = data
    monkeypatch.setattr(engine_release, "ASSETS", {engine_release.platform_key(): Asset("engine.zip", digest(data), len(data))})
    return web


def test_the_engine_is_installed_and_found(published: str, home: Path, monkeypatch) -> None:
    assert engine_release.installed_binary() is None
    path = engine_release.install_engine(base_url=published)
    assert path == home / "engine" / engine_release.TAG / SERVER_NAME == engine_release.installed_binary()
    assert list((home / "downloads").iterdir()) == []
    if os.name != "nt":
        assert os.access(path, os.X_OK)
    from apex_harness.backends import llama_backend

    monkeypatch.delenv("APEX_LLAMA_BIN", raising=False)
    monkeypatch.setattr(llama_backend, "ROOT", home / "nowhere")
    assert llama_backend.LlamaBackend().detect() == str(path)
    monkeypatch.setattr(cli, "DEFAULT_SERVER", home / "nowhere" / "llama-server.exe")
    assert cli.find_server_binary() == path


def test_without_a_release_setup_names_the_build_script(monkeypatch) -> None:
    monkeypatch.setattr(engine_release, "ASSETS", {engine_release.platform_key(): Asset("engine.zip")})
    with pytest.raises(DownloadError, match="no prebuilt engine is published yet.*build_llama_src"):
        engine_release.asset()
    monkeypatch.setattr(engine_release, "ASSETS", {})
    with pytest.raises(DownloadError, match="no prebuilt engine for.*build_llama_src"):
        engine_release.asset()


def test_a_deleted_release_names_the_build_script(published: str) -> None:
    Files.content.clear()
    with pytest.raises(DownloadError, match="does not exist: build it"):
        engine_release.install_engine(base_url=published)


def test_the_nvidia_libraries_come_from_pypi_into_a_private_folder(web: str, home: Path, monkeypatch) -> None:
    for name in [k for k in os.environ if k.startswith("CUDA_PATH")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH", "")
    if engine_release.nvidia_dirs() is not None:
        pytest.skip("this computer has the CUDA libraries in a system folder")
    tag = "win_amd64" if sys.platform == "win32" else "manylinux_x86_64"
    for package, version in engine_release.NVIDIA_PACKAGES:
        library = engine_release._blas_name() if package == "nvidia-cublas" else f"{package}.dll"
        wheel = make_zip({f"nvidia/cu13/bin/x86_64/{library}": b"library", "nvidia/include/x.h": b"header", f"{package}.dist-info/License.txt": b"licence"})
        Files.content[f"/{package}.whl"] = wheel
        Files.content[f"/{package}/{version}/json"] = json.dumps({"urls": [
            {"filename": "x-aarch64.whl", "url": "no", "size": 1, "digests": {"sha256": "no"}},
            {"filename": f"x-{tag}.whl", "url": f"{web}/{package}.whl", "size": len(wheel), "digests": {"sha256": digest(wheel)}}]}).encode()
    files = engine_release.nvidia_files(web)
    assert len(files) == 3
    engine_release.install_nvidia(files)
    assert engine_release.nvidia_files(web) == []
    dirs = engine_release.nvidia_dirs()
    assert len(dirs) == 3 and all(d.is_relative_to(home / "nvidia") for d in dirs)
    assert not list(home.rglob("*.h")) and len(list(home.rglob("License.txt"))) == 3
    binary = home / "engine" / engine_release.TAG / SERVER_NAME
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"")
    (value,) = engine_release.library_env(binary).values()
    assert value.split(os.pathsep) == [str(d) for d in dirs]
    assert engine_release.library_env("/usr/bin/llama-server") == {}


# --- setup -------------------------------------------------------------------------------------------------------------


def test_the_machine_without_an_nvidia_card(tmp_path: Path) -> None:
    def missing(*_a, **_k):
        raise FileNotFoundError

    machine = setup_wizard.look(tmp_path / "not" / "there", run=missing)
    assert machine.gpu is None and machine.ram_gib > 1 and machine.disk_free_gib > 0
    ok = setup_wizard.look(tmp_path, run=lambda *a, **k: subprocess.CompletedProcess(a, 0, "NVIDIA RTX 3050, 6144, 621.40, 8.6\nsecond, 1, 1, 1\n"))
    assert (ok.gpu, ok.vram_gib, ok.driver, ok.compute) == ("NVIDIA RTX 3050", 6.0, "621.40", 8.6)


def test_choices_show_only_measured_speeds(tmp_path: Path) -> None:
    found = setup_wizard.choices(LAPTOP, tmp_path)
    assert [c.model_id for c in found[:2]] == ["cascade3-30b-a3b", "qwen4-35b-a3b"]
    raw = {m["id"]: m for m in registry.load()["models"]}
    for choice in found:
        speed = raw[choice.model_id]["speed"]
        assert choice.tok_s == (speed["tok_s"] if speed["measured"] else None)
        assert ("not measured" in choice.line()) is (choice.tok_s is None)
    # 21.8 GiB is known to run on the measured card only
    assert "qwen4-35b-a3b" not in [c.model_id for c in setup_wizard.choices(Machine(16.0, 200.0, "x", 4.0), tmp_path)]


def test_serve_options_for_a_model() -> None:
    from apex_harness.daemon import profiles

    assert setup_wizard.serve_args(cli.DEFAULT_MODEL, 6.0) == ["--mode", "resident-full"]
    cascade = cli.ROOT / profiles.CASCADE
    assert setup_wizard.serve_args(cascade, 6.0) == ["--mode", "fast", "--model", str(cascade)]
    assert setup_wizard.serve_args(cascade, 4.0)[:2] == ["--profile", "4gb-vram"]


@pytest.fixture
def flow(monkeypatch, tmp_path: Path):
    """Setup with every outside step replaced; `calls` records what it did."""
    from apex_harness import backends

    calls: list = []
    model = tmp_path / "models" / "small.gguf"
    state = {"answers": set(), "engine": "C:/engine/llama-server.exe", "reply": "Paris."}

    def main(argv):
        calls.append(argv)
        if argv[0] == "serve":
            state["answers"].add(setup_wizard.ENGINE_PORT)
        else:
            model.parent.mkdir(exist_ok=True)
            model.write_bytes(b"gguf")
        return 0

    choice = lambda *_: [setup_wizard.Choice("small", "Small", "Q2", 8.5, None, model.is_file(), model)]  # noqa: E731
    monkeypatch.setattr(backends.LlamaBackend, "detect", lambda self: state["engine"])
    monkeypatch.setattr(setup_wizard, "look", lambda: state.get("machine", LAPTOP))
    monkeypatch.setattr(setup_wizard, "choices", choice)
    monkeypatch.setattr(setup_wizard, "_answers", lambda port: port in state["answers"])
    monkeypatch.setattr(setup_wizard, "_is_engine", lambda port: port in state["answers"])      # never ask a real port
    monkeypatch.setattr(setup_wizard, "_port_free", lambda port: port not in state["answers"])
    monkeypatch.setattr(setup_wizard, "_first_answer", lambda: calls.append("question"))
    monkeypatch.setattr(cli, "main", main)
    monkeypatch.setattr(cli, "run_servers", lambda host, ports, page: calls.append(("ui", ports, page)) or 0)
    monkeypatch.setattr(cli, "_open_page", lambda port: calls.append(("page", port)))
    monkeypatch.setattr(discovery, "wizard", lambda **k: calls.append(("connect", k)) or 0)
    return argparse.Namespace(calls=calls, state=state, model=model)


def run(*argv: str) -> int:
    args = cli.build_parser().parse_args(list(argv))
    return args.func(args)


def test_setup_from_nothing_to_the_web_ui(flow, home: Path) -> None:
    assert run("setup", "--yes") == 0
    assert flow.calls[0][:3] == ["pull", "small", "--variant"] and "--allow-large" in flow.calls[0]
    assert flow.calls[1][:3] == ["serve", "--mode", "resident-full"]
    assert flow.calls[2:] == ["question", ("connect", {"yes": True}), ("ui", [8088, 8081], 8088)]
    assert not setup_wizard.shortcut_path() or not setup_wizard.shortcut_path().exists()
    flow.calls.clear()
    assert run("setup", "--yes", "--no-connect", "--no-ui") == 0        # again: nothing is downloaded or started twice
    assert flow.calls == ["question"]
    flow.calls.clear()
    assert run("start") == 0
    assert flow.calls == [("ui", [8088, 8081], 8088)]


def test_a_dry_run_changes_nothing(flow, home: Path, capsys) -> None:
    flow.state["engine"] = None
    engine_release_asset = Asset("engine.zip", "0" * 64, 100 * 2**20)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_release, "ASSETS", {engine_release.platform_key(): engine_release_asset})
        assert run("setup", "--dry-run", "--yes") == 0
    out = capsys.readouterr().out
    assert "would download engine.zip (100 MiB)" in out and "would download Small" in out and "nothing changed" in out
    assert flow.calls == [] and not home.exists()


def test_nothing_is_downloaded_without_a_yes(flow, capsys, monkeypatch) -> None:
    assert run("setup") == 1                                            # nobody can answer
    assert "--yes accepts" in capsys.readouterr().out and flow.calls == []
    monkeypatch.setattr(setup_wizard, "_interactive", lambda: True)
    asked = []
    monkeypatch.setattr("builtins.input", lambda q: asked.append(q) or "")
    assert run("setup") == 1
    assert "8.5 GiB" in asked[-1] and flow.calls == []                  # the question names the size


@pytest.mark.parametrize(("change", "message"), [
    ({"machine": Machine(15.7, 9.0, "x", 6.0, "621", 8.6)}, "free disk space"),
    ({"answers": {8088}}, None),
    ({"engine": None}, "build_llama_src"),
])
def test_every_failure_says_what_to_do(flow, capsys, change: dict, message: str | None) -> None:
    flow.state.update(change)
    code = run("setup", "--yes")
    if message is None:     # the Web UI runs already
        assert code == 0 and flow.calls[-1] == ("page", 8088)
    else:
        assert code == 1 and message in capsys.readouterr().err


def test_an_unknown_model_a_failed_download_and_a_dead_engine(flow, capsys, monkeypatch, home: Path) -> None:
    assert run("setup", "--yes", "--model", "nope") == 1
    assert "These fit: small" in capsys.readouterr().err

    def broken(_argv):
        raise ConnectionError("no network")

    monkeypatch.setattr(cli, "main", broken)
    assert run("setup", "--yes") == 1
    assert "continues where it stopped" in capsys.readouterr().err
    flow.model.parent.mkdir(exist_ok=True)
    flow.model.write_bytes(b"gguf")

    def dead(argv):
        Path(argv[argv.index("--log") + 1]).write_text("loading\nout of memory\n")
        return 1

    monkeypatch.setattr(cli, "main", dead)
    assert run("setup", "--yes") == 1
    err = capsys.readouterr().err
    assert "Close other programs" in err and "out of memory" in err


def test_another_llama_server_on_the_path_is_not_taken_for_our_engine(flow, capsys, monkeypatch) -> None:
    monkeypatch.setattr(setup_wizard.shutil, "which", lambda name: flow.state["engine"])
    monkeypatch.delenv("APEX_LLAMA_BIN", raising=False)
    assert run("setup", "--yes") == 1
    assert "is not used" in capsys.readouterr().out and flow.calls == []


def test_start_before_setup_runs_setup_and_says_what_is_missing(flow, capsys) -> None:
    assert run("start") == 1                                            # nobody can answer the download question
    said = capsys.readouterr()
    assert "Not on this computer yet: a model" in said.out and "double-click Start-Apex.cmd" in said.err
    assert flow.calls == []


def test_one_step_from_nothing_and_then_no_questions(flow, home: Path, monkeypatch, tmp_path: Path) -> None:
    asked: list[str] = []
    monkeypatch.setattr(setup_wizard, "_interactive", lambda: True)
    monkeypatch.setattr(setup_wizard, "_make_shortcut", lambda args: None)
    monkeypatch.setattr("builtins.input", lambda q: asked.append(q) or ("y" if "[y/N]" in q else ""))
    assert run("start") == 0
    folder = tmp_path / "home" / "Apex"
    assert folder.is_dir() and os.environ["APEX_WORKSPACE"] == str(folder.resolve())
    assert "Drag a folder" in asked[0] and "8.5 GiB" in asked[-1]
    assert flow.calls[0][0] == "pull" and flow.calls[1][0] == "serve" and flow.calls[-1] == ("ui", [8088, 8081], 8088)
    flow.calls.clear()
    flow.state["answers"].clear()
    os.environ["APEX_WORKSPACE"] = ""
    monkeypatch.setattr("builtins.input", lambda q: pytest.fail(q))
    assert run("start") == 0                                            # the double click is enough
    assert [c[0] for c in flow.calls] == ["serve", "ui"] and os.environ["APEX_WORKSPACE"] == str(folder.resolve())


def test_start_takes_a_folder_and_keeps_it(flow, home: Path, tmp_path: Path) -> None:
    flow.model.parent.mkdir()
    flow.model.write_bytes(b"gguf")
    setup_wizard._save(model=str(flow.model), vram_gib=6.0)
    work = tmp_path / "my work"
    work.mkdir()
    assert run("start", str(work)) == 0
    assert setup_wizard._read_saved()["folder"] == str(work.resolve()) and os.environ["APEX_WORKSPACE"] == str(work.resolve())
    assert setup_wizard._saved_model() == (flow.model, 6.0)             # the choice of the folder keeps the model


@pytest.mark.parametrize("folder", ["home", "home/.apex", ".", "no such folder", "home/.apex/setup.json"])
def test_start_refuses_a_folder_that_holds_the_key_or_is_not_one(flow, home: Path, tmp_path: Path, capsys, folder: str) -> None:
    setup_wizard._save(model="x", vram_gib=6.0)
    assert run("start", str(tmp_path / folder)) == 1
    assert "Start-Apex.cmd" in capsys.readouterr().err and flow.calls == [] and not os.environ["APEX_WORKSPACE"]


def test_start_without_an_engine_says_that_none_can_be_downloaded(flow, capsys) -> None:
    flow.state["engine"] = None
    assert run("start") == 1
    said = capsys.readouterr()
    assert "the engine (the program that runs the model) and a model" in said.out
    assert "cannot download it" in said.err and "README.md" in said.err and "start-apex" in said.err.lower()
    assert flow.calls == []


ROOT_CMD = Path(__file__).resolve().parents[1] / "Start-Apex.cmd"


def test_the_double_click_file_has_windows_line_ends() -> None:
    data = ROOT_CMD.read_bytes()
    assert data.count(b"\r\n") == data.count(b"\n") > 20 and b"-m apex_harness start %*" in data


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe")
def test_the_double_click_file_starts_apex_and_keeps_a_failure_on_screen(tmp_path: Path) -> None:
    pytest.importorskip("pypdf")        # without it the file installs packages from the internet
    pytest.importorskip("huggingface_hub")
    env = {**os.environ, "USERPROFILE": str(tmp_path), "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]}
    call = lambda *a: subprocess.run(["cmd", "/c", str(ROOT_CMD), *a], env=env, capture_output=True, text=True,  # noqa: E731
                                     stdin=subprocess.DEVNULL, timeout=60, check=False)
    done = call(str(tmp_path), "--help")
    assert done.returncode == 0 and "the folder that the agent works in" in done.stdout, done.stdout + done.stderr
    failed = call("--no-such-option")
    assert failed.returncode == 1 and "press a key to close" in failed.stdout and not (tmp_path / ".apex").exists()


def test_an_empty_answer_fails_the_health_check(monkeypatch, capsys) -> None:
    from apex_harness.agent import client

    replies = iter([{"content": "Paris."}, {"content": "", "reasoning_content": "It is Paris."}, {"content": ""}])

    async def call(self, payload):
        return {"choices": [{"message": next(replies)}]}

    monkeypatch.setattr(client.HttpChatClient, "__call__", call)
    assert setup_wizard._first_answer() == "Paris." and setup_wizard._first_answer() == "It is Paris."
    with pytest.raises(setup_wizard.Stop, match="empty answer"):
        setup_wizard._first_answer()


@pytest.mark.skipif(sys.platform != "win32", reason="Start menu")
def test_the_start_menu_entry_needs_a_clear_yes(monkeypatch) -> None:
    path = setup_wizard.shortcut_path()
    path.parent.mkdir(parents=True)
    args = lambda **k: argparse.Namespace(**{"yes": False, "shortcut": False, **k})  # noqa: E731
    setup_wizard._make_shortcut(args())
    setup_wizard._make_shortcut(args(yes=True))
    assert not path.exists()
    setup_wizard._make_shortcut(args(shortcut=True))
    assert path.is_file()


# --- release packing and the install scripts ----------------------------------------------------------------------------


BUILD = ["llama-server.exe", "llama-server-impl.dll", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "ggml-cpu-haswell.dll", "ggml-cpu-alderlake.dll", "llama.dll", "mtmd.dll"]


def build(tmp_path: Path, names: list[str]) -> Path:
    (tmp_path / "bin").mkdir()
    for name in names:
        (tmp_path / "bin" / name).write_bytes(b"x")
    (tmp_path / "LICENSE").write_text("MIT")
    return tmp_path / "bin"


def test_the_release_zip_is_complete_and_setup_can_unpack_it(tmp_path: Path) -> None:
    out = tmp_path / "engine.zip"
    sha = pack_engine.pack(build(tmp_path, [*BUILD, "llama-bench.exe", "notes.txt", "llama.lib"]), tmp_path, out, [])
    assert (tmp_path / "engine.zip.sha256").read_text() == f"{sha}  engine.zip\n" and engine_release.sha256_of(out) == sha
    unpacked = engine_release.unpack(out, tmp_path / "unpacked")
    assert sorted(p.name for p in unpacked.iterdir()) == sorted([*BUILD, "LICENSE-llama.cpp.txt"])


def test_linux_names_are_packed(tmp_path: Path) -> None:
    names = ["llama-server", "libllama.so", "libllama.so.0", "libllama.so.0.0.1", "libggml-cuda.so", "libggml-cpu-haswell.so", "libggml-cpu-zen4.so"]
    pack_engine.pack(build(tmp_path, names), tmp_path, tmp_path / "e.zip", [])
    assert set(names) < set(zipfile.ZipFile(tmp_path / "e.zip").namelist())


def test_nvidia_files_and_incomplete_builds_are_refused(tmp_path: Path) -> None:
    folder = build(tmp_path, BUILD)
    with pytest.raises(SystemExit, match="NVIDIA files may not be packed"):
        pack_engine.pack(folder, tmp_path, tmp_path / "e.zip", [tmp_path / "cublas64_13.dll"])
    (folder / "ggml-cuda.dll").unlink()
    with pytest.raises(SystemExit, match="not complete"):
        pack_engine.pack(folder, tmp_path, tmp_path / "e.zip", [])


def test_the_workflow_and_the_package_name_the_same_files() -> None:
    text = (cli.ROOT / ".github" / "workflows" / "engine-release.yml").read_text(encoding="utf-8")
    assert all(asset.file in text for asset in engine_release.ASSETS.values()) and f"default: {engine_release.TAG}" in text
    readme = (cli.ROOT / "README.md").read_text(encoding="utf-8")
    commit = next(line.split(": ")[1] for line in text.splitlines() if "LLAMA_COMMIT:" in line)
    assert commit in readme
    for patch in ("llama_cpp_630552e.patch", "llama_cpp_run_time_cpu.patch"):
        assert (cli.ROOT / "engine" / "patches" / patch).is_file()
        assert patch in (cli.ROOT / "scripts" / "fetch_engine_source.sh").read_text(encoding="utf-8")


def test_the_install_scripts_run_no_downloaded_text() -> None:
    for name in ("install.ps1", "install.sh"):
        code = [line for line in (cli.ROOT / name).read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
        text = "\n".join(code).lower()
        assert not any(word in text for word in ("invoke-expression", "iex", "eval ", "| sh", "| bash", "sudo", "runas", "hklm", "localmachine"))
        assert "-m apex_harness setup" in text


def test_another_program_on_the_engine_port_is_not_used_as_the_engine(flow, monkeypatch, capsys) -> None:
    flow.state["answers"].add(setup_wizard.ENGINE_PORT)          # a web tool that answers /health
    monkeypatch.setattr(setup_wizard, "_is_engine", lambda port: False)
    with pytest.raises(setup_wizard.Stop, match="another program uses port"):
        setup_wizard._start_engine(flow.model, 6.0)
    assert not flow.calls


@pytest.mark.parametrize(("headers", "engine"), [
    ({"Server": "llama.cpp"}, True),
    ({"Server": "nginx"}, False),
    ({}, False),
])
def test_only_a_llama_server_counts_as_the_engine(monkeypatch, headers, engine) -> None:
    """The engine of Apex has a key and gives only /health without it, so the test is the name in that reply."""
    import httpx

    def get(url, **options):
        assert url.endswith("/health") and "headers" not in options      # no key leaves this program
        return httpx.Response(200, headers=headers, json={"status": "ok"})

    monkeypatch.setattr(httpx, "get", get)
    assert setup_wizard._is_engine(8080) is engine


def test_a_small_card_gets_the_small_model_first_and_a_normal_card_does_not(tmp_path: Path) -> None:
    from apex_harness.daemon import profiles

    small = [c.model_id for c in setup_wizard.choices(Machine(16.0, 200.0, "x", 4.0), tmp_path)]
    assert small[0] == "neohorse-1-4b"
    normal = [c.model_id for c in setup_wizard.choices(LAPTOP, tmp_path)]
    assert normal[:2] == ["cascade3-30b-a3b", "qwen4-35b-a3b"] and "neohorse-1-4b" in normal[: setup_wizard.MAX_CHOICES]
    path = cli.ROOT / profiles.LIGHT
    for vram in (4.0, 6.0):
        assert setup_wizard.serve_args(path, vram) == ["--mode", "light", "--model", str(path)]

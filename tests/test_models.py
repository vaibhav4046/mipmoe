"""Models: the fit and speed figures, and the routes with stand-ins for the download and the engine."""
import json
import types

import pytest
from fastapi.testclient import TestClient

import apex_harness.server.app as api
from apex_harness import advice, auth, cli, registry, setup_wizard
from apex_harness.server import agent_api, models_api

GIB = advice.GIB
CARD = "NVIDIA GeForce RTX 3050 6GB Laptop GPU"
PAGE = {"sec-fetch-site": "same-origin"}
QWEN, CASCADE, LFM = (int(21.79 * GIB), 3 / 35, 24.6), (int(9.05 * GIB), 3 / 30, 47.0), (int(0.92 * GIB), 1.0, 156.0)


def on_laptop(size, share, **kw):
    return advice.advise(CARD, 6.0, 15.71, 500, size, share, **kw)


@pytest.mark.parametrize("size,share,measured", [QWEN, CASCADE, LFM])
def test_the_estimated_range_holds_the_measured_speed(size, share, measured):
    speed = on_laptop(size, share)["speed"]
    assert speed["kind"] == "estimate" and speed["low"] <= measured <= speed["high"]


def test_where_a_model_runs():
    assert on_laptop(LFM[0], 1.0)["fit"] == "card" and on_laptop(LFM[0], 1.0)["card_share"] == 1.0
    assert on_laptop(CASCADE[0], 0.1)["fit"] == on_laptop(QWEN[0], QWEN[1])["fit"] == "card+ram"
    slow = on_laptop(int(28.76 * GIB), 3 / 35)
    assert slow["fit"] == "disk" and slow["speed"]["high"] < 10 and "disk" in slow["why"]
    assert on_laptop(int(20 * GIB), 1.0)["fit"] == "disk"       # a dense model reads all of its file
    assert advice.advise(CARD, 6.0, 16, 5, CASCADE[0], 0.1)["fit"] == "no"
    assert advice.advise(None, 0, 16, 500, CASCADE[0], 0.1)["card_share"] == 0


def test_measured_only_on_the_same_card():
    assert on_laptop(CASCADE[0], 0.1, measured=48.2)["speed"] == {"low": 48.2, "high": 48.2, "kind": "measured"}
    other = advice.advise("NVIDIA GeForce RTX 4090", 24.0, 64, 500, CASCADE[0], 0.1, measured=48.2)
    assert other["speed"]["kind"] == "estimate"


def test_parameters_from_names():
    assert advice.params({"name": "X-35B-A3B"}) == (35.0, 3 / 35)
    assert advice.params({"name": "Y-30B", "dense": True, "active_params_b": 30}) == (30.0, 1.0)
    assert advice.params({"name": "Z-Mini", "architecture": "looped-moe-26b", "active_params_b": 5.4}) == (26.0, 5.4 / 26)
    assert advice.card_bandwidth("Some Card", 8) == advice.DEFAULT_CARD_GB_S
    assert advice.card_bandwidth("NVIDIA GeForce RTX 4070 Ti SUPER", 16) == 672


class Child:
    def __init__(self, command, **kw):
        self.command, self.code, self.stopped = command, None, False

    def poll(self):
        return self.code

    def terminate(self):
        self.stopped, self.code = True, 1

    def wait(self, seconds=None):
        return self.code


FILE = {"path": "Q/m.gguf", "size_bytes": 4}


@pytest.fixture
def web(tmp_path, monkeypatch):
    for name in ("APEX_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.delenv("APEX_AUTH", raising=False)
    auth._failures["token"].clear()
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({
        "models": [{"id": "m", "name": "M-30B-A3B", "repo": "o/m", "variants": [{"name": "Q", "files": [FILE], "size_bytes": 4}]}],
        "uncensored": {"entries": [{"id": "u", "name": "U", "base_model_id": "m", "repo": "o/u",
                                    "variants": [{"name": "Q", "files": [FILE], "size_bytes": 4}]}]}}), "utf-8")
    monkeypatch.setattr(models_api, "REGISTRY", reg)
    monkeypatch.setattr(models_api, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(models_api, "_job", None)
    monkeypatch.setattr(agent_api, "_chat", agent_api.Chat())
    machine = setup_wizard.Machine(15.7, 500.0, CARD, 6.0, "581.0", 8.6)
    monkeypatch.setattr(setup_wizard, "look", lambda *a, **k: machine)
    children, started = [], []

    def popen(command, **kw):
        children.append(Child(command, **kw))
        return children[-1]

    monkeypatch.setattr(models_api, "subprocess", types.SimpleNamespace(Popen=popen, DEVNULL=None))
    monkeypatch.setattr(setup_wizard, "_start_engine", lambda path, vram: started.append(path))
    monkeypatch.setattr(setup_wizard, "_answers", lambda port: False)
    monkeypatch.setattr(setup_wizard, "own_engine", lambda: None)
    client = TestClient(api.app, base_url="http://127.0.0.1", headers={"authorization": f"Bearer {auth.token()}"})
    post = lambda action, ident="m": client.post(f"/ui/api/models/{action}", json={"id": ident, "variant": "Q"}, headers=PAGE)  # noqa: E731
    listed = lambda: client.get("/ui/api/models", headers=PAGE).json()  # noqa: E731
    return types.SimpleNamespace(client=client, post=post, listed=listed, children=children, started=started,
                                 models=tmp_path / "models")


ROUTES = [("get", "/ui/api/machine"), ("get", "/ui/api/models"), ("post", "/ui/api/models/get"),
          ("post", "/ui/api/models/cancel"), ("post", "/ui/api/models/use")]


@pytest.mark.parametrize("method,url", ROUTES)
def test_every_route_is_closed_to_others(web, monkeypatch, method, url):
    def call(headers):
        return web.client.request(method, url, headers=headers, **({"json": {"id": "m", "variant": "Q"}} if method == "post" else {}))

    assert call({**PAGE, "authorization": "Bearer wrong"}).status_code == 401
    assert call({"sec-fetch-site": "cross-site"}).status_code == 403
    monkeypatch.setenv("APEX_AUTH", "off")
    assert call(PAGE).status_code == 403
    assert not web.children and not web.started


def test_list_and_machine(web):
    machine = web.client.get("/ui/api/machine", headers=PAGE).json()
    assert machine["gpu"] == CARD and machine["problems"] == []
    data = web.listed()
    assert data["active"] is None
    first, second = data["models"]
    assert first["recommended"] and first["why"] and first["fit"] == "card" and not first["local"] and first["download"] is None
    assert second["uncensored"] and not second["recommended"]


def test_download_progress_failure_resume_and_cancel(web):
    assert web.post("get", "../x").status_code == 404
    assert web.post("get").json() == {"ok": True}
    assert web.children[0].command[1:5] == ["-m", "apex_harness", "pull", "m"]
    assert web.post("get", "u").status_code == 409        # one at a time
    from huggingface_hub._local_folder import get_local_download_paths
    part = get_local_download_paths(web.models, FILE["path"]).incomplete_path("abc")
    part.write_bytes(b"xx")
    assert web.listed()["models"][0]["download"] == {"state": "running", "done": 2, "total": 4, "error": None}
    web.children[0].code = 1
    state = web.listed()["models"][0]["download"]
    assert state["state"] == "failed" and state["error"]
    assert web.post("get").status_code == 200 and len(web.children) == 2
    assert web.post("cancel").status_code == 200 and web.children[1].stopped and part.exists()
    assert web.listed()["models"][0]["download"] is None


def test_no_download_without_disk_space(web, monkeypatch):
    monkeypatch.setattr(setup_wizard, "look", lambda *a, **k: setup_wizard.Machine(16, 1.0))
    reply = web.post("get")
    assert reply.status_code == 409 and "disk space" in reply.json()["error"] and not web.children


def test_use(web, monkeypatch):
    assert web.post("use").status_code == 409             # not downloaded
    web.models.mkdir()
    (web.models / "m.gguf").write_bytes(b"xxxx")
    assert not web.listed()["models"][1]["local"]         # the same file name is another model's file
    agent_api._chat.state = "running"
    assert web.post("use").status_code == 409 and not web.started
    agent_api._chat.state = "idle"
    assert web.post("use").json() == {"ok": True} and web.started == [web.models / "m.gguf"]
    assert web.listed()["active"] == {"id": "m", "variant": "Q"}
    monkeypatch.setattr(setup_wizard, "_answers", lambda port: True)     # another program's engine
    assert "did not start" in web.post("use").json()["note"] and len(web.started) == 1
    stopped = []
    monkeypatch.setattr(setup_wizard, "own_engine", lambda: types.SimpleNamespace(
        terminate=lambda: stopped.append(1), wait=lambda s: 0))
    assert web.post("use").json() == {"ok": True} and stopped and len(web.started) == 2


def test_only_a_process_that_apex_started_is_its_own(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    assert setup_wizard.own_engine() is None
    setup_wizard._remember_engine(f"# x\nstarted PID {os.getpid()}\n")
    assert setup_wizard.own_engine().pid == os.getpid()
    setup_wizard._save(engine=[os.getpid(), 1.0])          # the same number, another process
    assert setup_wizard.own_engine() is None


def test_pull_checks_the_sha256_and_keeps_the_bad_file_aside(tmp_path, monkeypatch, capsys):
    import sys

    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"models": [], "uncensored": {"entries": [
        {"id": "u", "repo": "o/u", "variants": [{"name": "Q", "files": [{**FILE, "sha256": "0" * 64}]}]}]}}), "utf-8")
    monkeypatch.setattr(cli, "REGISTRY", reg)

    def download(repo_id, filename, local_dir):
        path = registry.Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"xxxx")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download))
    assert cli.main(["pull", "u", "--dir", str(tmp_path / "out")]) == 1
    assert (tmp_path / "out" / "m.gguf.bad").is_file() and not (tmp_path / "out" / "m.gguf").exists()


def test_a_quick_model_is_recommended_before_a_slow_stronger_one():
    from apex_harness import advice

    def row(speed, total, key):
        return ({"fit": "card+ram", "speed": {"low": speed, "high": speed, "kind": "measured"}}, total, 1, key)

    slow, quick, small = row(23, 35, "slow"), row(48, 31, "quick"), row(120, 4, "small")
    assert advice.recommend([slow, quick, small])[0] == 1
    assert advice.recommend([slow])[0] == 0 and advice.recommend([row(5, 35, "crawls")]) is None

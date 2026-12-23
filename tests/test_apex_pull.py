import json
import sys
import types
from pathlib import Path

import pytest

from apex_harness import cli, registry
from apex_harness.cli import main


FILES = [{"path": "Q2/m-00001-of-00002.gguf", "size_bytes": 3}, {"path": "Q2/m-00002-of-00002.gguf", "size_bytes": 4}]


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A one-model registry and a fake hub that, like the real one, keeps the repository's subfolder."""
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"models": [{"id": "m", "repo": "o/m", "variants": [
        {"name": "Q2", "files": FILES, "size_bytes": 7}, {"name": "Q4", "files": [{"path": "Q4/big.gguf", "size_bytes": 2**40}]}]}]}), encoding="utf-8")
    monkeypatch.setattr(cli, "REGISTRY", reg)
    calls = []

    def download(repo_id, filename, local_dir):
        calls.append(filename)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * next(f["size_bytes"] for f in FILES if f["path"] == filename))
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download))
    return calls


def test_pull_on_an_empty_folder_downloads_the_default_variant_where_serve_looks(hub, tmp_path, capsys):
    out = tmp_path / "models"
    assert main(["pull", "m", "--dir", str(out)]) == 0
    assert hub == [f["path"] for f in FILES]
    assert (out / "m-00001-of-00002.gguf").is_file() and (out / "m-00002-of-00002.gguf").is_file()
    assert main(["pull", "m", "--dir", str(out)]) == 0   # nothing left to do
    assert len(hub) == 2 and "already local" in capsys.readouterr().out


def test_pull_fetches_only_a_missing_or_truncated_shard(hub, tmp_path):
    out = tmp_path / "models"
    out.mkdir()
    (out / "m-00001-of-00002.gguf").write_bytes(b"xxx")
    (out / "m-00002-of-00002.gguf").write_bytes(b"x")
    assert main(["pull", "m", "--dir", str(out)]) == 0
    assert hub == [FILES[1]["path"]]


def test_the_registry_never_states_what_is_on_this_disk():
    assert '"local"' not in registry.REGISTRY.read_text(encoding="utf-8")


def test_the_default_model_is_where_pull_puts_it():
    first = next(m for m in registry.load()["models"] if m["id"] == "qwen4-35b-a3b")["variants"][0]
    assert registry.local_path(registry.variant_files(first)[0]) == cli.DEFAULT_MODEL


def test_pull_unknown_model(capsys):
    assert main(["pull", "nope"]) == 1
    assert "unknown model id" in capsys.readouterr().err


def test_pull_unknown_variant(capsys):
    assert main(["pull", "qwen4-35b-a3b", "--variant", "NOPE"]) == 1
    assert "unknown variant" in capsys.readouterr().err


def test_pull_over_ten_gib_needs_the_flag(hub, tmp_path, capsys):
    assert main(["pull", "m", "--variant", "Q4", "--dir", str(tmp_path)]) == 1
    assert "--allow-large" in capsys.readouterr().err and hub == []

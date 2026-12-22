import sys

from mipmoe.cli import main


def test_pull_local_variant_is_a_noop(capsys):
    # the first Qwen4 variant is already on disk
    assert main(["pull", "qwen4-35b-a3b", "--variant", "UD-IQ2_XXS"]) == 0
    assert "already local" in capsys.readouterr().out


def test_pull_unknown_model(capsys):
    assert main(["pull", "nope"]) == 1
    assert "unknown model id" in capsys.readouterr().err


def test_pull_unknown_variant(capsys):
    assert main(["pull", "qwen4-35b-a3b", "--variant", "NOPE"]) == 1
    assert "unknown variant" in capsys.readouterr().err


def test_pull_without_hub_gives_manual_url(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert main(["pull", "qwen4-35b-a3b", "--variant", "IQ1_M"]) == 1
    out = capsys.readouterr().out
    assert "huggingface.co/unsloth/Qwen4-35B-A3B-GGUF" in out

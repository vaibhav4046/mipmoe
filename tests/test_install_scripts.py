"""The install scripts name files and a command that exist."""
import re
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
def test_the_script_looks_for_the_package_that_exists(script):
    text = (ROOT / script).read_text("utf-8")
    named = re.findall(r"(apex[\w]*)[\\/]cli\.py", text)
    assert named and all((ROOT / name / "cli.py").is_file() for name in named), named


def test_the_copied_program_is_the_command_that_pip_makes():
    commands = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["scripts"]
    copied = re.findall(r"Scripts\\([\w]+)\.exe'\) \$bin", (ROOT / "install.ps1").read_text("utf-8"))
    assert copied and set(copied) <= set(commands), copied

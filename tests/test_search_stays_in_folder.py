"""The file search of the agent cannot leave the chosen folder."""
import pytest

from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.tools import ToolError, ToolRegistry


@pytest.mark.parametrize("pattern", ["../*", "**/../../*", "C:/*", "/etc/*"])
def test_grep_cannot_read_outside_the_folder(tmp_path, pattern):
    folder = tmp_path / "work"
    folder.mkdir()
    (tmp_path / "token").write_text("secret-token\n", "utf-8")
    registry = ToolRegistry(folder, PermissionEngine("default"))
    with pytest.raises(ToolError, match="relative"):
        registry.call("grep", {"pattern": "secret", "glob": pattern})


def test_grep_still_finds_text_inside_the_folder(tmp_path):
    (tmp_path / "a.py").write_text("needle = 1\n", "utf-8")
    registry = ToolRegistry(tmp_path, PermissionEngine("default"))
    assert "a.py:1:needle = 1" in registry.call("grep", {"pattern": "needle", "glob": "**/*.py"})

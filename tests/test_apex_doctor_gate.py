import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import cli  # noqa: E402


@pytest.mark.skipif(
    sys.platform != "win32" or not cli.DEFAULT_MODEL.is_file(),
    reason="release gate runs on the target Windows host with the local GGUF",
)
def test_doctor_release_gate():
    """The release gate: `apex doctor` must exit 0 on the target machine."""
    r = subprocess.run(
        [sys.executable, "-m", "apex_harness", "doctor"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout

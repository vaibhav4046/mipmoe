"""Command-line entry for apex_harness.gguf: `python scripts/gguf_inspect.py MODEL.gguf [name filter]`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apex_harness.gguf import Reader, main  # noqa: E402

__all__ = ["Reader", "main"]

if __name__ == "__main__":
    raise SystemExit(main())

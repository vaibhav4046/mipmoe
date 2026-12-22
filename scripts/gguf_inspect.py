"""Command-line entry for mipmoe.gguf: `python scripts/gguf_inspect.py MODEL.gguf [name filter]`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mipmoe.gguf import Reader, main  # noqa: E402

__all__ = ["Reader", "main"]

if __name__ == "__main__":
    raise SystemExit(main())

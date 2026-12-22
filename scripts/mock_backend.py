"""Backward-compatible shim.

The test-only mock backend now lives at ``server.mock_backend``. This module
re-exports it so older commands such as ``python -m uvicorn scripts.mock_backend:app``
and existing tests continue to work.
"""
from server.mock_backend import app  # noqa: F401

__all__ = ["app"]

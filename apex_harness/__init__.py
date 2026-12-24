"""Apex harness package: model registry, doctor, bench, and serve commands."""

__version__ = "0.1.0"

from . import offline as _offline

_offline.start()        # private mode, before any other part of Apex can open a connection

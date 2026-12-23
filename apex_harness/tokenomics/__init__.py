"""Live tokenomics: measured rates + host readings, plus a labelled cost estimate."""
from fastapi import FastAPI

from .collector import collect
from .middleware import TokenomicsMiddleware
from .routes import router
from .tracker import TRACKER, Tracker


def install(app: FastAPI) -> None:
    app.add_middleware(TokenomicsMiddleware)
    app.include_router(router)


__all__ = ["TRACKER", "TokenomicsMiddleware", "Tracker", "collect", "install", "router"]

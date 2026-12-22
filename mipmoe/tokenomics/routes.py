"""GET /metrics/tokenomics (full JSON) and /metrics/tokenomics/host (host only)."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import system
from .collector import collect
from .tracker import TRACKER

router = APIRouter()


@router.get("/metrics/tokenomics")
async def tokenomics() -> JSONResponse:
    return JSONResponse(collect(TRACKER, totals=TRACKER.token_totals()))


@router.get("/metrics/tokenomics/host")
async def tokenomics_host() -> JSONResponse:
    return JSONResponse({"gpu": system.gpu(), "shared_gpu_spill_mib": system.shared_gpu_spill_mib(),
                         "memory": system.memory()})

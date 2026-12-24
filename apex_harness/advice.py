"""Where a model runs on a machine, and how fast it writes. Pure functions: no hardware is touched here.

One new token reads about ``file size x active/total parameters`` bytes. The time is that amount, split
over card, RAM and disk, divided by each bandwidth, times one calibration factor. An estimate is a range.
"""
from __future__ import annotations

import re

GIB, GB = 2**30, 1e9
CARD_RESERVE_GIB = 1.2      # the window and the buffers
OS_RESERVE_GIB = 2.0
RAM_GB_S = 32.0             # dual-channel DDR4/DDR5, on the cautious side
DISK_GB_S = 1.5             # NVMe with scattered reads, on the cautious side
DEFAULT_CARD_GB_S = 100.0
# a sparse model reads only some experts, so a little of its file may stay on the disk. Measured point:
# Qwen4-35B-A3B (21.8 GiB) on 6 GB + 16 GB is 15% over and still wrote from memory.
COLD_SHARE = 0.2
CALIBRATION = 168 / 156     # LFM3 1.7B Q4_0 fully on an RTX 3050 6 GB laptop wrote 156 tok/s
LOW, HIGH = 0.7, 1.4
FAST_ENOUGH = 20.0
QUICK = 30           # tokens per second: faster than most people read
FIT_ORDER = {"card": 0, "card+ram": 1, "disk": 2, "no": 3}
DISK_WARNING = "Part of this model is read from the disk for each token, so it writes very slowly."

# published memory bandwidth in GB/s
LAPTOP_GB_S = {
    "1650": 128, "1660 ti": 288, "2060": 336, "2070": 448, "2080": 448, "3050": 192, "3050 ti": 192, "3060": 336,
    "3070": 384, "3070 ti": 512, "3080": 448, "3080 ti": 512, "4050": 192, "4060": 256, "4070": 256, "4080": 432,
    "4090": 576, "5050": 384, "5060": 384, "5070": 384, "5070 ti": 672, "5080": 896, "5090": 896,
}
DESKTOP_GB_S = {
    "1650": 128, "1660": 192, "1660 super": 336, "1660 ti": 288, "2060": 336, "2060 super": 448, "2070": 448,
    "2070 super": 448, "2080": 448, "2080 super": 496, "2080 ti": 616, "3050": 224, "3060": 360, "3060 ti": 448,
    "3070": 448, "3070 ti": 608, "3080": 760, "3080 ti": 912, "3090": 936, "3090 ti": 1008, "4060": 272,
    "4060 ti": 288, "4070": 504, "4070 super": 504, "4070 ti": 504, "4070 ti super": 672, "4080": 717,
    "4080 super": 736, "4090": 1008, "5050": 320, "5060": 448, "5060 ti": 448, "5070": 672, "5070 ti": 896,
    "5080": 960, "5090": 1792,
}


def card_bandwidth(name: str, vram_gib: float) -> float:
    found = re.search(r"(?:RTX|GTX)\s*(\d{4})(\s*Ti)?(\s*SUPER)?", name, re.I)
    if not found:
        return DEFAULT_CARD_GB_S
    key = " ".join(part.strip().lower() for part in found.groups() if part)
    laptop = "laptop" in name.lower()
    if laptop and key == "3050" and vram_gib > 5:     # the 6 GB laptop card has a narrower bus
        return 168.0
    return float((LAPTOP_GB_S if laptop else DESKTOP_GB_S).get(key, DEFAULT_CARD_GB_S))


def measured_card(name: str | None, vram_gib: float) -> bool:
    """The card on which the speeds in the registry were measured."""
    return bool(name) and "3050" in name and card_bandwidth(name, vram_gib) == 168.0 and vram_gib < 6.5


def params(entry: dict) -> tuple[float, float]:
    """(total parameters in billions, share of them that one token uses). Unknown means all of them."""
    name = str(entry.get("name", ""))
    if total := entry.get("params_b"):
        active = entry.get("active_params_b")
        if not active and (found := re.search(r"(\d+(?:\.\d+)?)B-A(\d+(?:\.\d+)?)B", name)):
            active = total * float(found[2]) / float(found[1])
        return float(total), min(1.0, active / total) if active and not entry.get("dense") else 1.0
    if found := re.search(r"(\d+(?:\.\d+)?)B-A(\d+(?:\.\d+)?)B", name):
        total, active = float(found[1]), float(found[2])
        return total, min(1.0, active / total)
    found = (re.search(r"-(\d+(?:\.\d+)?)B\b", name)
             or re.search(r"(\d+(?:\.\d+)?)b$", str(entry.get("architecture", ""))))
    total = float(found[1]) if found else 0.0
    active = entry.get("active_params_b")
    return total, min(1.0, active / total) if total and active and not entry.get("dense") else 1.0


def advise(gpu: str | None, vram_gib: float, ram_gib: float, disk_free_gib: float, size_bytes: int,
           active_share: float, local: bool = False, measured: float | None = None) -> dict:
    """``measured``: tokens per second that the registry has for this exact file."""
    size = size_bytes / GIB
    usable = max(0.0, vram_gib - CARD_RESERVE_GIB) if gpu else 0.0
    card = min(1.0, usable / size)
    over = max(0.0, 1.0 - (usable + max(0.0, ram_gib - OS_RESERVE_GIB)) / size)
    if not local and disk_free_gib < size + OS_RESERVE_GIB:
        return {"fit": "no", "card_share": round(card, 2), "speed": None,
                "why": f"Not enough disk space: the file is {size:.1f} GiB and {disk_free_gib:.0f} GiB is free."}
    from_disk = over > (COLD_SHARE if active_share < 1.0 else 0.0)
    disk = over if from_disk else 0.0
    fit = "disk" if from_disk else "card" if size <= usable else "card+ram"
    if measured and measured_card(gpu, vram_gib):
        speed = {"low": measured, "high": measured, "kind": "measured"}
    else:
        seconds = size_bytes * active_share / GB * CALIBRATION * (
            (card / card_bandwidth(gpu, vram_gib) if card else 0.0) + max(0.0, 1.0 - card - disk) / RAM_GB_S + disk / DISK_GB_S)
        low, high = (0.5, 2.0) if from_disk else (LOW, HIGH)
        speed = {"low": round(low / seconds, 1), "high": round(high / seconds, 1), "kind": "estimate"}
    why = {"card": "All of it fits on the graphics card.",
           "card+ram": f"About {card:.0%} is on the graphics card and the rest is in RAM.",
           "disk": DISK_WARNING}[fit]
    return {"fit": fit, "card_share": round(card, 2), "speed": speed, "why": why}


def expected(speed: dict) -> float:
    """The middle figure of a range (the point before it was widened)."""
    return speed["low"] if speed["kind"] == "measured" else speed["low"] / LOW


def recommend(candidates: list[tuple[dict, float, int, dict]]) -> tuple[int, str] | None:
    """``candidates``: (advice, total parameters, size, key). The strongest model that also feels quick, because an agent
    reads and writes thousands of tokens for each task; a slower, stronger one only when no quick one fits. "Strongest"
    is: more parameters, then a measured speed, then the larger file (less compression). Returns (index, why)."""
    usable = [(total, advice["speed"]["kind"] == "measured", size, i) for i, (advice, total, size, _) in enumerate(candidates)
              if advice["fit"] in ("card", "card+ram") and expected(advice["speed"]) >= FAST_ENOUGH]
    if not usable:
        return None
    quick = [row for row in usable if expected(candidates[row[-1]][0]["speed"]) >= QUICK]
    return max(quick or usable)[-1], "The strongest model that this computer runs at a quick pace." if quick else "The strongest model that fits this computer."

"""Estimated cloud cost avoided by running locally. An ESTIMATE, not a measurement.

The price table is a configurable placeholder: edit ``prices.json`` in the
work dir or set ``MIPMOE_PRICE_TABLE`` to your own file. No provider is
claimed to charge these numbers. Output always carries the label below and is
never to be presented as measured savings.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

LABEL = (
    "ESTIMATE ONLY: tokens served locally x a configurable placeholder price table. "
    "Not measured savings; electricity, hardware and quality differences are not counted."
)
DEFAULT_TABLE = {
    "name": "placeholder-example",
    "usd_per_million_input_tokens": 3.0,
    "usd_per_million_output_tokens": 15.0,
}


def load_table() -> dict:
    path = os.environ.get("MIPMOE_PRICE_TABLE")
    if path and Path(path).is_file():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if all(isinstance(data.get(k), (int, float)) for k in
                   ("usd_per_million_input_tokens", "usd_per_million_output_tokens")):
                return data
        except ValueError:
            pass
    return dict(DEFAULT_TABLE)


def estimate_saved_usd(input_tokens: int, output_tokens: int, table: dict | None = None) -> dict:
    table = table or load_table()
    usd = (
        input_tokens * table["usd_per_million_input_tokens"]
        + output_tokens * table["usd_per_million_output_tokens"]
    ) / 1e6
    return {"estimated_usd": round(usd, 4), "price_table": table, "label": LABEL}

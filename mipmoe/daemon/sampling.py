"""Sampling defaults for very low-bit quantisations (1-2 bit weights).

Models quantised that hard tend to fall into repetition loops; a small min_p and a
presence penalty reduce them. They are defaults: a value the client sent always wins.
"""
from __future__ import annotations

import re

LOW_BIT_MIN_P = 0.01
LOW_BIT_PRESENCE_PENALTY = 1.5
# IQ1_S, IQ2_XXS, Q2_K, UD-Q2_K_XL, TQ1_0 ...; not IQ3, Q4_K_M, Q20 or a model name like "Q2x"
_LOW_BIT_RE = re.compile(r"(?<![A-Za-z0-9])(?:IQ|TQ|Q)[12](?![0-9A-Za-z])", re.IGNORECASE)


def is_low_bit(model_name: str | None) -> bool:
    """True when the file or model name carries a 1-2 bit quantisation tag."""
    return bool(model_name) and _LOW_BIT_RE.search(str(model_name)) is not None


def low_bit_sampling_defaults(model_name: str | None) -> dict[str, float]:
    """Default sampling parameters for this model: empty unless it is a 1-2 bit quant."""
    if not is_low_bit(model_name):
        return {}
    return {"min_p": LOW_BIT_MIN_P, "presence_penalty": LOW_BIT_PRESENCE_PENALTY}


def apply_sampling_defaults(payload: dict, model_name: str | None) -> dict:
    """A copy of a chat payload with the defaults filled in where the client set nothing."""
    defaults = low_bit_sampling_defaults(model_name)
    return {**payload, **{key: value for key, value in defaults.items() if payload.get(key) is None}}

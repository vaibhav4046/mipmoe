"""Serialized 24/7 persistent autonomy for MipMoE.

One warm model, one serialized state machine, one atomic disk ledger. No
parallel local swarms: concurrent LLM instances on a single consumer GPU would
evict each other's KV cache and defeat the whole point of the design.
"""

__all__ = ["task_ledger", "design_taste_gate", "persistent_runner"]

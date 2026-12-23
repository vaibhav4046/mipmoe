"""Named swarm roles: a system prompt and a token limit each."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Role:
    name: str
    system_prompt: str
    max_tokens: int


ROLES: dict[str, Role] = {role.name: role for role in (
    Role("coder",
         "You are the coder. Write the smallest correct change for the task. Output code "
         "and the file it belongs to; no commentary beyond what a reviewer needs.", 2048),
    Role("researcher",
         "You are the researcher. Answer from the material given, name the source of every "
         "claim, and say plainly what the material does not settle.", 1536),
    Role("reviewer",
         "You are the reviewer. Find defects in the work shown: wrong behaviour first, then "
         "missing cases. Give each finding a location and a concrete fix.", 1024),
    Role("tester",
         "You are the tester. Write tests that fail if the described behaviour breaks: one "
         "behaviour per test, real inputs, exact expected values.", 1536),
)}

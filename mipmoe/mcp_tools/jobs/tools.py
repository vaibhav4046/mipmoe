"""MCP tool specs for agents. There is deliberately no submit/approve tool here."""
from __future__ import annotations

from ...vault.store import Vault
from .cv import bullets_from_facts
from .match import match_score


def vault_search(vault: Vault, args: dict) -> dict:
    return {"results": vault.search(str(args["query"]), int(args.get("k", 5)))}


def job_match(vault: Vault, args: dict) -> dict:
    return match_score(vault, str(args["jd_text"]))


def suggest_bullets(vault: Vault, args: dict) -> dict:
    hits = vault.search(str(args["jd_text"]), int(args.get("k", 8)))
    facts = {f["id"]: f for f in vault.facts()}
    chosen = [f for f in facts.values() if any(f["text"] in h["text"] for h in hits)]
    return {"bullets": [{"text": b.text, "fact_ids": list(b.fact_ids)} for b in bullets_from_facts(chosen)]}


TOOL_SPECS = {
    "vault_search": {"description": "Hybrid search of the on-device vault.",
                     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"},
                                                                       "k": {"type": "integer"}},
                                     "required": ["query"]}, "action": "search", "handler": vault_search},
    "job_match": {"description": "Score a job description against vault facts.",
                  "inputSchema": {"type": "object", "properties": {"jd_text": {"type": "string"}},
                                  "required": ["jd_text"]}, "action": "read", "handler": job_match},
    "job_suggest_bullets": {"description": "Verbatim vault facts relevant to a JD, with fact ids.",
                            "inputSchema": {"type": "object", "properties": {"jd_text": {"type": "string"},
                                                                              "k": {"type": "integer"}},
                                            "required": ["jd_text"]}, "action": "draft",
                            "handler": suggest_bullets},
}

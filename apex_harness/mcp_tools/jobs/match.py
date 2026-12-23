"""JD match scoring against the vault's facts. Deterministic, no model, no network."""
from __future__ import annotations

from collections import Counter

from ...vault.store import Vault
from ...vault.text import content_words, tokens

GENERIC = frozenset(
    ["experience", "team", "work", "working", "ability", "strong", "skills", "role", "years", "year", "looking", "join", "company", "responsibilities", "requirements", "required", "preferred", "including", "knowledge", "understanding", "good", "excellent", "develop", "building", "build", "help", "support", "environment", "opportunity", "candidate", "position", "must", "should", "will", "new", "etc", "well", "able", "based", "using", "high", "level", "across"]
)


def jd_terms(jd_text: str) -> Counter:
    return Counter(t for t in tokens(jd_text) if t in content_words(t) and t not in GENERIC and len(t) > 2)


def match_score(vault: Vault, jd_text: str, top: int = 40) -> dict:
    """Weighted share of the JD's top terms that appear in vault facts (0-100).

    Each matched term lists up to three citable fact ids. A high score means
    the vault *contains evidence for* the terms, not that the candidate fits.
    """
    terms = jd_terms(jd_text).most_common(top)
    facts = vault.facts()
    index: dict[str, list[str]] = {}
    for fact in facts:
        for word in content_words(fact["text"]):
            index.setdefault(word, []).append(fact["id"])
    total = sum(w for _, w in terms)
    matched = {t: index[t][:3] for t, _ in terms if t in index}
    covered = sum(w for t, w in terms if t in matched)
    return {
        "score": round(100.0 * covered / total, 1) if total else 0.0,
        "terms_considered": len(terms),
        "matched": matched,
        "missing": [t for t, _ in terms if t not in matched],
    }

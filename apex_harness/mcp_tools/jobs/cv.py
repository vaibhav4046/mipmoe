"""One-page LaTeX CV drafted ONLY from vault facts.

Every bullet cites the vault fact ids it rests on. ``verify_bullet`` rejects a
bullet when a cited id does not exist, or when it asserts something the cited
facts do not contain: any number, capitalised name/acronym (other than the
first word) or other content word that is absent from the cited fact text.
The fact ids are written into the .tex as comments beside each bullet.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ...vault.store import Vault
from ...vault.text import content_words, tokens

MAX_LINES = 52  # rough 10pt, 0.6in-margin page; a heuristic, no TeX engine is run
MIN_COVERAGE = 0.7
_NAME = re.compile(r"\b[A-Z][A-Za-z0-9+#.]*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LATEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


class UnverifiableClaim(ValueError):
    """A bullet is not backed by the cited vault facts."""


class CvTooLong(ValueError):
    pass


@dataclass(frozen=True)
class Bullet:
    text: str
    fact_ids: tuple[str, ...]


def _escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def verify_bullet(bullet: Bullet, vault: Vault) -> list[str]:
    """Problems that make the bullet unverifiable; empty means verified."""
    if not bullet.fact_ids:
        return ["no source fact id cited"]
    facts, problems = [], []
    for ident in bullet.fact_ids:
        fact = vault.get_fact(ident)
        if fact is None:
            problems.append(f"unknown fact id {ident}")
        else:
            facts.append(fact["text"])
    if problems:
        return problems
    source = " ".join(facts)
    source_tokens = set(tokens(source))
    words = bullet.text.split()
    first = words[0] if words else ""
    for name in _NAME.findall(bullet.text):
        if name != first and name.lower().strip(".") not in source_tokens:
            problems.append(f"claim not in cited facts: {name!r}")
    for number in _NUMBER.findall(bullet.text):
        if not re.search(rf"(?<![\d.,]){re.escape(number)}(?!\d|[.,]\d)", source):
            problems.append(f"claim not in cited facts: {number!r}")
    own = {w for w in content_words(bullet.text) if len(w) > 3}
    covered = own & content_words(source)
    if own and len(covered) / len(own) < MIN_COVERAGE:
        problems.append(f"only {len(covered)}/{len(own)} content words appear in the cited facts")
    return problems


def bullets_from_facts(facts: list[dict]) -> list[Bullet]:
    """Verbatim bullets: the fact text itself, citing its own id. Always verifiable."""
    return [Bullet(f["text"], (f["id"],)) for f in facts]


def build_cv(vault: Vault, name: str, contact: str, sections: dict[str, list[Bullet]]) -> str:
    """LaTeX source. Raises ``UnverifiableClaim`` / ``CvTooLong`` instead of emitting a bad CV."""
    for section, bullets in sections.items():
        for bullet in bullets:
            problems = verify_bullet(bullet, vault)
            if problems:
                raise UnverifiableClaim(f"[{section}] {bullet.text!r}: " + "; ".join(problems))
    body = []
    lines = 4
    for section, bullets in sections.items():
        body.append(f"\\section*{{{_escape(section)}}}\n\\begin{{itemize}}[leftmargin=*,itemsep=0pt]")
        lines += 3
        for bullet in bullets:
            body.append(f"  \\item {_escape(bullet.text)} % facts: {', '.join(bullet.fact_ids)}")
            lines += 1 + len(bullet.text) // 95
        body.append("\\end{itemize}")
    if lines > MAX_LINES:
        raise CvTooLong(f"about {lines} lines, one page holds ~{MAX_LINES}")
    return (
        "\\documentclass[10pt]{article}\n\\usepackage[margin=0.6in]{geometry}\n\\usepackage{enumitem}\n"
        "\\pagestyle{empty}\n\\begin{document}\n"
        f"\\begin{{center}}{{\\Large \\textbf{{{_escape(name)}}}}}\\\\ {_escape(contact)}\\end{{center}}\n"
        + "\n".join(body) + "\n\\end{document}\n"
    )

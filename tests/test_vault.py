"""Vault: ingest, hybrid search, facts, and proof that nothing touches the network."""
from __future__ import annotations

import ast
import socket
from pathlib import Path

import pytest

import apex_harness.vault as vault_pkg
from apex_harness.vault import HashingEmbedder, Vault, fact_id
from apex_harness.vault import cli as vault_cli
from apex_harness.vault import text as vtext

CV = """# Profile
- Built a Python CLI for benchmarking sparse MoE inference on an RTX 3050.
- Reduced KV cache spill from 13.9 GiB to 5.7 GiB with a host KV tier.
Short.
Led a three person team shipping a LaTeX resume generator in 2025.
"""
CODE = '''
def parse_config(path):
    """load a config file"""
    return path


class KvTier:
    def spill(self):
        return 1
'''


@pytest.fixture
def vault(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "cv.md").write_text(CV, encoding="utf-8")
    (src / "tool.py").write_text(CODE, encoding="utf-8")
    (src / "notes.txt").write_text("Kernel notes: the GEMV kernel reaches 153 GB/s on sm_86.", encoding="utf-8")
    (src / "resume.tex").write_text("\\begin{itemize}\n\\item Wrote CUDA kernels for quantized GEMV decode.\n"
                                    "\\end{itemize}\n", encoding="utf-8")
    (src / "blob.bin").write_bytes(b"\x00\x01")
    v = Vault(tmp_path / "vault", HashingEmbedder())
    v.ingest_path(src)
    yield v, src
    v.close()


def test_ingest_counts_supported_files_and_skips_the_rest(vault) -> None:
    v, _ = vault
    stats = v.stats()
    assert stats["docs"] == 4 and stats["symbols"] >= 3 and stats["vectors"] == stats["chunks"]


def test_reingest_unchanged_is_idempotent_and_changed_replaces(vault) -> None:
    v, src = vault
    before = v.stats()
    v.ingest_path(src)
    assert v.stats() == before
    (src / "notes.txt").write_text("Entirely different note about banana bread recipes.", encoding="utf-8")
    v.ingest_path(src)
    assert v.stats()["docs"] == 4
    assert not any("153 GB/s" in h["text"] for h in v.search("GEMV 153"))
    assert v.search("banana bread")[0]["path"].endswith("notes.txt")


def test_bm25_finds_the_relevant_document(vault) -> None:
    v, _ = vault
    top = v.search("benchmarking sparse MoE inference RTX")[0]
    assert top["path"].endswith("cv.md") and "bm25" in top["legs"]


def test_symbol_index_finds_code_by_symbol_name(vault) -> None:
    v, _ = vault
    hits = v.search("parse_config")
    assert hits[0]["symbol"] == "parse_config" and "symbol" in hits[0]["legs"]


def test_vector_leg_contributes_when_an_embedder_is_present(vault, tmp_path: Path) -> None:
    v, _ = vault
    assert any("vector" in h["legs"] for h in v.search("quantized decode CUDA kernels"))
    plain = Vault(tmp_path / "plain")
    plain.ingest_path(tmp_path / "src")
    assert all("vector" not in h["legs"] for h in plain.search("quantized decode CUDA kernels"))
    plain.close()


def test_facts_are_stable_citable_and_skip_fragments(vault) -> None:
    v, _ = vault
    texts = {f["text"] for f in v.facts()}
    assert "Built a Python CLI for benchmarking sparse MoE inference on an RTX 3050." in texts
    assert "Short." not in texts
    ident = fact_id("Reduced KV cache spill from 13.9 GiB to 5.7 GiB with a host KV tier.")
    assert v.get_fact(ident)["line"] == 3 and v.get_fact("f-nope") is None
    assert fact_id("A  B c d") == fact_id("a b C d")


def test_code_symbols_become_facts(vault) -> None:
    v, _ = vault
    assert any("parse_config" in f["text"] for f in v.facts())


def test_pdf_ingest_uses_installed_pypdf_or_skips(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 not really")
    try:
        import pypdf  # noqa: F401
    except ImportError:
        assert vtext.read_text(pdf) is None
    else:
        with pytest.raises(Exception):  # noqa: B017 - malformed pdf is surfaced, not silently indexed
            vtext.read_text(pdf)


def test_oversized_and_unknown_files_are_skipped(tmp_path: Path, monkeypatch) -> None:
    big = tmp_path / "big.txt"
    big.write_text("x", encoding="utf-8")
    monkeypatch.setattr(vtext, "MAX_FILE_BYTES", 0)
    assert vtext.read_text(big) is None
    monkeypatch.undo()
    unknown = tmp_path / "x.unknown"
    unknown.write_text("data", encoding="utf-8")
    assert vtext.read_text(unknown) is None


def test_zero_network_calls_during_ingest_and_search(tmp_path: Path, monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("vault attempted network access")

    for name in ("connect", "connect_ex", "bind", "listen"):
        monkeypatch.setattr(socket.socket, name, boom)
    for name in ("create_connection", "getaddrinfo", "gethostbyname"):
        monkeypatch.setattr(socket, name, boom)
    src = tmp_path / "s"
    src.mkdir()
    (src / "a.md").write_text(CV, encoding="utf-8")
    (src / "b.py").write_text(CODE, encoding="utf-8")
    v = Vault(tmp_path / "v", HashingEmbedder())
    v.ingest_path(src)
    assert v.search("KV tier")
    assert v.facts() and v.stats()["docs"] == 2
    v.close()


def test_vault_sources_import_no_network_modules() -> None:
    banned = {"socket", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "websockets"}
    root = Path(vault_pkg.__file__).parent
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])
            assert not {n.split(".")[0] for n in names} & banned, f"{path.name} imports a network module"


def test_cli_ingest_search_facts_stats(tmp_path: Path, capsys) -> None:
    import argparse

    (tmp_path / "a.md").write_text(CV, encoding="utf-8")
    parser = argparse.ArgumentParser()
    vault_cli.register(parser.add_subparsers(dest="command", required=True))
    base = ["vault", "--dir", str(tmp_path / "v")]
    for extra in (["ingest", str(tmp_path / "a.md")], ["search", "KV tier"], ["facts"], ["stats"]):
        args = parser.parse_args(base + extra)
        assert args.func(args) == 0
    assert '"facts"' in capsys.readouterr().out

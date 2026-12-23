"""Tests for multi-root BM25 skill routing and token budget caps."""
import json
from pathlib import Path

import pytest

from apex_harness.agent.skills import MAX_SKILL_TOKENS, SkillError, SkillStore


def _write_skill(root: Path, name: str, description: str, body: str) -> None:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {json.dumps(description)}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_multi_root_discovery_and_precedence(tmp_path):
    apex_dir = tmp_path / ".apex/skills"
    claude_dir = tmp_path / ".claude/skills"
    proj_dir = tmp_path / "skills"
    external = tmp_path / "ext_skills"

    _write_skill(apex_dir, "cuda-kernel", "Primary workspace CUDA skill", "Apex CUDA body")
    _write_skill(claude_dir, "cuda-kernel", "Shadowed Claude CUDA skill", "Claude CUDA body")
    _write_skill(claude_dir, "blender-mesh", "Blender mesh topology cleanup", "Blender instructions")
    _write_skill(proj_dir, "pytest-repair", "Repair failing pytest suites", "Pytest instructions")
    _write_skill(external, "antislop-ui", "Avoid generic AI slop in web UI", "UI instructions")

    store = SkillStore(tmp_path, include_default_roots=True, extra_roots=[external])
    names = [item["name"] for item in store.index()]
    assert names == ["cuda-kernel", "blender-mesh", "pytest-repair", "antislop-ui"]

    found = store.search("cuda kernel", limit=1)
    assert len(found) == 1
    assert found[0].description == "Primary workspace CUDA skill"
    assert store.search("blender mesh", limit=1)[0].name == "blender-mesh"
    assert store.search("antislop web ui", limit=1)[0].name == "antislop-ui"


def test_route_caps_tokens_and_cuts_prompt_overhead_75_pct(tmp_path):
    claude_dir = tmp_path / ".claude/skills"
    total_all_chars = 0
    topics = [
        ("blender-rigging", "Blender armature rigging and weight painting"),
        ("cuda-gemv", "CUDA sm_86 warp-level GEMV kernel optimization"),
        ("pytest-tdd", "Pytest test-driven debugging workflow"),
        ("antislop-ui", "Clean typography layout web UI design"),
        ("docker-hardening", "Docker container security and loopback binding"),
        ("postgres-index", "PostgreSQL B-tree GIN query optimization"),
        ("rust-async", "Tokio async Rust channel patterns"),
        ("swift-actors", "Swift actor concurrency persistence"),
        ("django-orm", "Django queryset select_related prefetch"),
        ("laravel-queue", "Laravel Redis queue worker retry"),
        ("golang-fiber", "Go Fiber HTTP middleware tracing"),
        ("ffmpeg-video", "FFmpeg H264 encode and audio sync"),
        ("latex-tables", "LaTeX scientific paper table formatting"),
        ("graphql-schema", "GraphQL schema federation pagination"),
        ("k8s-network", "Kubernetes Calico network policy rules"),
    ]
    for name, desc in topics:
        body = f"Detailed guide for {name}. " + ("Step details and checks. " * 90)
        _write_skill(claude_dir, name, desc, body)
        total_all_chars += len(name) + len(desc) + len(body)

    store = SkillStore(tmp_path, include_default_roots=True)
    selected, rendered = store.route("optimize CUDA sm_86 GEMV kernel", limit=3, max_tokens=MAX_SKILL_TOKENS)
    assert 1 <= len(selected) <= 3
    assert selected[0].name == "cuda-gemv"
    assert len(rendered) <= MAX_SKILL_TOKENS * 4
    reduction = 1.0 - (len(rendered) / total_all_chars)
    assert reduction >= 0.75, f"expected >=75% reduction, got {reduction:.2%}"


def test_write_requires_verified_and_targets_apex_dir_only(tmp_path):
    store = SkillStore(tmp_path, include_default_roots=True)
    with pytest.raises(SkillError, match="verification"):
        store.write("unverified-skill", "desc", "body", verified=False)
    store.write("verified-skill", "desc", "body", verified=True)
    assert (tmp_path / ".apex/skills/verified-skill/SKILL.md").is_file()
    assert not (tmp_path / ".claude/skills/verified-skill/SKILL.md").exists()


def test_env_extra_skill_dirs_and_cross_root_read_and_cli_wiring(tmp_path, monkeypatch):
    ext = tmp_path / "plugin_skills"
    _write_skill(ext, "antislop-web", "Anti-slop UI guidance", "Clean web UI rules.")
    monkeypatch.setenv("APEX_EXTRA_SKILL_DIRS", str(ext))

    store = SkillStore.from_workspace(tmp_path)
    skill = store.read("antislop-web")
    assert skill.name == "antislop-web"
    assert "Clean web UI rules." in skill.body
    with pytest.raises(SkillError):
        store.read("../escape")

    from apex_harness import cli
    from apex_harness.daemon import profiles

    prof = profiles.get("fast-iq4")
    assert prof.verified is False
    assert "IQ4_NL" in (prof.model or "")
    parser = cli.build_parser()
    assert parser.parse_args(["hw-probe", "--out", "out.json"]).out == "out.json"
    assert parser.parse_args(["tabular-rank", "cands", "props.json"]).backend == "auto"


def test_list_includes_the_extra_folders(tmp_path):
    for root, name in ((tmp_path / ".apex" / "skills", "local-one"), (tmp_path / "extra", "far-one")):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\nbody\n", encoding="utf-8")
    assert [s.name for s in SkillStore(tmp_path, extra_roots=[tmp_path / "extra"]).list()] == ["local-one", "far-one"]

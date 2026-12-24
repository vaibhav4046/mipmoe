"""A model on huggingface.co by its address: what files it has, and whether the engine can run it.

Read only, through the guarded fetch of the agent's web tools. Nothing here downloads a model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .agent import web
from .library_sources import safe_path

HOST = "huggingface.co"
BAD_ADDRESS = "Paste the address of a model on https://huggingface.co, for example https://huggingface.co/owner/name-GGUF."
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
_NOT_A_MODEL = re.compile(r"mmproj|imatrix|mtp|dspark|dflash", re.I)     # helper files beside the model
# The text generation architectures of tools/llama_src/src/llama-arch.cpp. Embedding, speech and draft-only ones are left out.
ARCHS = frozenset("""
llama llama4 deci falcon grok gpt2 gptj gptneox mpt baichuan starcoder refact bloom stablelm qwen qwen2 qwen2moe qwen2vl qwen3
qwen3moe qwen3next qwen3vl qwen3vlmoe qwen35 qwen35moe qwen4exp phi2 phi3 phimoe plamo plamo2 plamo3 codeshell orion internlm2
minicpm minicpm3 gemma gemma2 gemma3 gemma3n gemma4 starcoder2 mamba mamba2 jamba falcon-h1 xverse command-r cohere2 cohere2moe
dbrx olmo olmo2 olmoe muse-glimmer openelm arctic deepseek deepseek2 deepseek32 chatglm glm4 glm4moe glm-dsa bitnet jais jais2
nemotron nemotron_h nemotron_h_moe exaone exaone4 exaone-moe rwkv6 rwkv6qwen2 rwkv7 arwkv7 granite granitemoe granitehybrid
bailingmoe bailingmoe2 dots1 arcee afmoe ernie4_5 ernie4_5-moe hunyuan-moe hunyuan-dense smollm3 gpt-oss lfm2 lfm2moe lfm3
smallthinker seed_oss apertus minimax-m2 mistral3 mistral4 kimi-linear inkling2 inkling2_loop
""".split())


def safe_file(path: str) -> bool:
    try:
        return safe_path(path) == path and path.endswith(".gguf")
    except ValueError:
        return False


def parse(address: str) -> tuple[str, str, str | None]:
    """(owner/name, revision, file or None) from an address on huggingface.co, or ValueError."""
    text = str(address).strip()
    url = urlsplit(text if "://" in text else "https://" + text)
    parts = [unquote(p) for p in url.path.split("/") if p]
    if url.scheme != "https" or url.netloc.lower() != HOST or len(parts) < 2 or not all(_NAME.fullmatch(p) for p in parts[:2]):
        raise ValueError(BAD_ADDRESS)
    repo, rest = "/".join(parts[:2]), parts[2:]
    if not rest:
        return repo, "main", None
    if rest[0] not in ("tree", "blob", "resolve") or len(rest) < 2 or not _NAME.fullmatch(rest[1]):
        raise ValueError(BAD_ADDRESS)
    file = "/".join(rest[2:])
    return repo, rest[1], file if rest[0] != "tree" and file else None


def _text(url: str) -> str:
    raw = web._get(url)
    if raw.cut:
        raise ValueError("The list of files of this model is too long to read.")
    return raw.text


def _json(path: str) -> object:
    try:
        return json.loads(_text(f"https://{HOST}/api/models/{path}"))
    except (web.WebError, OSError) as exc:
        raise ValueError(f"huggingface.co did not answer for this model. Check the address and the network. ({str(exc)[:200]})") from exc


def look(repo: str, revision: str = "main") -> dict:
    """The facts of a repository at one commit: {repo, revision, licence, arch, context, params_b, files: [{file, files}]}."""
    info = _json(f"{repo}/revision/{quote(revision)}" if revision != "main" else repo)
    if not isinstance(info, dict) or not re.fullmatch(r"[0-9a-f]{40}", str(info.get("sha"))):
        raise ValueError("huggingface.co gave an answer that Apex cannot read.")
    if info.get("gated") or info.get("private"):
        raise ValueError("This model needs you to sign in and accept terms on huggingface.co. Apex does not sign in.")
    # ponytail: the site states one architecture for the repository; a mixed repository would show at engine start
    gguf = info.get("gguf") or {}
    arch = gguf.get("architecture")
    if arch not in ARCHS:
        raise ValueError(f"The engine cannot run this model (architecture: {str(arch or 'not stated')[:40]}).")
    tree = _json(f"{repo}/tree/{info['sha']}?recursive=true")
    groups: dict[str, list[dict]] = {}
    for item in tree if isinstance(tree, list) else []:
        path = str(item.get("path", ""))
        if item.get("type") != "file" or not safe_file(path) or _NOT_A_MODEL.search(Path(path).name):
            continue
        sha = str((item.get("lfs") or {}).get("oid", ""))
        groups.setdefault(_SHARD.sub("", path), []).append(
            {"path": path, "size_bytes": int(item.get("size") or 0), "sha256": sha if re.fullmatch(r"[0-9a-f]{64}", sha) else None})
    files = []
    for group in groups.values():
        group.sort(key=lambda f: f["path"])
        shard = _SHARD.search(group[0]["path"])
        if not shard or len(group) == int(shard[2]):
            files.append({"file": group[0]["path"], "files": group})
    if not files:
        raise ValueError("There is no GGUF model file in this repository.")
    card = info.get("cardData") or {}
    return {"repo": repo, "revision": info["sha"], "licence": str(card.get("license_name") or card.get("license") or "not stated")[:60],
            "arch": arch, "context": gguf.get("context_length"), "params_b": round((gguf.get("total") or 0) / 1e9, 1),
            "files": sorted(files, key=lambda f: f["file"])}

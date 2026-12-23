"""Pack a finished engine build into one zip, with its SHA-256. Used by .github/workflows/engine-release.yml.

    python -m scripts.pack_engine <build>/bin <llama.cpp folder> <out.zip> [extra file ...]

NVIDIA files may not be in our release, so the script stops if it finds one.
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

NVIDIA = re.compile(r"(cublas|cudart|cufft|cusparse|cusolver|nvrtc|nvjitlink|nvml|nvcuda)", re.I)
WANTED = re.compile(r"^(llama-server(\.exe)?|(lib)?(llama|ggml|mtmd)[\w.\-]*\.(dll|so)(\.[\d.]+)?)$")
RUNTIME = re.compile(r"^(msvcp140\w*|vcruntime140\w*|vcomp140|concrt140)\.dll$", re.I)    # Microsoft allows an application to ship these


def pack(bin_dir: Path, source: Path, out: Path, extra: list[Path]) -> str:
    files = sorted(p for p in bin_dir.iterdir() if p.is_file() and WANTED.match(p.name)) + [p for p in extra if RUNTIME.match(p.name)]
    names = [p.name for p in files]
    banned = [p.name for p in [*files, *extra] if NVIDIA.search(p.name)]
    if banned:
        raise SystemExit(f"NVIDIA files may not be packed: {', '.join(banned)}")
    if not any(n.startswith("llama-server") for n in names) or not any("ggml-cuda" in n for n in names) or sum("ggml-cpu-" in n for n in names) < 2:
        raise SystemExit(f"the build is not complete: it needs llama-server, ggml-cuda and several ggml-cpu files. Found: {', '.join(names) or 'nothing'}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for path in files:      # a link is stored as the file it points to
            bundle.write(path, path.name)
        bundle.write(source / "LICENSE", "LICENSE-llama.cpp.txt")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="ascii", newline="\n")
    return digest


if __name__ == "__main__":
    target = Path(sys.argv[3])
    print(f'"{target.name}", "{pack(Path(sys.argv[1]), Path(sys.argv[2]), target, [Path(p) for p in sys.argv[4:]])}", {target.stat().st_size}')

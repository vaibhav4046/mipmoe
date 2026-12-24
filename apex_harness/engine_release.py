"""The prebuilt engine: which file belongs to this version of Apex, how to get it, check it and unpack it.

The engine is our build of the patched llama.cpp, made by ``.github/workflows/engine-release.yml``. The release holds no
NVIDIA file. The NVIDIA libraries that the engine needs come from the CUDA Toolkit if it is installed, otherwise from
NVIDIA's own packages on PyPI, in a private folder.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import secrets
import shutil
import stat
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx

from . import auth

TAG = "engine-v1"
RELEASES = "https://github.com/vaibhav4046/mipmoe/releases/download"
PYPI = "https://pypi.org/pypi"
BUILD_HINT = 'build it with scripts/build_llama_src.bat (Windows) or scripts/build_llama_src.sh (Linux); see "Building the engine" in README.md'
CUDA_MAJOR = 13
# NVIDIA's own packages. cublas names nvrtc as a requirement.
NVIDIA_PACKAGES = (("nvidia-cublas", "13.11.0.59"), ("nvidia-cuda-runtime", "13.5.76"), ("nvidia-cuda-nvrtc", "13.5.79"))
CHUNK = 1 << 20
MAX_UNPACKED = 8 * 2**30
MAX_MEMBERS = 5000


class DownloadError(RuntimeError):
    """A file could not be fetched, or it is not the file that this version expects. The text says what to do."""


@dataclass(frozen=True)
class Asset:
    file: str
    sha256: str | None = None       # filled in from the release; None means that no release exists yet
    size_bytes: int | None = None


# After a release: copy the two values for each file from the summary of the workflow run.
ASSETS = {
    "windows-x64": Asset("apex-engine-windows-x64.zip", "6c742f68248444a403b68677d2965bc7ceec2d4fe6c9ab462626898c575f274b", 220688247),
    "linux-x64": Asset("apex-engine-linux-x64.zip", "05b13028a8802397b3d973af2b6a5986171e21a00752c1a06212e587d96bb488", 240607525),
}


def home() -> Path:
    return auth.folder().parent


def platform_key() -> str:
    machine = {"amd64": "x64", "x86_64": "x64"}.get(platform.machine().lower(), platform.machine().lower())
    return f"{'windows' if sys.platform == 'win32' else 'linux' if sys.platform.startswith('linux') else sys.platform}-{machine}"


def engine_dir() -> Path:
    return home() / "engine" / TAG


def installed_binary() -> Path | None:
    """The downloaded engine of this version, if setup installed one."""
    path = engine_dir() / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    return path if path.is_file() else None


def asset() -> Asset:
    """The engine file for this computer. DownloadError when there is none."""
    found = ASSETS.get(platform_key())
    if found is None:
        raise DownloadError(f"there is no prebuilt engine for {platform_key()}: {BUILD_HINT}")
    if not found.sha256:
        raise DownloadError(f"no prebuilt engine is published yet for this version of Apex: {BUILD_HINT}")
    return found


# --- download and check -------------------------------------------------------------------------------------------------


def _safe_url(url: httpx.URL) -> bool:
    return url.scheme == "https" or auth.is_loopback(str(url))


def _check_url(request: httpx.Request) -> None:
    if not _safe_url(request.url):      # runs for every redirect too
        raise DownloadError(f"refused to download from {request.url.host} without encryption")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, sha256: str, size: int | None = None, progress: Callable[[int, int | None], None] | None = None) -> Path:
    """Fetch ``url`` to ``dest``. A stopped download continues; a file with another SHA-256 is deleted."""
    if dest.is_file() and sha256_of(dest) == sha256.lower():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    if have != size:
        try:
            _fetch(url, part, have, size, progress)
        except (httpx.HTTPError, OSError) as exc:
            raise DownloadError(f"the download of {dest.name} stopped ({type(exc).__name__}: {exc}). Run the same command again: it continues") from exc
    if sha256_of(part) != sha256.lower():
        part.unlink()
        raise DownloadError(f"{dest.name} is not the expected file (wrong SHA-256), so it was deleted. Run the command again. "
                            "If it fails again, do not use the file, and report it to the project")
    os.replace(part, dest)
    return dest


def _fetch(url: str, part: Path, have: int, size: int | None, progress) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    timeout = httpx.Timeout(60.0, connect=20.0)
    with httpx.Client(follow_redirects=True, timeout=timeout, event_hooks={"request": [_check_url]}) as client, \
            client.stream("GET", url, headers=headers) as reply:
        if reply.status_code == 404:
            raise DownloadError(f"{url} does not exist: {BUILD_HINT}")
        if reply.status_code == 416:    # the part does not match the file on the server
            part.unlink()
            raise DownloadError("the server refused to continue the download. Run the same command again: it starts from the beginning")
        reply.raise_for_status()
        resumed = reply.status_code == 206 and reply.headers.get("content-range", "").startswith(f"bytes {have}-")
        done = have if resumed else 0
        with part.open("ab" if resumed else "wb") as out:
            for block in reply.iter_bytes(CHUNK):
                done += len(block)
                if size is not None and done > size:
                    raise DownloadError(f"{url} is larger than expected; stopped")
                out.write(block)
                if progress:
                    progress(done, size)


# --- unpack ------------------------------------------------------------------------------------------------------------


def _check_member(item: zipfile.ZipInfo) -> None:
    name = item.orig_filename       # `filename` is cut at a zero byte and has its separators changed
    path = PurePosixPath(name)
    link = stat.S_ISLNK(item.external_attr >> 16)
    if (link or not name or path.is_absolute() or ".." in path.parts or re.search(r'[\\:\x00-\x1f<>"|?*]', name)
            or any(p.endswith((".", " ")) and p != "." for p in path.parts)):
        raise DownloadError(f"the archive holds an unsafe path ({name!r}); nothing was unpacked")


def unpack(archive: Path, dest: Path, keep: Callable[[str], bool] = lambda _name: True) -> Path:
    """Unpack into a new folder that replaces ``dest`` only when everything is written. No path can leave the folder."""
    work = dest.with_name(f"{dest.name}.{secrets.token_hex(4)}.new")
    try:
        with zipfile.ZipFile(archive) as bundle:
            items = bundle.infolist()
            for item in items:
                _check_member(item)
            if len(items) > MAX_MEMBERS or sum(item.file_size for item in items) > MAX_UNPACKED:
                raise DownloadError("the archive is much larger than expected; nothing was unpacked")
            work.mkdir(parents=True)
            for item in items:
                if not item.is_dir() and keep(item.filename):
                    bundle.extract(item, work)
                    if os.name != "nt":
                        (work / item.filename).chmod(0o755)
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(work, dest)
    except (OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        if isinstance(exc, DownloadError):
            raise
        raise DownloadError(f"could not unpack {archive.name}: {exc}. If the engine runs, stop it. Then run the command again") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dest


def install_engine(progress=None, base_url: str = RELEASES) -> Path:
    """Download, check and unpack the engine of this version. Returns the program."""
    item = asset()
    archive = download(f"{base_url}/{TAG}/{item.file}", home() / "downloads" / f"{TAG}-{item.file}", item.sha256, item.size_bytes, progress)
    unpack(archive, engine_dir())
    found = installed_binary()
    if found is None:
        raise DownloadError(f"{item.file} does not hold llama-server: {BUILD_HINT}")
    archive.unlink(missing_ok=True)
    return found


# --- NVIDIA libraries --------------------------------------------------------------------------------------------------


def _blas_name() -> str:
    return f"cublas64_{CUDA_MAJOR}.dll" if sys.platform == "win32" else f"libcublas.so.{CUDA_MAJOR}"


def nvidia_dirs() -> list[Path] | None:
    """Folders to add to the library path of the engine. Empty: the system finds the files. None: they are missing."""
    name = _blas_name()
    search = os.environ.get("PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH", "")
    if any((Path(p) / name).is_file() for p in search.split(os.pathsep) if p):
        return []
    roots = [value for key, value in sorted(os.environ.items()) if key.startswith(f"CUDA_PATH_V{CUDA_MAJOR}_") or key == "CUDA_PATH"]
    installed = [Path(root) / sub for root in roots for sub in ("bin", "bin/x64")]
    if sys.platform != "win32":      # on Windows these mean <drive>:\usr, a folder that another account can make
        installed += [Path("/usr/local/cuda/lib64"), Path("/usr/lib/x86_64-linux-gnu")]
    for folder in installed:
        if (folder / name).is_file():
            return [folder]
    private = home() / "nvidia"
    packages = [private / f"{package}-{version}" for package, version in NVIDIA_PACKAGES]
    if not all(p.is_dir() for p in packages):
        return None
    return sorted({f.parent for p in packages for f in p.rglob("*") if f.suffix == ".dll" or ".so" in f.name})


def nvidia_files(base_url: str = PYPI) -> list[dict]:
    """The NVIDIA packages for this computer that are not here yet: name, address, size and SHA-256, as PyPI states them."""
    wanted = "win_amd64" if sys.platform == "win32" else "x86_64"
    found = []
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True, event_hooks={"request": [_check_url]}) as client:
            for package, version in NVIDIA_PACKAGES:
                if (home() / "nvidia" / f"{package}-{version}").is_dir():
                    continue
                reply = client.get(f"{base_url}/{package}/{version}/json")
                reply.raise_for_status()
                file = next(u for u in reply.json()["urls"] if u["filename"].endswith(f"{wanted}.whl"))
                found.append({"package": package, "version": version, "url": file["url"], "size": int(file["size"]), "sha256": file["digests"]["sha256"]})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise DownloadError(f"PyPI did not list the NVIDIA libraries ({type(exc).__name__}). Run the command again, or install the NVIDIA CUDA Toolkit "
                            f"{CUDA_MAJOR}: https://developer.nvidia.com/cuda-downloads") from exc
    return found


def install_nvidia(files: list[dict], progress=None) -> None:
    for file in files:
        name = f"{file['package']}-{file['version']}"
        wheel = download(file["url"], home() / "downloads" / f"{name}.whl", file["sha256"], file["size"], progress)
        # the libraries and NVIDIA's licence text, nothing else
        unpack(wheel, home() / "nvidia" / name, lambda n: n.endswith(".dll") or ".so" in n or "license" in n.lower())
        wheel.unlink(missing_ok=True)


def library_env(binary: str | Path | None) -> dict[str, str]:
    """What the downloaded engine needs in its environment to find the NVIDIA libraries. Other engines need nothing."""
    ours = installed_binary()
    if binary is None or ours is None or Path(binary) != ours:
        return {}
    dirs = nvidia_dirs()
    if not dirs:
        return {}
    key = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    return {key: os.pathsep.join([*map(str, dirs), *filter(None, [os.environ.get(key)])])}

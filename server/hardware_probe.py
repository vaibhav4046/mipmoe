"""Cross-platform hardware discovery for MipMoE.

Reads only local, non-invasive sources (psutil, nvidia-smi/rocm-smi, DMI sysfs).
Never downloads weights, changes drivers, or mutates system configuration.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Windows WDDM silently falls back to Shared GPU Memory when VRAM is nearly full,
# which collapses decode throughput. Keep this headroom by default.
WINDOWS_VRAM_HEADROOM_MIB = 1536
OTHER_VRAM_HEADROOM_MIB = 768
KV_AND_ATTN_RESERVE_MIB = 1200


@dataclass
class HardwareProfile:
    os_name: str
    is_wsl: bool
    is_vm: bool
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpu_vendor: str
    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    vram_used_mb: int
    safe_vram_budget_mb: int
    recommended_moe_cache_mib: int
    recommended_cpu_share: float
    recommended_model: str
    recommended_ctx: int
    architecture: str


def _detect_wsl_and_vm() -> tuple[bool, bool]:
    release = platform.release().lower()
    is_wsl = "microsoft" in release or "wsl" in release
    is_vm = False
    if platform.system() == "Linux":
        for path in ("/sys/class/dmi/id/product_name", "/sys/class/dmi/id/sys_vendor"):
            try:
                text = Path(path).read_text(encoding="utf-8", errors="ignore").lower()
            except OSError:
                continue
            if any(k in text for k in ("kvm", "qemu", "vmware", "virtualbox", "hyper-v", "xen")):
                is_vm = True
                break
    return is_wsl, is_vm


def _detect_gpu() -> tuple[str, str, int, int]:
    """Return (vendor, name, total_vram_mb, free_vram_mb). VRAM 0 means no dedicated GPU."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=6,
            ).strip().splitlines()
            if out:
                parts = [p.strip() for p in out[0].split(",")]
                if len(parts) >= 3:
                    return "nvidia", parts[0], int(float(parts[1])), int(float(parts[2]))
        except Exception:
            pass  # nvidia-smi present but no usable GPU/driver (common on laptops)

    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        total_mb = int(psutil.virtual_memory().total / (1024 ** 2))
        usable = int(total_mb * 0.72)
        return "apple_metal", "Apple Silicon Unified GPU", usable, usable

    if shutil.which("rocm-smi"):
        try:
            subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True, timeout=6)
            return "amd_rocm", "AMD ROCm GPU", 8192, 6144
        except Exception:
            pass

    return "cpu_only", "CPU Only (no dedicated GPU detected)", 0, 0


def _select_model(ram_total_gb: float) -> tuple[str, int, str]:
    registry = PROJECT_ROOT / "configs" / "model_registry.json"
    if registry.exists():
        try:
            data = json.loads(registry.read_text(encoding="utf-8"))
            for profile in data.get("profiles", []):
                if float(profile["min_ram_gb"]) <= ram_total_gb <= float(profile["max_ram_gb"]):
                    return (
                        profile["hf_model"],
                        int(profile["recommended_ctx"]),
                        profile["architecture"],
                    )
        except (OSError, ValueError, KeyError, TypeError):
            pass  # fall back to built-in tiers below

    if ram_total_gb < 14:
        return "unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL", 16384, "dense"
    if ram_total_gb < 22:
        return "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS", 16384, "moe"
    if ram_total_gb < 31:
        return "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS", 32768, "moe"
    return "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", 32768, "moe"


def probe_hardware() -> HardwareProfile:
    os_name = platform.system()
    is_wsl, is_vm = _detect_wsl_and_vm()
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(PROJECT_ROOT))

    ram_total_gb = round(vm.total / (1024 ** 3), 2)
    ram_available_gb = round(vm.available / (1024 ** 3), 2)
    disk_free_gb = round(disk.free / (1024 ** 3), 2)

    gpu_vendor, gpu_name, vram_total, vram_free = _detect_gpu()
    vram_used = max(0, vram_total - vram_free) if vram_total > 0 else 0

    headroom = WINDOWS_VRAM_HEADROOM_MIB if os_name == "Windows" else OTHER_VRAM_HEADROOM_MIB
    safe_vram = max(0, vram_total - headroom) if vram_total > 0 else 0
    moe_cache_mib = max(0, safe_vram - KV_AND_ATTN_RESERVE_MIB)
    moe_cache_mib = (moe_cache_mib // 64) * 64  # llama.cpp likes aligned MiB values

    if vram_total == 0:
        cpu_share = 1.0
    elif vram_total <= 8192:
        cpu_share = 0.5
    else:
        cpu_share = 0.2

    model_id, ctx, architecture = _select_model(ram_total_gb)

    return HardwareProfile(
        os_name=os_name,
        is_wsl=is_wsl,
        is_vm=is_vm,
        cpu_cores_physical=max(1, psutil.cpu_count(logical=False) or 2),
        cpu_cores_logical=max(1, psutil.cpu_count(logical=True) or 2),
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        disk_free_gb=disk_free_gb,
        gpu_vendor=gpu_vendor,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        vram_used_mb=vram_used,
        safe_vram_budget_mb=safe_vram,
        recommended_moe_cache_mib=moe_cache_mib,
        recommended_cpu_share=cpu_share,
        recommended_model=model_id,
        recommended_ctx=ctx,
        architecture=architecture,
    )


def profile_as_dict() -> dict:
    return asdict(probe_hardware())


if __name__ == "__main__":
    print(json.dumps(profile_as_dict(), indent=2))

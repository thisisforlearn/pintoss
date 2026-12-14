"""Local laptop runner helpers (Windows Intel Iris Xe + i5-1335U).

Copyright © 2026 Vaibhav · pintoss · GPL-3.0-only (see LICENSE).

Reality this encodes: the Iris Xe is UMA — GPU shares system RAM and
bandwidth with the CPU. Vulkan `mul_mat_id` (MoE expert) kernels have
historically been incomplete, so pintoss always benches Vulkan (-ngl 99)
against CPU (-ngl 0) and keeps the winner. Context/KV sizing is derived
from detected RAM instead of a magic number.
"""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from pathlib import Path


def detect_ram_gb() -> float | None:
    """Total physical RAM in GiB, or None if undetectable."""
    try:
        if platform.system() == "Windows":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024**3)
            return None
        pages = os.sysconf("SC_PHYS_PAGES")  # Linux
        size = os.sysconf("SC_PAGE_SIZE")
        return pages * size / (1024**3)
    except Exception:
        return None


@dataclass(frozen=True)
class RunnerRecommendation:
    model_gb: float
    ram_gb: float | None
    recommended_ctx: int
    kv_cache_type: str
    ngl_options: tuple[int, ...]
    notes: tuple[str, ...]


def recommend(model_bytes: int, ram_gb: float | None) -> RunnerRecommendation:
    model_gb = model_bytes / (1024**3)
    ram = ram_gb if ram_gb else 16.0
    # Reserve ~4 GiB for Windows/apps + ~1 GiB compute buffers. F16 KV for
    # gpt-oss-20b is roughly 115-230 KB/token (24 layers, GQA); q8_0 halves it.
    budget_gb = max(1.0, ram - 5.0)
    kv_budget = max(0.25, budget_gb - model_gb)
    # Conservative per-token KV estimates (q8_0): 256 bytes/token/layer-ish
    # planning figure -> use tokens = kv_gb * 2^30 / 131072 (~128 KiB/token).
    tokens_by_kv = int(kv_budget * (1024**3) / 131072)
    ctx = 4096
    for candidate in (32768, 16384, 8192, 4096, 2048):
        if tokens_by_kv >= candidate:
            ctx = candidate
            break
    ram_label = f"detected {ram:.1f} GiB" if ram_gb else "UNKNOWN, assumed 16 GiB"
    notes_list = [
        f"model {model_gb:.1f} GiB, RAM {ram_label}",
        "Bench -ngl 99 (Vulkan) vs -ngl 0 (CPU AVX2); Iris Xe MoE kernels may fall back.",
        "Try -t 4..8 on the 2P+8E i5-1335U; more threads often hurt.",
        "If llama.cpp warns about KV size or Windows pages, halve -c.",
    ]
    kv_type = "q8_0"
    if model_gb > budget_gb:
        notes_list.insert(
            0,
            f"WARNING: model ({model_gb:.1f} GiB) exceeds usable RAM budget "
            f"({budget_gb:.1f} GiB after OS reserve) -- expect paging/OOM; "
            "use a smaller quant, ctx 2048, and q4_0 KV cache.",
        )
        ctx = 2048
        kv_type = "q4_0"
    return RunnerRecommendation(
        model_gb=model_gb,
        ram_gb=ram_gb,
        recommended_ctx=ctx,
        kv_cache_type=kv_type,
        ngl_options=(99, 0),
        notes=tuple(notes_list),
    )


def cli_command(
    model: str | Path,
    *,
    ngl: int = 99,
    ctx: int = 8192,
    threads: int = 4,
    kv_type: str = "q8_0",
    binary: str = "llama-cli",
    prompt: str | None = None,
) -> list[str]:
    cmd = [
        binary,
        "-m",
        str(model),
        "-ngl",
        str(ngl),
        "-c",
        str(ctx),
        "--cache-type-k",
        kv_type,
        "--cache-type-v",
        kv_type,
        "-t",
        str(threads),
    ]
    if prompt:
        cmd += ["-p", prompt]
    return cmd


def recommended_commands(
    model: str | Path, model_bytes: int, binary: str = "llama-cli"
) -> list[dict]:
    rec = recommend(model_bytes, detect_ram_gb())
    return [
        {
            "label": "Vulkan (try first)",
            "argv": cli_command(model, ngl=99, ctx=rec.recommended_ctx, binary=binary),
        },
        {
            "label": "CPU AVX2 fallback",
            "argv": cli_command(model, ngl=0, ctx=rec.recommended_ctx, threads=8, binary=binary),
        },
    ]

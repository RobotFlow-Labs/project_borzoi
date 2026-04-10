"""Backend resolution helpers for CUDA, MLX, or CPU."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    backend: str
    torch_device: torch.device


def _resolve_backend() -> str:
    requested = os.environ.get("ANIMA_BACKEND", "auto").lower()
    if requested in {"cpu", "cuda", "mlx"}:
        return requested

    try:
        import mlx.core as mx  # noqa: F401

        return "mlx"
    except ModuleNotFoundError:
        return "cuda" if torch.cuda.is_available() else "cpu"


def get_backend() -> str:
    return _resolve_backend()


def get_device() -> DeviceInfo:
    backend = get_backend()
    if backend == "cuda" and torch.cuda.is_available():
        return DeviceInfo(backend="cuda", torch_device=torch.device("cuda"))
    return DeviceInfo(backend=backend, torch_device=torch.device("cpu"))

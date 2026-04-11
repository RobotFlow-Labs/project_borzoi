"""Export helpers for BORZOI training artifacts.

The full pipeline emits ``pth -> safetensors -> ONNX -> TensorRT FP16/FP32``.
Training is blocked while the GPUs are committed to NIGHTHAWK, so this module
only exposes the plumbing that future training runs will call. Each step has
a dry-run path so the scaffold can be exercised and tested without the
TensorRT toolchain present.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass(slots=True)
class ExportPaths:
    pth: Path
    safetensors: Path
    onnx: Path
    trt_fp16: Path
    trt_fp32: Path


def build_export_paths(root: Path, name: str) -> ExportPaths:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    return ExportPaths(
        pth=base / f"{name}.pth",
        safetensors=base / f"{name}.safetensors",
        onnx=base / f"{name}.onnx",
        trt_fp16=base / f"{name}_fp16.engine",
        trt_fp32=base / f"{name}_fp32.engine",
    )


def save_pth(model: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def save_safetensors(model: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import save_file  # type: ignore
    except ImportError:
        # Fallback: dump state dict to pth next to the target so downstream
        # tooling still has something to pick up.
        torch.save(model.state_dict(), path.with_suffix(".pth"))
        return path.with_suffix(".pth")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path))
    return path


def export_onnx(
    model: nn.Module,
    path: Path,
    dummy_rgb: torch.Tensor,
    dummy_ir: torch.Tensor,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_rgb, dummy_ir),
            str(path),
            input_names=["rgb", "ir"],
            output_names=["rgb_fused", "ir_fused"],
            dynamic_axes={
                "rgb": {0: "batch"},
                "ir": {0: "batch"},
                "rgb_fused": {0: "batch"},
                "ir_fused": {0: "batch"},
            },
            opset_version=18,
        )
    return path


def build_tensorrt_engine(onnx_path: Path, engine_path: Path, *, fp16: bool) -> Path | None:
    """Build a TensorRT engine if the toolchain is available, else return None."""

    try:
        import tensorrt as trt  # type: ignore
    except ImportError:
        return None

    logger = trt.Logger(trt.Logger.WARNING)
    builder: object | None = None
    network: object | None = None
    parser: object | None = None
    config: object | None = None
    try:
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, logger)
        with onnx_path.open("rb") as handle:
            if not parser.parse(handle.read()):
                return None
        config = builder.create_builder_config()
        # Cap workspace at 2 GB so concurrent L4 jobs (NIGHTHAWK mega build)
        # do not starve for memory during TRT compilation.
        try:
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        except AttributeError:
            # older TRT uses max_workspace_size
            config.max_workspace_size = 2 << 30  # type: ignore[attr-defined]
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            return None
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.write_bytes(serialized)
        return engine_path
    finally:
        for obj in (parser, network, config, builder):
            if obj is not None:
                del obj

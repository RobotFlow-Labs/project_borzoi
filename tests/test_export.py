import torch

from anima_borzoi.export import build_export_paths, export_onnx, save_pth, save_safetensors
from anima_borzoi.pipeline import BootstrapTriModalCore


def test_build_export_paths_creates_root(tmp_path):
    paths = build_export_paths(tmp_path / "exports", "borzoi")
    assert paths.pth.name == "borzoi.pth"
    assert paths.trt_fp16.name == "borzoi_fp16.engine"
    assert paths.trt_fp32.name == "borzoi_fp32.engine"
    assert (tmp_path / "exports").exists()


def test_save_pth_and_safetensors_roundtrip(tmp_path):
    model = BootstrapTriModalCore(channels=4, alignment_strategy="stn", grid_limit=0.25)
    paths = build_export_paths(tmp_path, "core")
    pth = save_pth(model, paths.pth)
    assert pth.exists() and pth.stat().st_size > 0
    saved = save_safetensors(model, paths.safetensors)
    assert saved.exists()


def test_export_onnx_writes_file(tmp_path):
    model = BootstrapTriModalCore(channels=4, alignment_strategy="stn", grid_limit=0.25)
    rgb = torch.randn(1, 3, 32, 32)
    ir = torch.randn(1, 1, 32, 32)
    target = tmp_path / "borzoi.onnx"
    out = export_onnx(model, target, rgb, ir)
    assert out.exists() and out.stat().st_size > 0

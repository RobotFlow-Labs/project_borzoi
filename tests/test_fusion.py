import torch

from anima_borzoi.fusion import OGAAFusionBlock


def test_fusion_block_preserves_feature_shapes():
    block = OGAAFusionBlock(channels=8, strategy="stn")
    rgb = torch.randn(2, 8, 16, 16)
    ir = torch.randn(2, 8, 16, 16)
    fused_rgb, fused_ir = block(rgb, ir)
    assert fused_rgb.shape == rgb.shape
    assert fused_ir.shape == ir.shape

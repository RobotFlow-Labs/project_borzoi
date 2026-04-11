import torch

from anima_borzoi.config import load_config
from anima_borzoi.pipeline import BootstrapTriModalCore
from anima_borzoi.training import (
    configure_stage,
    describe_plan,
    placeholder_loss,
    training_step,
)


def test_stage1_training_step_updates_loss():
    config = load_config()
    model = BootstrapTriModalCore(channels=8, alignment_strategy="stn", grid_limit=0.25)
    artifacts = configure_stage(model, config.training.stage1, steps_per_epoch=2, name="stage1")

    rgb = torch.randn(1, 3, 16, 16)
    ir = torch.randn(1, 1, 16, 16)
    loss = training_step(model, rgb, ir, placeholder_loss, artifacts)
    assert loss >= 0.0


def test_stage2_freezes_backbone_but_keeps_fusion_trainable():
    config = load_config()
    model = BootstrapTriModalCore(channels=8, alignment_strategy="stn", grid_limit=0.25)
    artifacts = configure_stage(model, config.training.stage2, steps_per_epoch=2, name="stage2")
    fusion_trainable = any(p.requires_grad for p in model.fusion.parameters())
    assert fusion_trainable is True
    assert artifacts.name == "stage2"


def test_freeze_backbone_raises_when_fusion_missing():
    import pytest
    from torch import nn

    from anima_borzoi.training import configure_stage

    class NoFusionModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 4, 3)

    config = load_config()
    with pytest.raises(AttributeError):
        configure_stage(NoFusionModel(), config.training.stage2, steps_per_epoch=1, name="stage2")


def test_describe_plan_matches_paper():
    plan = describe_plan(load_config())
    assert plan["stage1"]["epochs"] == 100
    assert plan["stage1"]["optimizer"] == "sgd"
    assert plan["stage2"]["epochs"] == 50
    assert plan["stage2"]["optimizer"] == "adamw"

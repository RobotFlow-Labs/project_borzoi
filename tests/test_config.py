from anima_borzoi.config import load_config


def test_default_config_uses_yolo26():
    config = load_config()
    assert config.detector.family == "yolo26"
    assert config.training.stage1.epochs == 100
    assert config.training.stage2.optimizer == "adamw"

"""Dataset discovery and MM-UAV indexing utilities."""

from __future__ import annotations

from pathlib import Path

from .config import BorzoiConfig
from .types import SequencePaths


def discover_named_path(root: Path, needle: str) -> Path | None:
    if not root.exists():
        return None
    for candidate in root.rglob("*"):
        if needle.lower() in candidate.name.lower():
            return candidate
    return None


def build_asset_status(config: BorzoiConfig) -> dict[str, str]:
    shared = Path(config.paths.dataset_volume)
    found = {
        "VisDrone": Path(config.paths.visdrone_root).exists(),
        "MM-UAV": bool(config.paths.mm_uav_root) and Path(config.paths.mm_uav_root).exists(),
        "UAVDT": bool(config.paths.uavdt_root) and Path(config.paths.uavdt_root).exists(),
        "DroneVehicle": bool(config.paths.dronevehicle_root) and Path(config.paths.dronevehicle_root).exists(),
        "SeaDronesSee": bool(config.paths.seadronessee_root) and Path(config.paths.seadronessee_root).exists(),
        "1.8M Mega UAV": bool(config.paths.mega_uav_root) and Path(config.paths.mega_uav_root).exists(),
    }
    if shared.exists() and not found["VisDrone"]:
        found["VisDrone"] = discover_named_path(shared, "visdrone") is not None
    return {key: ("FOUND" if value else "MISSING") for key, value in found.items()}


def enumerate_mm_uav_sequences(root: str | Path) -> list[SequencePaths]:
    base = Path(root)
    if not base.exists():
        return []

    sequences: list[SequencePaths] = []
    for split_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        for seq_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            rgb_dir = seq_dir / "rgb_frame"
            ir_dir = seq_dir / "ir_frame"
            event_dir = seq_dir / "event_frame"
            if not rgb_dir.exists() or not ir_dir.exists():
                continue
            sequences.append(
                SequencePaths(
                    root=seq_dir,
                    rgb_dir=rgb_dir,
                    ir_dir=ir_dir,
                    event_dir=event_dir if event_dir.exists() else None,
                    gt_rgb=(seq_dir / "gt_rgb" / "gt.txt") if (seq_dir / "gt_rgb" / "gt.txt").exists() else None,
                    gt_ir=(seq_dir / "gt_ir" / "gt.txt") if (seq_dir / "gt_ir" / "gt.txt").exists() else None,
                )
            )
    return sequences

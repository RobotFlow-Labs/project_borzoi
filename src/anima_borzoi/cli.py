"""CLI entrypoint for BORZOI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .config import load_config
from .data import build_asset_status, enumerate_mm_uav_sequences
from .device import get_device
from .pipeline import build_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BORZOI tri-modal tracking bootstrap")
    parser.add_argument("--config", default=None, help="Optional TOML override")
    parser.add_argument("--print-summary", action="store_true", help="Print config summary")
    parser.add_argument("--check-assets", action="store_true", help="Print detected asset status")
    parser.add_argument("--scan-mm-uav", action="store_true", help="Scan MM-UAV root if configured")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    if args.print_summary:
        summary = build_summary(config)
        device = get_device()
        print(json.dumps({**asdict(summary), "backend": device.backend}, indent=2))

    if args.check_assets:
        print(json.dumps(build_asset_status(config), indent=2))

    if args.scan_mm_uav and config.paths.mm_uav_root:
        sequences = enumerate_mm_uav_sequences(config.paths.mm_uav_root)
        print(json.dumps({"sequence_count": len(sequences)}, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

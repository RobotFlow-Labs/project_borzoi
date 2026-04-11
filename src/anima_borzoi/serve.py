"""Module-level entrypoint used by Dockerfile.serve and anima_module.yaml."""

from __future__ import annotations

import os

import uvicorn

from .api import create_app


def main() -> None:
    host = os.environ.get("BORZOI_HOST", "0.0.0.0")
    port = int(os.environ.get("BORZOI_PORT", "8080"))
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

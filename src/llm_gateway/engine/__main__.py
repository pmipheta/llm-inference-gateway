from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from ..app import configure_logging
from ..config import load_engine_config
from .server import create_engine_app

_DEFAULT = Path(__file__).resolve().parents[3] / "configs" / "amd.engine.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local AMD ROCm Transformers engine")
    parser.add_argument("--config", default=os.environ.get("ENGINE_CONFIG", str(_DEFAULT)))
    args = parser.parse_args()
    config = load_engine_config(args.config)
    configure_logging(config.server.log_level)
    logging.getLogger("llm_gateway.engine").info("Starting engine on %s:%s", config.server.host, config.server.port)
    uvicorn.run(
        create_engine_app(config),
        host=config.server.host,
        port=config.server.port,
        log_level=config.server.log_level,
        access_log=False,
    )


if __name__ == "__main__":
    main()

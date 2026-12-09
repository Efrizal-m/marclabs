"""Jalankan server: python -m marclabs_mcp (membaca konfigurasi dari environment)."""

from __future__ import annotations

import logging
import sys

import uvicorn

from . import __version__
from .config import ConfigError, load_config
from .server import create_app


def main() -> int:
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"Konfigurasi salah: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # jangan log URL request ke Runpod
    log = logging.getLogger("marclabs_mcp")
    log.info(
        "marclabs-mcp %s | MCP: %s/mcp | endpoint Runpod: %s | webhook: %s | data: %s",
        __version__, cfg.public_base_url, cfg.runpod_endpoint_id, "aktif" if cfg.use_webhook else "nonaktif",
        cfg.data_dir,
    )
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
        access_log=False,  # path /mcp/<token> tidak boleh masuk log
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1",
        lifespan="on",
        timeout_keep_alive=30,
        timeout_graceful_shutdown=5,  # get_voiceover bisa menunggu 120 s; jangan sampai systemd SIGKILL
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

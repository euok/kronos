"""Start the console API on a loopback interface only."""

from __future__ import annotations

import ipaddress
import os

import uvicorn

from .app import LOOPBACK_HOST


def main() -> None:
    container_network = os.environ.get("KRONOS_CONSOLE_DOCKER_NETWORK") == "1"
    if container_network:
        host = "0.0.0.0"
    else:
        host = os.environ.get("KRONOS_CONSOLE_HOST", LOOPBACK_HOST)
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError as error:
            raise RuntimeError("Console API host must be a loopback IP address") from error
        if not is_loopback:
            raise RuntimeError("Console API may bind only to a loopback IP address")
    port = int(os.environ.get("KRONOS_CONSOLE_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("KRONOS_CONSOLE_PORT must be between 1 and 65535")
    uvicorn.run(
        "console.api.app:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()

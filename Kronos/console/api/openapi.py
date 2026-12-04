"""Generate the committed OpenAPI schema for client generation."""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import tempfile
from typing import Any

from .app import create_app


DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "openapi.json"


def generate_openapi(path: str | Path = DEFAULT_SCHEMA_PATH) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kronos-openapi-") as temporary:
        temporary_path = Path(temporary)
        application = create_app(
            token=secrets.token_urlsafe(32),
            runs_dir=temporary_path / "runs",
            data_dir=temporary_path / "data",
        )
        try:
            schema: dict[str, Any] = application.openapi()
            target.write_text(
                json.dumps(schema, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
        finally:
            application.state.job_manager.shutdown()
    return target


if __name__ == "__main__":
    print(generate_openapi())

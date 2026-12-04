"""Atomic JSON persistence for replay run records and results."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
import uuid


def json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return json_safe(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Run data cannot contain NaN or infinity")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported run data value: {type(value).__name__}")


class RunStore:
    """Persist run metadata and results under an opaque UUID run directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, run_id: str, record: Mapping[str, Any]) -> None:
        directory = self._run_directory(run_id)
        directory.mkdir(parents=True, exist_ok=False)
        self._write_json(directory / "run.json", dict(record))

    def update(
        self,
        run_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        error_code: str | None = None,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
    ) -> dict[str, Any]:
        directory = self._run_directory(run_id)
        record_path = directory / "run.json"
        with record_path.open("r", encoding="utf-8") as record_file:
            record = json.load(record_file)
        record["status"] = status
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        record["error_code"] = error_code
        if model_revision is not None:
            record["model_revision"] = model_revision
        if tokenizer_revision is not None:
            record["tokenizer_revision"] = tokenizer_revision
        if result is not None:
            self._write_json(directory / "result.json", dict(result))
            record["result_file"] = "result.json"
        if artifacts is not None:
            for section in ("bars", "decisions"):
                values = artifacts.get(section)
                if not isinstance(values, list):
                    raise ValueError(f"Replay artifacts must include a {section} list")
                self._write_json(
                    directory / f"{section}.json",
                    {section: values},
                )
            record["artifacts_available"] = True
        self._write_json(record_path, record)
        return record

    def get(self, run_id: str) -> dict[str, Any] | None:
        directory = self._run_directory(run_id)
        record_path = directory / "run.json"
        if not record_path.is_file():
            return None
        with record_path.open("r", encoding="utf-8") as record_file:
            record = json.load(record_file)
        result_file = record.get("result_file")
        if result_file:
            if result_file != "result.json":
                raise ValueError("Run record contains an unsupported result file")
            with (directory / "result.json").open(
                "r",
                encoding="utf-8",
            ) as result_stream:
                record["result"] = json.load(result_stream)
        return record

    def list(self) -> list[dict[str, Any]]:
        records = []
        for record_path in self.root.glob("*/run.json"):
            with record_path.open("r", encoding="utf-8") as record_file:
                records.append(json.load(record_file))
        return sorted(
            records,
            key=lambda record: record.get("created_at", ""),
            reverse=True,
        )

    def get_artifact(self, run_id: str, section: str) -> list[dict[str, Any]] | None:
        if section not in {"bars", "decisions"}:
            raise ValueError("Unsupported replay artifact section")
        artifact_path = self._run_directory(run_id) / f"{section}.json"
        if not artifact_path.is_file():
            return None
        with artifact_path.open("r", encoding="utf-8") as artifact_stream:
            payload = json.load(artifact_stream)
        values = payload.get(section) if isinstance(payload, dict) else None
        if not isinstance(values, list):
            raise ValueError(f"Persisted {section} artifact is invalid")
        return values

    def _run_directory(self, run_id: str) -> Path:
        try:
            parsed = uuid.UUID(hex=run_id)
        except (ValueError, AttributeError) as error:
            raise ValueError("run_id must be a UUID hex string") from error
        canonical_id = parsed.hex
        if canonical_id != run_id:
            raise ValueError("run_id must be a canonical UUID hex string")
        return self.root / canonical_id

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
                delete=False,
            ) as output:
                temp_path = Path(output.name)
                json.dump(
                    json_safe(payload),
                    output,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        except Exception:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise


__all__ = ["RunStore", "json_safe"]

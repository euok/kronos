"""Serialized background replay jobs and their progress event history."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from .models import JobEvent, ReplayJobRequest, ReplayJobResponse
from .storage import RunStore
from services.strategy_profile import StrategyProfile


ReplayExecutor = Callable[
    [ReplayJobRequest, str, Callable[[int, int], None]],
    tuple[Mapping[str, Any], str, str]
    | tuple[Mapping[str, Any], str, str, Mapping[str, Any]],
]
JobStatus = Literal["queued", "running", "completed", "failed"]
JobEventType = Literal["queued", "started", "progress", "completed", "failed"]

LOGGER = logging.getLogger("kronos.console.jobs")


@dataclass
class _Job:
    job_id: str
    status: JobStatus
    progress: int
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error_code: str | None = None
    events: list[JobEvent] = field(default_factory=list)


def build_run_metadata(request: ReplayJobRequest) -> dict[str, Any]:
    config = request.model_dump(mode="json")
    canonical_config = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    config_digest = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()
    if request.forecaster_mode == "stub":
        model_revision = "stub-forecaster-v1"
        tokenizer_revision = "stub-tokenizer-v1"
    else:
        model_revision = request.model
        tokenizer_revision = request.tokenizer
    profile_sha = None
    try:
        project_root = Path(__file__).resolve().parents[2]
        profile = StrategyProfile.load(project_root / request.profile)
        profile_sha = profile.sha256
    except (OSError, KeyError, ValueError, AttributeError):
        profile_sha = "not_found"
    return {
        "config": config,
        "config_digest": config_digest,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "code_git_commit": _code_git_commit(),
        "seed": request.seed,
        "strategy_profile_sha256": profile_sha,
        "explicit_overrides": list(request.overrides),
    }


def _code_git_commit() -> str:
    import subprocess
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


class JobManager:
    def __init__(
        self,
        run_store: RunStore,
        replay_executor: ReplayExecutor,
    ) -> None:
        self.run_store = run_store
        self.replay_executor = replay_executor
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._recover_orphaned_jobs()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-console-replay",
        )

    def _recover_orphaned_jobs(self) -> None:
        for record in self.run_store.list():
            if record.get("status") not in {"queued", "running"}:
                continue
            job_id = record.get("run_id")
            if not isinstance(job_id, str):
                raise ValueError("Persisted replay job has no valid run_id")
            created_at = self._stored_datetime(record.get("created_at"), "created_at")
            failed_record = self.run_store.update(
                job_id,
                status="failed",
                error_code="interrupted_by_restart",
            )
            updated_at = self._stored_datetime(
                failed_record.get("updated_at"),
                "updated_at",
            )
            job = _Job(
                job_id=job_id,
                status="failed",
                progress=0,
                created_at=created_at,
                updated_at=updated_at,
                error_code="interrupted_by_restart",
            )
            self._emit(
                job,
                "failed",
                "Replay interrupted by console API restart",
                0,
            )
            self._jobs[job_id] = job

    @staticmethod
    def _stored_datetime(value: Any, field_name: str) -> datetime:
        if not isinstance(value, str):
            raise ValueError(f"Persisted replay job {field_name} is invalid")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(
                f"Persisted replay job {field_name} is invalid"
            ) from error
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def submit(self, request: ReplayJobRequest) -> ReplayJobResponse:
        job_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc)
        metadata = build_run_metadata(request)
        self.run_store.create(
            job_id,
            {
                "run_id": job_id,
                "status": "queued",
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
                **metadata,
                "result_file": None,
                "error_code": None,
            },
        )
        job = _Job(
            job_id=job_id,
            status="queued",
            progress=0,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._emit(job, "queued", "Replay queued", 0)
        self._executor.submit(self._execute, job_id, request)
        return self.get(job_id)

    def get(self, job_id: str) -> ReplayJobResponse:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return self._response(job)

    def events_after(
        self,
        job_id: str,
        sequence: int,
    ) -> tuple[tuple[JobEvent, ...], bool]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            events = tuple(event for event in job.events if event.sequence > sequence)
            return events, job.status in {"completed", "failed"}

    def active_count(self) -> int:
        with self._lock:
            return sum(job.status in {"queued", "running"} for job in self._jobs.values())

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _execute(self, job_id: str, request: ReplayJobRequest) -> None:
        try:
            self.run_store.update(job_id, status="running")
            self._set_status(job_id, "running", 0, "started", "Replay started")

            def report_progress(completed: int, total: int) -> None:
                percentage = (
                    100 if total == 0 else min(99, int(completed * 100 / total))
                )
                self._set_progress(job_id, percentage)

            execution = self.replay_executor(
                request,
                job_id,
                report_progress,
            )
            if len(execution) == 3:
                result, model_revision, tokenizer_revision = execution
                artifacts = None
            elif len(execution) == 4:
                result, model_revision, tokenizer_revision, artifacts = execution
            else:
                raise TypeError("Replay executor returned an invalid result tuple")
            safe_result = dict(result)
            self.run_store.update(
                job_id,
                status="completed",
                result=safe_result,
                artifacts=artifacts,
                model_revision=model_revision,
                tokenizer_revision=tokenizer_revision,
            )
        except Exception as error:
            error_code = type(error).__name__
            LOGGER.exception("Console replay job failed")
            try:
                self.run_store.update(
                    job_id,
                    status="failed",
                    error_code=error_code,
                )
            except (OSError, ValueError, TypeError):
                LOGGER.exception("Unable to persist failed replay job")
            self._set_status(
                job_id,
                "failed",
                0,
                "failed",
                "Replay failed",
                error_code=error_code,
            )
            return
        self._set_completed(job_id, safe_result)

    def _set_status(
        self,
        job_id: str,
        status: JobStatus,
        progress: int,
        event_type: JobEventType,
        message: str,
        *,
        error_code: str | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = status
            job.progress = progress
            job.error_code = error_code
            job.updated_at = datetime.now(timezone.utc)
            self._emit(job, event_type, message, progress)

    def _set_progress(self, job_id: str, progress: int) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if progress == job.progress:
                return
            job.progress = progress
            job.updated_at = datetime.now(timezone.utc)
            self._emit(job, "progress", "Replay progress", progress)

    def _set_completed(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "completed"
            job.progress = 100
            job.result = result
            job.updated_at = datetime.now(timezone.utc)
            self._emit(job, "completed", "Replay completed", 100)

    @staticmethod
    def _emit(
        job: _Job,
        event_type: JobEventType,
        message: str,
        progress: int,
    ) -> None:
        job.events.append(
            JobEvent(
                sequence=len(job.events) + 1,
                timestamp=datetime.now(timezone.utc),
                event_type=event_type,
                message=message,
                progress=progress,
            )
        )

    @staticmethod
    def _response(job: _Job) -> ReplayJobResponse:
        return ReplayJobResponse(
            job_id=job.job_id,
            run_id=job.job_id,
            status=job.status,
            progress=job.progress,
            created_at=job.created_at,
            updated_at=job.updated_at,
            result=job.result,
            error_code=job.error_code,
        )


__all__ = ["JobManager", "ReplayExecutor", "build_run_metadata"]

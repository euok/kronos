"""Authenticated FastAPI endpoints for paper-only replay operations."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import secrets
from statistics import mean, pstdev
from typing import Any, AsyncIterator, Callable, Literal, Mapping
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from services.instruments import DEFAULT_INSTRUMENTS
from services.replay.replay_runner import load_market_data

from .analytics import (
    build_agent_performance,
    build_run_analytics,
    load_run_artifacts,
)
from .control_plane import (
    CONTROL_RUN_ID,
    AuditRecordCache,
    ConsoleControlPlane,
    risk_limits_from_values,
    verify_audit_file,
)
from .jobs import JobManager, ReplayExecutor
from .models import (
    AgentPerformanceResponse,
    AuditEventItem,
    AuditEventsResponse,
    AuditFileVerification,
    AuditSourceIssue,
    AuditVerifyRequest,
    AuditVerifyResponse,
    AuthVerifyRequest,
    AuthVerifyResponse,
    HealthResponse,
    KillSwitchRequest,
    KillSwitchResponse,
    ReplayJobRequest,
    ReplayJobResponse,
    RunAnalyticsResponse,
    RunBarsResponse,
    RunComparisonResponse,
    RunDecisionsResponse,
    RunListResponse,
    RunRecord,
    RunSummary,
    RiskLimitConfirmRequest,
    RiskLimitConfirmResponse,
    RiskLimitProposalRequest,
    RiskLimitProposalResponse,
    RiskLimitsResponse,
    SeedRunSummary,
    SeedSweepResponse,
    ServiceHealth,
    ComparisonRun,
    MetricDistribution,
    ReconciliationResponse,
)
from .replay import execute_replay, resolve_data_file
from .storage import RunStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
DEFAULT_UI_ORIGIN = "http://127.0.0.1:5173"
LOCAL_DEV_UI_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)
AUTH_TOKEN_ENV = "KRONOS_CONSOLE_AUTH_TOKEN"
RISK_SECRET_ENV = "KRONOS_RISK_HMAC_KEY"
LOOPBACK_HOST = "127.0.0.1"


def create_app(
    *,
    token: str | None = None,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    ui_origin: str | None = None,
    replay_executor: ReplayExecutor | None = None,
) -> FastAPI:
    configured_token = token if token is not None else os.environ.get(AUTH_TOKEN_ENV)
    configured_origin = ui_origin or os.environ.get(
        "KRONOS_CONSOLE_UI_ORIGIN",
        DEFAULT_UI_ORIGIN,
    )
    _validate_ui_origin(configured_origin)
    resolved_data_dir = Path(data_dir).resolve()
    resolved_runs_dir = Path(runs_dir).resolve()
    run_store = RunStore(resolved_runs_dir)
    configured_audit_path = os.environ.get("KRONOS_CONSOLE_AUDIT_PATH")
    audit_path = (
        Path(configured_audit_path).resolve()
        if configured_audit_path
        else resolved_runs_dir / "console-audit.jsonl"
    )
    control_plane = ConsoleControlPlane(
        state_path=resolved_runs_dir / "console-risk-limits.json",
        audit_path=audit_path,
        kill_switch_path=resolved_runs_dir / "KILL_SWITCH.flag",
    )
    audit_record_cache = AuditRecordCache()
    active_replay_executor = replay_executor
    if active_replay_executor is None:
        def default_replay_executor(
            request: ReplayJobRequest,
            run_id: str,
            progress_callback: Callable[[int, int], None],
        ):
            return execute_replay(
                request,
                run_id,
                progress_callback,
                data_dir=resolved_data_dir,
                runs_dir=resolved_runs_dir,
                risk_limits=control_plane.limits,
                control_plane=control_plane,
            )

        active_replay_executor = default_replay_executor
    job_manager = JobManager(run_store, active_replay_executor)
    csrf_token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            if (
                not isinstance(configured_token, str)
                or len(configured_token.encode("utf-8")) < 32
            ):
                raise RuntimeError(
                    f"{AUTH_TOKEN_ENV} must contain at least 32 bytes before starting "
                    "the console API"
                )
            yield
        finally:
            job_manager.shutdown()

    application = FastAPI(
        title="Kronos Paper/Replay Operations API",
        version="1.0.0",
        description=(
            "Paper/replay-only control plane. This API has no live venue or order "
            "submission endpoints."
        ),
        lifespan=lifespan,
    )
    application.state.console_token = configured_token
    application.state.csrf_token = csrf_token
    application.state.run_store = run_store
    application.state.job_manager = job_manager
    application.state.control_plane = control_plane
    application.state.audit_record_cache = audit_record_cache
    application.state.data_dir = resolved_data_dir
    application.state.live_venue_access = False
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_ui_origins(configured_origin),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-CSRF-Token",
        ],
    )

    bearer_security = HTTPBearer(auto_error=False, scheme_name="ConsoleBearer")

    def require_auth(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_security),
    ) -> None:
        expected = application.state.console_token
        if not isinstance(expected, str) or len(expected.encode("utf-8")) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Console authentication is not configured",
            )
        if credentials is None or not hmac.compare_digest(
            credentials.credentials,
            expected,
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Valid bearer authentication is required",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def require_csrf(
        csrf_header: str | None = Header(default=None, alias="X-CSRF-Token"),
    ) -> None:
        if not csrf_header or not secrets.compare_digest(csrf_header, csrf_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="A valid CSRF token is required",
            )

    def completed_run(run_id: str) -> tuple[dict[str, Any], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
        try:
            record = run_store.get(run_id)
        except (OSError, ValueError):
            record = None
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay run not found",
            )
        if record.get("status") != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Analytics are available only for completed replay runs",
            )
        if not record.get("result_file"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay result is unavailable",
            )
        try:
            bars, decisions = load_run_artifacts(resolved_runs_dir / run_id)
        except (OSError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Persisted replay artifacts are invalid",
            ) from None
        return record, bars, decisions

    def analytics_for_run(run_id: str) -> tuple[dict[str, Any], RunAnalyticsResponse]:
        record, bars, decisions = completed_run(run_id)
        source = {
            **record,
            "_bars": bars,
            "_decisions": decisions,
        }
        analytics = build_run_analytics(
            run_id=run_id,
            record=source,
            limit=100,
        )
        return record, analytics

    def audit_sources() -> list[tuple[str, Path]]:
        sources = control_plane.audit_paths()
        sources.extend(
            (directory.name, directory / "audit.jsonl")
            for directory in resolved_runs_dir.iterdir()
            if directory.is_dir()
            and (directory / "audit.jsonl").is_file()
            and directory.name != CONTROL_RUN_ID
        )
        return sources

    def audit_datetime(value: Any) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed

    @application.post(
        "/api/auth/verify",
        response_model=AuthVerifyResponse,
        tags=["auth"],
    )
    def verify_authentication(body: AuthVerifyRequest) -> AuthVerifyResponse:
        if (
            not isinstance(configured_token, str)
            or len(configured_token.encode("utf-8")) < 32
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Console authentication is not configured",
            )
        supplied = body.token.get_secret_value()
        if not hmac.compare_digest(supplied, configured_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid console token",
            )
        return AuthVerifyResponse(authenticated=True, csrf_token=csrf_token)

    @application.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["health"],
    )
    def health(_: None = Depends(require_auth)) -> HealthResponse:
        now = datetime.now(timezone.utc)
        risk_secret = os.environ.get(RISK_SECRET_ENV, "")
        replay_ready = len(risk_secret.encode("utf-8")) >= 32
        blockers = ["live_market_data_not_configured", "oms_not_connected"]
        kill_switch_armed = control_plane.kill_switch_armed
        if kill_switch_armed:
            blockers.append("paper_kill_switch_armed")
        reconciliation = control_plane.reconciliation_response()
        reconciliation_status = (
            "not_configured"
            if reconciliation.status == "not_configured"
            else "clear"
            if reconciliation.status == "clear"
            else "halted"
        )
        if not replay_ready:
            blockers.append("risk_hmac_key_not_configured")
        services = [
            ServiceHealth(
                name="console_api",
                status="up",
                detail="Authenticated paper/replay API is serving",
                last_updated=now,
            ),
            ServiceHealth(
                name="replay_worker",
                status="up",
                detail="Single-worker replay queue is available",
                last_updated=now,
            ),
            ServiceHealth(
                name="market_data",
                status="not_configured",
                detail="No live market-data feed is connected",
                last_updated=now,
            ),
            ServiceHealth(
                name="oms",
                status="not_configured",
                detail="OMS is instantiated only inside isolated replay jobs",
                last_updated=now,
            ),
            ServiceHealth(
                name="audit",
                status="not_configured",
                detail="Audit services are scoped to individual replay runs",
                last_updated=now,
            ),
        ]
        return HealthResponse(
            status="degraded",
            live_venue_access=False,
            services=services,
            live_data_status="not_configured",
            reconciliation_status=reconciliation_status,
            kill_switch_status="armed" if kill_switch_armed else "clear",
            replay_ready=replay_ready,
            blockers=blockers,
            active_jobs=job_manager.active_count(),
            last_updated=now,
        )

    @application.post(
        "/api/jobs/replay",
        response_model=ReplayJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["jobs"],
    )
    def start_replay(
        body: ReplayJobRequest,
        _: None = Depends(require_auth),
        __: None = Depends(require_csrf),
    ) -> ReplayJobResponse:
        if control_plane.kill_switch_armed:
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="The console kill switch is armed; new replay runs are blocked",
            )
        secret = os.environ.get(RISK_SECRET_ENV, "")
        if len(secret.encode("utf-8")) < 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Replay signing configuration is unavailable",
            )
        if body.symbol not in DEFAULT_INSTRUMENTS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Replay symbol is not in the approved T+0 registry",
            )
        try:
            data_path = resolve_data_file(resolved_data_dir, body.data_file)
            frame = load_market_data(data_path)
        except (OSError, TypeError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Replay data file failed validation",
            ) from None
        selected_rows = len(frame) if body.bars is None else min(
            body.bars,
            len(frame),
        )
        if selected_rows < body.lookback + body.pred_len:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Replay data has fewer rows than lookback + pred_len",
            )
        with control_plane.lock:
            if control_plane.kill_switch_armed:
                raise HTTPException(
                    status_code=status.HTTP_423_LOCKED,
                    detail="The console kill switch is armed; new replay runs are blocked",
                )
            return job_manager.submit(body)

    @application.get(
        "/api/jobs/{job_id}",
        response_model=ReplayJobResponse,
        tags=["jobs"],
    )
    def get_job(
        job_id: str,
        _: None = Depends(require_auth),
    ) -> ReplayJobResponse:
        try:
            return job_manager.get(job_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay job not found",
            ) from None

    @application.get(
        "/api/jobs/{job_id}/events",
        tags=["jobs"],
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def stream_job_events(
        job_id: str,
        _: None = Depends(require_auth),
    ) -> StreamingResponse:
        try:
            job_manager.get(job_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay job not found",
            ) from None

        async def event_stream() -> AsyncIterator[str]:
            sequence = 0
            while True:
                try:
                    events, is_terminal = job_manager.events_after(job_id, sequence)
                except KeyError:
                    return
                for event in events:
                    sequence = event.sequence
                    yield (
                        f"id: {event.sequence}\n"
                        f"event: {event.event_type}\n"
                        f"data: {event.model_dump_json()}\n\n"
                    )
                if is_terminal:
                    return
                await asyncio.sleep(0.1)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get(
        "/api/runs",
        response_model=RunListResponse,
        tags=["runs"],
    )
    def list_runs(
        _: None = Depends(require_auth),
    ) -> RunListResponse:
        summaries = [
            RunSummary.model_validate(
                {
                    key: record.get(key, False)
                    if key == "artifacts_available"
                    else record[key]
                    for key in (
                        "run_id",
                        "status",
                        "created_at",
                        "updated_at",
                        "config_digest",
                        "model_revision",
                        "tokenizer_revision",
                        "code_git_commit",
                        "seed",
                        "artifacts_available",
                    )
                }
            )
            for record in run_store.list()
        ]
        return RunListResponse(runs=summaries)

    @application.get(
        "/api/runs/{run_id}/analytics",
        response_model=RunAnalyticsResponse,
        tags=["analytics"],
    )
    def get_run_analytics(
        run_id: str,
        side: Literal["long", "short"] | None = Query(default=None),
        winning: bool | None = Query(default=None),
        symbol: str | None = Query(default=None, min_length=1, max_length=32),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        _: None = Depends(require_auth),
    ) -> RunAnalyticsResponse:
        record, bars, decisions = completed_run(run_id)
        return build_run_analytics(
            run_id=run_id,
            record={
                **record,
                "_bars": bars,
                "_decisions": decisions,
            },
            side=side,
            winning=winning,
            symbol=symbol,
            offset=offset,
            limit=limit,
        )

    @application.get(
        "/api/runs/{run_id}/agents",
        response_model=AgentPerformanceResponse,
        tags=["analytics"],
    )
    def get_run_agents(
        run_id: str,
        _: None = Depends(require_auth),
    ) -> AgentPerformanceResponse:
        record, bars, decisions = completed_run(run_id)
        result = record.get("result")
        trade_values = result.get("trade_results") if isinstance(result, Mapping) else []
        trades = [
            item for item in trade_values if isinstance(item, Mapping)
        ] if isinstance(trade_values, list) else []
        return build_agent_performance(
            run_id=run_id,
            updated_at=datetime.fromisoformat(
                record["updated_at"].replace("Z", "+00:00")
            ),
            audit_path=resolved_runs_dir / run_id / "audit.jsonl",
            bars=bars,
            decisions=decisions,
            trades=trades,
        )

    @application.get(
        "/api/runs/compare",
        response_model=RunComparisonResponse,
        tags=["analytics"],
    )
    def compare_runs(
        run_ids: list[str] = Query(..., min_length=2, max_length=5),
        _: None = Depends(require_auth),
    ) -> RunComparisonResponse:
        if len(set(run_ids)) != len(run_ids):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="run_ids must be unique",
            )
        loaded: list[tuple[dict[str, Any], RunAnalyticsResponse]] = [
            analytics_for_run(run_id) for run_id in run_ids
        ]
        configs = [
            record.get("config")
            if isinstance(record.get("config"), Mapping)
            else {}
            for record, _ in loaded
        ]
        keys = sorted({key for config in configs for key in config})
        differences = {
            key: [config.get(key) for config in configs]
            for key in keys
            if len({repr(config.get(key)) for config in configs}) > 1
        }
        return RunComparisonResponse(
            runs=[
                ComparisonRun(
                    run_id=record["run_id"],
                    seed=record["seed"],
                    metrics=analytics.metrics,
                    equity_curve=analytics.equity_curve,
                )
                for record, analytics in loaded
            ],
            configuration_differences=differences,
        )

    @application.get(
        "/api/runs/seeds",
        response_model=SeedSweepResponse,
        tags=["analytics"],
    )
    def seed_sweep(
        run_ids: list[str] = Query(..., min_length=2, max_length=100),
        _: None = Depends(require_auth),
    ) -> SeedSweepResponse:
        if len(set(run_ids)) != len(run_ids):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="run_ids must be unique",
            )
        loaded = [analytics_for_run(run_id) for run_id in run_ids]
        configs = []
        for record, _ in loaded:
            config = (
                dict(record["config"])
                if isinstance(record.get("config"), Mapping)
                else {}
            )
            config.pop("seed", None)
            configs.append(config)
        if any(config != configs[0] for config in configs[1:]):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Seed sweep runs must share the same configuration except seed",
            )
        metric_names = (
            "total_return",
            "sharpe_ratio",
            "max_drawdown",
            "win_rate",
            "profit_factor",
        )
        distributions: dict[str, MetricDistribution] = {}
        for metric_name in metric_names:
            values = [
                value
                for _, analytics in loaded
                if (value := getattr(analytics.metrics, metric_name)) is not None
                and math.isfinite(value)
            ]
            if values:
                distributions[metric_name] = MetricDistribution(
                    count=len(values),
                    mean=mean(values),
                    standard_deviation=pstdev(values),
                    minimum=min(values),
                    maximum=max(values),
                )
        return SeedSweepResponse(
            runs=[
                SeedRunSummary(
                    run_id=record["run_id"],
                    seed=record["seed"],
                    total_return=analytics.metrics.total_return,
                    sharpe_ratio=analytics.metrics.sharpe_ratio,
                    max_drawdown=analytics.metrics.max_drawdown,
                    win_rate=analytics.metrics.win_rate,
                    profit_factor=analytics.metrics.profit_factor,
                )
                for record, analytics in loaded
            ],
            metric_distributions=distributions,
        )

    @application.get(
        "/api/risk/limits",
        response_model=RiskLimitsResponse,
        tags=["risk"],
    )
    def get_risk_limits(
        _: None = Depends(require_auth),
    ) -> RiskLimitsResponse:
        return control_plane.risk_limits_response(job_manager.active_count())

    @application.post(
        "/api/risk/limits/propose",
        response_model=RiskLimitProposalResponse,
        tags=["risk"],
    )
    def propose_risk_limits(
        body: RiskLimitProposalRequest,
        _: None = Depends(require_auth),
        __: None = Depends(require_csrf),
    ) -> RiskLimitProposalResponse:
        try:
            limits = risk_limits_from_values(body.limits)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid risk limits: {error}",
            ) from error
        with control_plane.lock:
            try:
                return control_plane.propose_limits(
                    limits,
                    expected_digest=body.expected_limits_digest,
                    active_jobs=job_manager.active_count(),
                )
            except RuntimeError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error

    @application.post(
        "/api/risk/limits/confirm",
        response_model=RiskLimitConfirmResponse,
        tags=["risk"],
    )
    def confirm_risk_limits(
        body: RiskLimitConfirmRequest,
        _: None = Depends(require_auth),
        __: None = Depends(require_csrf),
    ) -> RiskLimitConfirmResponse:
        with control_plane.lock:
            try:
                return control_plane.confirm_limits(
                    body.proposal_id,
                    reason=body.reason,
                    active_jobs=job_manager.active_count(),
                )
            except RuntimeError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error
            except ValueError as error:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(error),
                ) from error

    @application.get(
        "/api/risk/reconciliation",
        response_model=ReconciliationResponse,
        tags=["risk"],
    )
    def get_reconciliation_status(
        _: None = Depends(require_auth),
    ) -> ReconciliationResponse:
        return control_plane.reconciliation_response()

    @application.get(
        "/api/audit/events",
        response_model=AuditEventsResponse,
        tags=["audit"],
    )
    def get_audit_events(
        q: str | None = Query(default=None, max_length=200),
        run_id: str | None = Query(default=None, min_length=1, max_length=64),
        component: str | None = Query(default=None, min_length=1, max_length=32),
        event_type: str | None = Query(default=None, min_length=1, max_length=100),
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        _: None = Depends(require_auth),
    ) -> AuditEventsResponse:
        if from_time is not None and from_time.tzinfo is None:
            from_time = from_time.replace(tzinfo=timezone.utc)
        if to_time is not None and to_time.tzinfo is None:
            to_time = to_time.replace(tzinfo=timezone.utc)
        if from_time is not None and to_time is not None and from_time > to_time:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="from must not be later than to",
            )
        query = q.strip().casefold() if q else ""
        matching: list[AuditEventItem] = []
        issues: list[AuditSourceIssue] = []
        for source_run_id, path in audit_sources():
            records, chain_status, error = audit_record_cache.read(path)
            if error:
                issues.append(AuditSourceIssue(run_id=source_run_id, message=error))
            for record in records:
                actual_run_id = str(record.get("run_id") or source_run_id)
                if run_id and run_id not in {source_run_id, actual_run_id}:
                    continue
                if component and str(record.get("component", "")).casefold() != component.casefold():
                    continue
                if event_type and str(record.get("event_type", "")).casefold() != event_type.casefold():
                    continue
                timestamp = audit_datetime(record.get("timestamp"))
                if timestamp is None:
                    issues.append(
                        AuditSourceIssue(
                            run_id=source_run_id,
                            message=f"Invalid timestamp in audit sequence {record.get('sequence')}",
                        )
                    )
                    continue
                if from_time and timestamp < from_time:
                    continue
                if to_time and timestamp > to_time:
                    continue
                if query and query not in json.dumps(record, sort_keys=True, default=str).casefold():
                    continue
                source_status = record.get("_source_status", chain_status)
                try:
                    event_data = {
                        key: value
                        for key, value in record.items()
                        if not key.startswith("_")
                    }
                    matching.append(
                        AuditEventItem.model_validate({
                            **event_data,
                            "run_id": actual_run_id,
                            "source_status": source_status,
                        })
                    )
                except (TypeError, ValueError):
                    issues.append(
                        AuditSourceIssue(
                            run_id=source_run_id,
                            message=f"Invalid audit event at sequence {record.get('sequence')}",
                        )
                    )
        matching.sort(key=lambda event: (event.timestamp, event.run_id, event.sequence), reverse=True)
        return AuditEventsResponse(
            events=matching[offset : offset + limit],
            total=len(matching),
            offset=offset,
            limit=limit,
            updated_at=datetime.now(timezone.utc),
            source_issues=issues,
        )

    @application.post(
        "/api/audit/verify",
        response_model=AuditVerifyResponse,
        tags=["audit"],
    )
    def verify_audit_chain(
        body: AuditVerifyRequest,
        _: None = Depends(require_auth),
        __: None = Depends(require_csrf),
    ) -> AuditVerifyResponse:
        sources = audit_sources()
        if body.run_id:
            sources = [
                (source_id, path)
                for source_id, path in sources
                if body.run_id in {source_id, CONTROL_RUN_ID if source_id == "console" else source_id}
            ]
            if not sources:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Audit source not found",
                )
        results = [
            AuditFileVerification.model_validate(
                verify_audit_file(source_id, path)
            )
            for source_id, path in sources
        ]
        return AuditVerifyResponse(
            verified=bool(results) and all(
                item.available and item.verified is True for item in results
            ),
            files=results,
            updated_at=datetime.now(timezone.utc),
        )

    @application.post(
        "/api/oms/kill-switch",
        response_model=KillSwitchResponse,
        tags=["oms"],
    )
    def arm_global_kill_switch(
        body: KillSwitchRequest,
        _: None = Depends(require_auth),
        __: None = Depends(require_csrf),
    ) -> KillSwitchResponse:
        try:
            return control_plane.arm_kill_switch(body.reason)
        except OSError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Kill switch could not persist its latch: {error}",
            ) from error

    @application.get(
        "/api/runs/{run_id}/bars",
        response_model=RunBarsResponse,
        tags=["runs"],
    )
    def get_run_bars(
        run_id: str,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=500),
        _: None = Depends(require_auth),
    ) -> RunBarsResponse:
        try:
            record = run_store.get(run_id)
        except (OSError, ValueError):
            record = None
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay run not found",
            )
        available = record.get("status") == "completed" and bool(
            record.get("artifacts_available")
        )
        values = (
            run_store.get_artifact(run_id, "bars")
            if available
            else None
        ) or []
        return RunBarsResponse(
            run_id=run_id,
            status=record["status"],
            available=available,
            updated_at=record["updated_at"],
            total=len(values),
            offset=offset,
            limit=limit,
            bars=values[offset : offset + limit],
        )

    @application.get(
        "/api/runs/{run_id}/decisions",
        response_model=RunDecisionsResponse,
        tags=["runs"],
    )
    def get_run_decisions(
        run_id: str,
        bar_index: int | None = Query(default=None, ge=0),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=500),
        _: None = Depends(require_auth),
    ) -> RunDecisionsResponse:
        try:
            record = run_store.get(run_id)
        except (OSError, ValueError):
            record = None
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay run not found",
            )
        available = record.get("status") == "completed" and bool(
            record.get("artifacts_available")
        )
        values = (
            run_store.get_artifact(run_id, "decisions")
            if available
            else None
        ) or []
        if bar_index is not None:
            values = [
                decision
                for decision in values
                if decision.get("bar_index") == bar_index
            ]
        return RunDecisionsResponse(
            run_id=run_id,
            status=record["status"],
            available=available,
            updated_at=record["updated_at"],
            total=len(values),
            offset=offset,
            limit=limit,
            decisions=values[offset : offset + limit],
        )

    @application.get(
        "/api/runs/{run_id}",
        response_model=RunRecord,
        tags=["runs"],
    )
    def get_run(
        run_id: str,
        _: None = Depends(require_auth),
    ) -> RunRecord:
        try:
            record = run_store.get(run_id)
        except (OSError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay run not found",
            ) from None
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Replay run not found",
            )
        return RunRecord.model_validate(record)

    return application


def _validate_ui_origin(origin: str) -> None:
    parts = urlsplit(origin)
    if parts.hostname == "localhost":
        is_loopback = True
    elif parts.hostname:
        try:
            is_loopback = ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            is_loopback = False
    else:
        is_loopback = False
    if (
        origin == "*"
        or not is_loopback
        or parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
        or parts.username
        or parts.password
    ):
        raise ValueError("UI origin must be one explicit HTTP(S) origin")


def _allowed_ui_origins(configured_origin: str) -> list[str]:
    normalized_origin = configured_origin.rstrip("/")
    if normalized_origin in LOCAL_DEV_UI_ORIGINS:
        return list(LOCAL_DEV_UI_ORIGINS)
    return [normalized_origin]


app = create_app()


__all__ = ["LOOPBACK_HOST", "app", "create_app"]

"""Typed HTTP request and response models for the console API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuthVerifyRequest(APIModel):
    token: SecretStr


class AuthVerifyResponse(APIModel):
    authenticated: bool
    mode: Literal["PAPER"] = "PAPER"
    csrf_token: str


class ServiceHealth(APIModel):
    name: str
    status: Literal["up", "down", "not_configured"]
    detail: str
    last_updated: datetime


class HealthResponse(APIModel):
    status: Literal["healthy", "degraded"]
    mode: Literal["PAPER"] = "PAPER"
    paper_mode_banner: Literal["PAPER MODE"] = "PAPER MODE"
    live_venue_access: Literal[False] = False
    services: list[ServiceHealth]
    live_data_status: Literal["not_configured", "stale", "fresh"]
    reconciliation_status: Literal["not_configured", "halted", "clear"]
    kill_switch_status: Literal["not_configured", "armed", "clear"]
    replay_ready: bool
    blockers: list[str]
    active_jobs: int
    last_updated: datetime


class ReplayJobRequest(APIModel):
    data_file: str = Field(default="historical_prices.csv", min_length=1, max_length=240)
    symbol: str = Field(default="XAU/USD", min_length=1, max_length=32)
    bars: int | None = Field(default=None, ge=2, le=2_000_000)
    step: int = Field(default=5, ge=1, le=100_000)
    lookback: int = Field(default=400, ge=1, le=100_000)
    risk_window: int = Field(default=250, ge=250, le=100_000)
    pred_len: int = Field(default=120, ge=1, le=10_000)
    timeframe: Literal["1m","5m","15m","30m","1h","4h","1d"] = "1d"
    bar_timestamp_convention: Literal["start","end"] = "start"
    profile: str = Field(default="config/profiles/xauusd_1d_v1.yaml", max_length=240)
    overrides: list[str] = Field(default_factory=list, max_length=50)
    n_paths: int = Field(default=100, ge=1, le=10_000)
    device: str = Field(default="cpu", min_length=1, max_length=64)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    spread_bps: float = Field(default=1.0, ge=0, le=10_000)
    commission_per_unit: float = Field(default=0.005, ge=0, le=1_000_000)
    risk_profile: Literal["default"] = "default"
    forecaster_mode: Literal["stub", "kronos"] = "stub"
    model: str = Field(default="NeoQuasar/Kronos-small", min_length=1, max_length=200)
    tokenizer: str = Field(
        default="NeoQuasar/Kronos-Tokenizer-base",
        min_length=1,
        max_length=200,
    )

    @model_validator(mode="after")
    def validate_replay_window(self) -> "ReplayJobRequest":
        if self.forecaster_mode == "kronos" and self.n_paths < 100:
            raise ValueError("n_paths must be at least 100 for Kronos inference")
        if self.lookback < self.risk_window:
            raise ValueError("lookback must be at least risk_window")
        if self.bars is not None and self.bars < self.lookback + self.pred_len:
            raise ValueError("bars must be at least lookback + pred_len")
        if not self.data_file.strip():
            raise ValueError("data_file cannot be blank")
        if not self.symbol.strip():
            raise ValueError("symbol cannot be blank")
        if not self.device.strip():
            raise ValueError("device cannot be blank")
        return self


class JobEvent(APIModel):
    sequence: int
    timestamp: datetime
    event_type: Literal["queued", "started", "progress", "completed", "failed"]
    message: str
    progress: int = Field(ge=0, le=100)


class ReplayJobResponse(APIModel):
    job_id: str
    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error_code: str | None = None


class RunSummary(APIModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    config_digest: str
    model_revision: str
    tokenizer_revision: str
    code_git_commit: str
    seed: int
    artifacts_available: bool = False


class RunRecord(RunSummary):
    config: dict[str, Any]
    result: dict[str, Any] | None = None
    result_file: str | None = None
    error_code: str | None = None
    strategy_profile_sha256: str | None = None
    explicit_overrides: list[str] = Field(default_factory=list)


class ForecastBand(APIModel):
    horizon: int
    timestamp: datetime
    q10_price: float | None = None
    q50_price: float | None = None
    q90_price: float | None = None
    conformal_lower_price: float | None = None
    conformal_upper_price: float | None = None


class TradeMarker(APIModel):
    kind: Literal["entry", "exit", "partial_exit"]
    decision_id: str
    side: str
    price: float
    reason: str | None = None


class RunBar(APIModel):
    index: int
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    regime_label: str | None = None
    permutation_entropy: float | None = None
    efficiency_ratio: float | None = None
    blackout_active: bool | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    markers: list[TradeMarker] = Field(default_factory=list)


class RiskCheckTrace(APIModel):
    name: str
    status: Literal["PASS", "FAIL", "NOT_EVALUATED"]
    measured: Any = None
    limit: Any = None
    reason: str | None = None


class ForecastArtifact(APIModel):
    bands: list[ForecastBand] = Field(default_factory=list)
    calibration_observation_count: int | None = None
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    barrier_probabilities: dict[str, Any] | None = None
    path_trade_metrics: dict[str, Any] | None = None
    monte_carlo_standard_error: float | None = None
    sampling: dict[str, Any] | None = None
    health: dict[str, Any] | None = None


class MacroTrace(APIModel):
    event_type: str
    expected_impact: float
    confidence: float
    blackout_active: bool
    scheduled_at: str | None = None
    blackout_start: str | None = None
    blackout_end: str | None = None
    permutation_entropy: float | None = None
    regime_label: str
    regime_permission_multiplier: float
    candidate_regime_label: str | None = None


class TriggerTrace(APIModel):
    approved: bool
    setup_identified: bool
    setup: dict[str, Any] | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    kronos_edge: float
    round_trip_cost: float
    net_alpha: float
    net_edge_threshold: float
    macro_adjusted_confidence: float
    sigma_alpha: float
    normalized_entropy: float
    permutation_entropy: float
    efficiency_ratio: float
    regime_label: str
    p_T: float | None = None
    p_S: float | None = None
    p_H: float | None = None
    ev_net_fraction: float | None = None
    ev_unit: str | None = None
    se_mc: float | None = None
    p_T_wilson_lower_95: float | None = None
    volatility_multiplier: float | None = None
    calibration_state: Literal["GREEN", "AMBER", "RED"] | None = None
    calibration_multiplier: float | None = None
    effective_sizing_multiplier: float | None = None


class RiskGateTrace(APIModel):
    evaluated: bool
    approved: bool | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    risk_amount: float | None = None
    units: float | None = None
    portfolio_var: float | None = None
    portfolio_es: float | None = None
    mode: str | None = None
    checks: list[RiskCheckTrace] = Field(default_factory=list)
    not_evaluated_reason: str | None = None


class ApprovalTrace(APIModel):
    present: bool
    signature_verified: bool | None
    side: str | None = None
    units: float | None = None
    entry_price: float | None = None
    stop: float | None = None
    target: float | None = None
    expires_at: str | None = None


class FillTrace(APIModel):
    units: float
    average_fill_price: float
    timestamp: str
    expected_price: float | None = None


class ExecutionTrace(APIModel):
    state: str
    order_id: str | None = None
    side: str | None = None
    units: float | None = None
    filled_units: float | None = None
    average_fill_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    fill: FillTrace | None = None
    rejection_reason: str | None = None


class ExitTrace(APIModel):
    state: str
    reason: str | None = None
    price: float | None = None
    timestamp: str | None = None
    pnl: float | None = None
    orders: list[dict[str, Any]] = Field(default_factory=list)


class DecisionTrace(APIModel):
    decision_id: str
    forecast_seed: int | None = None
    symbol: str
    timestamp: datetime
    bar_index: int
    outcome: Literal["rejected", "unfilled", "executed"]
    rejection_stage: Literal["trigger", "risk_gate", "execution"] | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    forecaster: ForecastArtifact
    macro: MacroTrace
    trigger: TriggerTrace
    risk_gate: RiskGateTrace
    approval: ApprovalTrace
    execution: ExecutionTrace
    exit: ExitTrace


class RunBarsResponse(APIModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    available: bool
    updated_at: datetime
    total: int
    offset: int
    limit: int
    bars: list[RunBar]


class RunDecisionsResponse(APIModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    available: bool
    updated_at: datetime
    total: int
    offset: int
    limit: int
    decisions: list[DecisionTrace]


class PerformanceMetrics(APIModel):
    total_return: float | None = None
    annualized_return: float | None = None
    volatility: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    expectancy: float | None = None
    turnover: float | None = None
    total_pnl: float | None = None
    trade_count: int


class AnalyticsPoint(APIModel):
    timestamp: datetime
    value: float


class ReturnHistogramBin(APIModel):
    lower: float
    upper: float
    count: int


class MonthlyReturn(APIModel):
    year: int
    month: int
    return_fraction: float


class DecisionAttribution(APIModel):
    category: Literal["taken", "vetoed"]
    decision_count: int
    trade_count: int
    realized_pnl: float | None = None
    win_rate: float | None = None
    counterfactual_win_rate: float | None = None


class CostBreakdown(APIModel):
    spread_usd: float | None = None
    commission_usd: float | None = None
    slippage_usd: float | None = None
    delay_cost_usd: float | None = None
    opportunity_cost_usd: float | None = None
    total_is_usd: float | None = None
    not_instrumented: list[str] = Field(default_factory=list)


class AnalyticsTrade(APIModel):
    decision_id: str
    symbol: str
    side: str
    units: float
    pnl: float
    return_fraction: float | None = None
    exit_timestamp: datetime | None = None
    exit_reason: str | None = None
    commission_usd: float | None = None
    slippage_usd: float | None = None


class RunAnalyticsResponse(APIModel):
    run_id: str
    updated_at: datetime
    metrics: PerformanceMetrics
    equity_curve: list[AnalyticsPoint]
    drawdown_curve: list[AnalyticsPoint]
    return_histogram: list[ReturnHistogramBin]
    rolling_sharpe: list[AnalyticsPoint]
    rolling_sortino: list[AnalyticsPoint]
    monthly_returns: list[MonthlyReturn]
    attribution: list[DecisionAttribution]
    costs: CostBreakdown
    total_trades: int
    matching_trades: int
    offset: int
    limit: int
    trades: list[AnalyticsTrade]


class LatencySummary(APIModel):
    sample_count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None


class AgentPerformance(APIModel):
    agent: Literal[
        "Forecaster",
        "Macro/Regime",
        "Trigger",
        "Risk Gate",
        "OMS/Execution",
        "Audit",
    ]
    call_count: int | None = None
    error_count: int | None = None
    timeout_count: int | None = None
    latency: LatencySummary
    metrics: dict[str, Any] = Field(default_factory=dict)
    not_instrumented: list[str] = Field(default_factory=list)


class AgentPerformanceResponse(APIModel):
    run_id: str
    updated_at: datetime
    audit_chain_status: Literal["intact", "broken", "unavailable"]
    audit_event_count: int | None = None
    audit_first_broken_line: int | None = None
    agents: list[AgentPerformance]


class ComparisonRun(APIModel):
    run_id: str
    seed: int
    metrics: PerformanceMetrics
    equity_curve: list[AnalyticsPoint]


class RunComparisonResponse(APIModel):
    runs: list[ComparisonRun]
    configuration_differences: dict[str, list[Any]]


class MetricDistribution(APIModel):
    count: int
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float


class SeedRunSummary(APIModel):
    run_id: str
    seed: int
    total_return: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None


class SeedSweepResponse(APIModel):
    runs: list[SeedRunSummary]
    metric_distributions: dict[str, MetricDistribution]


class RiskLimitValues(APIModel):
    min_risk_pct: float = Field(gt=0, lt=1)
    max_risk_pct: float = Field(gt=0, lt=1)
    daily_loss_limit_pct: float = Field(gt=0, lt=1)
    max_drawdown_pct: float = Field(gt=0, lt=1)
    max_open_positions: int = Field(ge=1)
    max_orders_per_minute: int = Field(ge=1)
    price_collar_pct: float = Field(gt=0, lt=1)
    max_var_pct_equity: float = Field(gt=0, lt=1)
    max_es_pct_equity: float = Field(gt=0, lt=1)
    var_confidence: float = Field(gt=0, lt=1)
    drawdown_tiers: list[tuple[float, float]]


class RiskTelemetry(APIModel):
    available: bool
    active: bool
    updated_at: datetime | None = None
    equity: float | None = None
    daily_pnl: float | None = None
    peak_equity: float | None = None
    drawdown_pct: float | None = None
    drawdown_tier: str | None = None
    portfolio_var: float | None = None
    portfolio_es: float | None = None
    exposure_units: dict[str, float] = Field(default_factory=dict)
    orders_last_minute: int | None = None
    blackout_active: bool | None = None
    not_instrumented: list[str] = Field(default_factory=list)


class RiskTelemetryPoint(APIModel):
    timestamp: datetime
    portfolio_var: float | None = None
    portfolio_es: float | None = None


class RiskLimitsResponse(APIModel):
    limits: RiskLimitValues
    limits_digest: str
    updated_at: datetime
    active_jobs: int
    kill_switch_armed: bool
    telemetry: RiskTelemetry
    telemetry_history: list[RiskTelemetryPoint] = Field(default_factory=list)


class RiskLimitProposalRequest(APIModel):
    limits: RiskLimitValues
    expected_limits_digest: str = Field(min_length=64, max_length=64)


class RiskLimitProposalResponse(APIModel):
    proposal_id: str
    limits_digest: str
    expires_at: datetime
    status: Literal["proposed"]


class RiskLimitConfirmRequest(APIModel):
    proposal_id: str = Field(min_length=32, max_length=32)
    reason: str = Field(min_length=12, max_length=1000)

    @model_validator(mode="after")
    def validate_reason(self) -> "RiskLimitConfirmRequest":
        if not self.reason.strip():
            raise ValueError("reason must contain an operator explanation")
        return self


class RiskLimitConfirmResponse(APIModel):
    limits: RiskLimitValues
    limits_digest: str
    updated_at: datetime
    audit_event_id: str
    status: Literal["confirmed"]


class ReconciliationPosition(APIModel):
    symbol: str
    side: str
    units: float


class ReconciliationOrder(APIModel):
    order_id: str
    symbol: str
    side: str
    units: float
    filled_units: float
    state: str


class ReconciliationResponse(APIModel):
    status: Literal["clear", "halted", "mismatch", "not_configured", "error"]
    available: bool
    reconciliation_halted: bool | None = None
    halt_reason: str | None = None
    last_reconciliation_at: datetime | None = None
    local_positions: list[ReconciliationPosition] = Field(default_factory=list)
    broker_positions: list[ReconciliationPosition] = Field(default_factory=list)
    local_orders: list[ReconciliationOrder] = Field(default_factory=list)
    broker_orders: list[ReconciliationOrder] = Field(default_factory=list)
    divergences: list[str] = Field(default_factory=list)
    updated_at: datetime


class KillSwitchRequest(APIModel):
    reason: str = Field(default="operator_emergency_stop", min_length=3, max_length=500)

    @model_validator(mode="after")
    def validate_reason(self) -> "KillSwitchRequest":
        if not self.reason.strip():
            raise ValueError("reason must not be blank")
        return self


class KillSwitchResponse(APIModel):
    armed: bool
    canceled_order_ids: list[str] = Field(default_factory=list)
    flattened_positions: list[ReconciliationPosition] = Field(default_factory=list)
    active_oms_count: int
    audit_event_id: str
    errors: list[str] = Field(default_factory=list)
    updated_at: datetime


class AuditEventItem(APIModel):
    sequence: int
    timestamp: datetime
    run_id: str
    decision_id: str | None = None
    component: str
    event_type: str
    latency_ms: float | None = None
    previous_hash: str
    event_hash: str
    payload: dict[str, Any]
    source_status: Literal["intact", "broken", "unavailable"]


class AuditSourceIssue(APIModel):
    run_id: str
    message: str


class AuditEventsResponse(APIModel):
    events: list[AuditEventItem]
    total: int
    offset: int
    limit: int
    updated_at: datetime
    source_issues: list[AuditSourceIssue] = Field(default_factory=list)


class AuditVerifyRequest(APIModel):
    run_id: str | None = Field(default=None, min_length=1, max_length=64)


class AuditFileVerification(APIModel):
    run_id: str
    available: bool
    verified: bool | None = None
    first_broken_line: int | None = None
    error: str | None = None


class AuditVerifyResponse(APIModel):
    verified: bool
    files: list[AuditFileVerification]
    updated_at: datetime


class RunListResponse(APIModel):
    runs: list[RunSummary]


__all__ = [
    "AuthVerifyRequest",
    "AuthVerifyResponse",
    "ApprovalTrace",
    "AgentPerformance",
    "AgentPerformanceResponse",
    "AnalyticsPoint",
    "AnalyticsTrade",
    "AuditEventItem",
    "AuditEventsResponse",
    "AuditFileVerification",
    "AuditSourceIssue",
    "AuditVerifyRequest",
    "AuditVerifyResponse",
    "KillSwitchRequest",
    "KillSwitchResponse",
    "CostBreakdown",
    "DecisionAttribution",
    "DecisionTrace",
    "ExecutionTrace",
    "ExitTrace",
    "FillTrace",
    "ForecastArtifact",
    "ForecastBand",
    "HealthResponse",
    "JobEvent",
    "MacroTrace",
    "MetricDistribution",
    "MonthlyReturn",
    "PerformanceMetrics",
    "ReturnHistogramBin",
    "RunAnalyticsResponse",
    "RunComparisonResponse",
    "ComparisonRun",
    "ReconciliationOrder",
    "ReconciliationPosition",
    "ReconciliationResponse",
    "RiskLimitConfirmRequest",
    "RiskLimitConfirmResponse",
    "RiskLimitProposalRequest",
    "RiskLimitProposalResponse",
    "RiskLimitValues",
    "RiskLimitsResponse",
    "RiskTelemetry",
    "RiskTelemetryPoint",
    "SeedRunSummary",
    "SeedSweepResponse",
    "RiskGateTrace",
    "RiskCheckTrace",
    "ReplayJobRequest",
    "ReplayJobResponse",
    "RunBar",
    "RunBarsResponse",
    "RunDecisionsResponse",
    "RunListResponse",
    "RunRecord",
    "RunSummary",
    "ServiceHealth",
    "TradeMarker",
    "TriggerTrace",
]

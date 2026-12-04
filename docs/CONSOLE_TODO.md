# Console instrumentation backlog

The analytics API and UI deliberately report unavailable values as `null` or
"Not instrumented". These items are required before the corresponding metrics
can be reported as measured:

- Add per-agent invocation, error, and timeout counters with explicit event
  semantics. Audit event counts are not equivalent to service call counts.
- Record nominal conformal coverage alongside each forecast interval so actual
  coverage can be compared with the configured target.
- Persist matched multi-seed forecast outputs to calculate forecaster seed
  sensitivity independently of run-level metric sweeps.
- Record counterfactual outcomes for decisions blocked by macro/regime logic;
  label all such outcomes as counterfactual and avoid feeding them into realized
  P&L.
- Record risk sizing multipliers and their timestamps to build sizing history.
- Emit and persist OMS reconciliation mismatch events and mismatch counts.
- Instrument spread-only costs separately from explicit fees, execution
  slippage, delay, and opportunity components in Implementation Shortfall.
- Measure audit-service write latency separately from the latency of events
  recorded by the audit service.
- Add a shared, time-indexed agent latency sample endpoint/artifact if the UI
  needs latency-over-time charts; percentile summaries alone do not provide a
  time series.
- Connect a governed macro-event calendar before displaying blackout windows;
  the risk screen correctly labels blackout calendar data as not instrumented.
- Provide persistent OMS/broker reconciliation outside active replay jobs;
  current control-plane snapshots are available only while a replay OMS is
  registered and must not be presented as live portfolio state.
- Persist risk VaR/ES telemetry history across replay process restarts; current
  history is scoped to the active in-memory replay.
- Define and expose a verified audit-chain status for each completed replay
  audit file in the explorer, including unavailable/corrupt source reporting.

Related implementation: `Kronos/console/api/analytics.py`,
`Kronos/console/api/models.py`, and `Kronos/console/ui/src/components/`.

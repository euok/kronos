import { AlertTriangle, CheckCircle2, CircleHelp, XCircle } from 'lucide-react'
import type { DecisionTrace } from '../api/client'

type JsonRecord = Record<string, unknown>

function record(value: unknown): JsonRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonRecord
    : {}
}

function display(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'Not instrumented'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (typeof value === 'number') return Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 6 }) : 'Not instrumented'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

function Field({ label, value }: { label: string; value: unknown }) {
  return (
    <div className="inspector-field">
      <span>{label}</span>
      <strong>{display(value)}</strong>
    </div>
  )
}

function RiskChecks({ value }: { value: unknown }) {
  if (!Array.isArray(value) || value.length === 0) {
    return <p className="inspector-empty">No granular risk checks were recorded for this decision.</p>
  }
  return (
    <div className="risk-check-list">
      {value.map((raw, index) => {
        const check = record(raw)
        const status = check.status
        const Icon = status === 'PASS' ? CheckCircle2 : status === 'FAIL' ? XCircle : CircleHelp
        const statusClass = status === 'PASS' ? 'pass' : status === 'FAIL' ? 'fail' : 'unknown'
        return (
          <div className={`risk-check ${statusClass}`} key={`${display(check.name)}-${index}`}>
            <Icon size={15} aria-hidden="true" />
            <div className="risk-check-main">
              <strong>{display(check.name)}</strong>
              <small>Measured: {display(check.measured)} · Limit: {display(check.limit)}</small>
              {typeof check.reason === 'string' && <small className="risk-check-reason">{check.reason}</small>}
            </div>
            <span className="risk-check-status">{display(status)}</span>
          </div>
        )
      })}
    </div>
  )
}

export interface DecisionInspectorProps {
  decision?: DecisionTrace
  selectedTimestamp?: string
  loading?: boolean
  error?: string
}

export function DecisionInspector({
  decision,
  selectedTimestamp,
  loading = false,
  error,
}: DecisionInspectorProps) {
  if (loading) return <section className="panel inspector-panel" aria-live="polite">Loading decision trace…</section>
  if (error) return <section className="panel inspector-panel notice-danger" role="alert">{error}</section>
  if (!decision) {
    return (
      <section className="panel inspector-panel">
        <div className="panel-heading">
          <div><h2>Decision Inspector</h2><p>Select a bar to inspect its agent pipeline.</p></div>
        </div>
        <div className="empty-state">No decision trace is available for this bar.</div>
      </section>
    )
  }

  const forecaster = record(decision.forecaster)
  const macro = record(decision.macro)
  const trigger = record(decision.trigger)
  const riskGate = record(decision.risk_gate)
  const approval = record(decision.approval)
  const execution = record(decision.execution)
  const fill = record(execution.fill)
  const exit = record(decision.exit)
  const reasons = decision.rejection_reasons ?? []
  const bands = Array.isArray(forecaster.bands) ? forecaster.bands : []

  return (
    <section className="panel inspector-panel" aria-label="Decision Inspector">
      <div className="panel-heading">
        <div>
          <h2>Decision Inspector</h2>
          <p>{decision.symbol} · {selectedTimestamp ?? decision.timestamp}</p>
        </div>
        <span className={`tag ${decision.outcome === 'executed' ? 'tag-green' : 'tag-amber'}`}>
          {decision.outcome}
        </span>
      </div>

      {reasons.length > 0 && (
        <div className="notice notice-danger inspector-rejection" role="alert">
          <AlertTriangle size={17} aria-hidden="true" />
          <div><strong>Rejected at {decision.rejection_stage ?? 'pipeline'}</strong>
            <span>{reasons.join(' · ')}</span>
          </div>
        </div>
      )}

      <ol className="pipeline-list">
        <li className="pipeline-stage">
          <h3>1 · Forecaster</h3>
          <div className="inspector-fields">
            <Field label="Calibration observations" value={forecaster.calibration_observation_count} />
            <Field label="Path uncertainty" value={forecaster.uncertainty} />
          </div>
          {bands.length > 0 ? (
            <div className="forecast-band-list">
              {bands.map((raw, index) => {
                const band = record(raw)
                return (
                  <div className="forecast-band-row" key={`${display(band.horizon)}-${index}`}>
                    <strong>H{display(band.horizon)}</strong>
                    <span>q10 {display(band.q10_price)}</span>
                    <span>q50 {display(band.q50_price)}</span>
                    <span>q90 {display(band.q90_price)}</span>
                    <span>Conformal {display(band.conformal_lower_price)} – {display(band.conformal_upper_price)}</span>
                  </div>
                )
              })}
            </div>
          ) : <p className="inspector-empty">Forecast bands are not instrumented for this forecast.</p>}
        </li>

        <li className="pipeline-stage">
          <h3>2 · Macro / Regime</h3>
          <div className="inspector-fields">
            <Field label="Regime" value={macro.regime_label} />
            <Field label="Permutation entropy" value={macro.permutation_entropy} />
            <Field label="Normalized return entropy" value={trigger.normalized_entropy} />
            <Field label="Kaufman efficiency ratio" value={trigger.efficiency_ratio} />
            <Field label="Blackout active" value={macro.blackout_active} />
          </div>
        </li>

        <li className="pipeline-stage">
          <h3>3 · Trigger</h3>
          <div className="inspector-fields">
            <Field label="Setup identified" value={trigger.setup_identified} />
            <Field label="Net edge" value={trigger.net_alpha} />
            <Field label="Transaction cost" value={trigger.round_trip_cost} />
            <Field label="Verdict" value={trigger.approved} />
            <Field label="Uncertainty" value={trigger.sigma_alpha} />
          </div>
          {trigger.setup !== null && trigger.setup !== undefined && (
            <pre className="inspector-json">{JSON.stringify(trigger.setup, null, 2)}</pre>
          )}
        </li>

        <li className="pipeline-stage">
          <h3>4 · Risk Gate</h3>
          <div className="inspector-fields">
            <Field label="Evaluated" value={riskGate.evaluated} />
            <Field label="Approved" value={riskGate.approved} />
            <Field label="Risk mode" value={riskGate.mode} />
          </div>
          <RiskChecks value={riskGate.checks} />
        </li>

        <li className="pipeline-stage">
          <h3>5 · Approval &amp; Execution (OMS)</h3>
          <div className="inspector-fields">
            <Field label="Approval present" value={approval.present} />
            <Field label="Approval signature verified" value={approval.signature_verified} />
            <Field label="Order state" value={execution.state} />
            <Field label="Fill quantity" value={fill.units} />
            <Field label="Average fill price" value={fill.average_fill_price} />
            <Field label="Exit state" value={exit.state} />
            <Field label="Exit reason" value={exit.reason} />
            <Field label="Exit price" value={exit.price} />
          </div>
        </li>
      </ol>
    </section>
  )
}

export default DecisionInspector

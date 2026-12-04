import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, CheckCircle2, Clock3, ShieldAlert, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  confirmRiskLimits,
  formatTimestamp,
  getReconciliation,
  getRiskLimits,
  proposeRiskLimits,
  type RiskLimitValues,
} from '../api/client'
import { useConsoleStore } from '../store'

function display(value: number | string | null | undefined, suffix = ''): string {
  return value === null || value === undefined || !Number.isFinite(Number(value))
    ? 'Not instrumented'
    : `${value}${suffix}`
}

export function RiskReconciliation() {
  const queryClient = useQueryClient()
  const addAlert = useConsoleStore((state) => state.addAlert)
  const limitsQuery = useQuery({ queryKey: ['risk-limits'], queryFn: getRiskLimits, refetchInterval: 15_000 })
  const reconciliationQuery = useQuery({
    queryKey: ['reconciliation'],
    queryFn: getReconciliation,
    refetchInterval: 10_000,
  })
  const [draft, setDraft] = useState<RiskLimitValues | null>(null)
  const [proposalId, setProposalId] = useState<string | null>(null)
  const [reason, setReason] = useState('')

  const propose = useMutation({
    mutationFn: (limits: RiskLimitValues) => {
      if (!limitsQuery.data) throw new Error('Current risk limits are unavailable')
      return proposeRiskLimits(limits, limitsQuery.data.limits_digest)
    },
    onSuccess: (proposal) => setProposalId(proposal.proposal_id),
  })
  const confirm = useMutation({
    mutationFn: () => {
      if (!proposalId) throw new Error('Proposed change is no longer available')
      return confirmRiskLimits(proposalId, reason)
    },
    onSuccess: (result) => {
      setProposalId(null)
      setReason('')
      setDraft(null)
      addAlert('audit', `Risk limits confirmed. Audit event ${result.audit_event_id}.`, result.audit_event_id)
      void queryClient.invalidateQueries({ queryKey: ['risk-limits'] })
      void queryClient.invalidateQueries({ queryKey: ['audit-events'] })
    },
  })

  const telemetry = limitsQuery.data?.telemetry
  const reconciliation = reconciliationQuery.data
  const telemetryHistory = limitsQuery.data?.telemetry_history ?? []
  const historyValues = telemetryHistory.flatMap((point) => [point.portfolio_var, point.portfolio_es])
    .filter((value): value is number => value !== null)
  const historyMin = Math.min(0, ...historyValues)
  const historyMax = Math.max(0, ...historyValues)
  const historyRange = historyMax - historyMin || 1
  const historyPath = (key: 'portfolio_var' | 'portfolio_es') => telemetryHistory
    .map((point, index) => {
      const value = point[key]
      if (value === null) return null
      const x = 12 + index / Math.max(1, telemetryHistory.length - 1) * 276
      const y = 110 - (value - historyMin) / historyRange * 100
      return `${x},${y}`
    })
    .filter((point): point is string => point !== null)
    .join(' ')
  useEffect(() => {
    if (reconciliation?.status === 'mismatch' || reconciliation?.status === 'halted' || reconciliation?.status === 'error') {
      addAlert('reconciliation', `Reconciliation state: ${reconciliation.status}${reconciliation.halt_reason ? ` (${reconciliation.halt_reason})` : ''}.`, `reconciliation-${reconciliation.updated_at}`)
    }
  }, [addAlert, reconciliation])
  useEffect(() => {
    if (limitsQuery.isError || reconciliationQuery.isError) {
      addAlert('stale_data', 'Risk or reconciliation service is unavailable; controls are not safe to use.', 'risk-service-unavailable')
    }
  }, [addAlert, limitsQuery.isError, reconciliationQuery.isError])

  const setNumeric = (key: keyof RiskLimitValues, value: string) => {
    if (!draft || key === 'drawdown_tiers') return
    const number = Number(value)
    if (value.trim() === '' || !Number.isFinite(number)) return
    setDraft({ ...draft, [key]: Number.isInteger(draft[key] as number) ? Math.trunc(number) : number })
  }

  return (
    <div className="page risk-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">SAFETY / CONTROL PLANE</div>
          <h1>Risk &amp; Reconciliation</h1>
          <p>Paper/replay controls only. Risk limits are read-only unless proposed and explicitly confirmed.</p>
        </div>
        <span className={`tag ${limitsQuery.data?.kill_switch_armed ? 'tag-red' : 'tag-amber'}`}>
          {limitsQuery.data?.kill_switch_armed ? 'HALT LATCHED' : 'PAPER CONTROL'}
        </span>
      </div>

      {(limitsQuery.isError || reconciliationQuery.isError) && (
        <div className="notice notice-danger" role="alert">
          <ShieldAlert size={18} /> Risk/reconciliation service unavailable. Do not rely on cached values or submit changes.
        </div>
      )}

      <section className="risk-grid">
        <article className="panel">
          <div className="panel-heading">
            <div><h2>Risk limits</h2><p>Current server-side limits · last updated {formatTimestamp(limitsQuery.data?.updated_at)}</p></div>
            <ShieldCheck size={18} />
          </div>
          {limitsQuery.isPending ? <div className="empty-state">Loading risk limits…</div> : limitsQuery.data ? (
            <>
              <dl className="risk-limit-list">
                {Object.entries(limitsQuery.data.limits).filter(([key]) => key !== 'drawdown_tiers').map(([key, value]) => (
                  <div key={key} className="risk-limit-row">
                    <dt>{key.replaceAll('_', ' ')}</dt>
                    <dd>{typeof value === 'number' && key.endsWith('_pct') ? `${(value * 100).toFixed(2)}%` : String(value)}</dd>
                  </div>
                ))}
              </dl>
              <div className="risk-telemetry">
                <h3>Active replay telemetry</h3>
                {!telemetry?.available ? (
                  <div className="empty-state compact">Not instrumented while no replay OMS is active. No live portfolio telemetry is connected.</div>
                ) : (
                  <div className="risk-telemetry-grid">
                    <div><span>Equity</span><strong>{display(telemetry.equity)}</strong></div>
                    <div><span>Daily P&amp;L</span><strong>{display(telemetry.daily_pnl)}</strong></div>
                    <div><span>Drawdown</span><strong>{telemetry.drawdown_pct === null ? 'Not instrumented' : `${(telemetry.drawdown_pct * 100).toFixed(2)}%`}</strong></div>
                    <div><span>Drawdown tier</span><strong>{telemetry.drawdown_tier ?? 'Not instrumented'}</strong></div>
                    <div><span>Portfolio VaR</span><strong>{display(telemetry.portfolio_var)}</strong></div>
                    <div><span>Portfolio ES</span><strong>{display(telemetry.portfolio_es)}</strong></div>
                    <div><span>Orders / minute</span><strong>{display(telemetry.orders_last_minute)}</strong></div>
                    <div><span>Blackout active</span><strong>{telemetry.blackout_active === null ? 'Not instrumented' : String(telemetry.blackout_active)}</strong></div>
                    <div className="risk-exposure"><span>Exposure by symbol</span><strong>{Object.keys(telemetry.exposure_units).length ? JSON.stringify(telemetry.exposure_units) : 'None reported'}</strong></div>
                  </div>
                )}
                {telemetry?.available && telemetry.equity !== null && telemetry.equity > 0 && (
                  <div className="risk-utilization">
                    <h3>Limit utilization</h3>
                    {[
                      {
                        label: 'Daily loss',
                        used: telemetry.daily_pnl === null ? null : Math.max(0, -telemetry.daily_pnl),
                        limit: telemetry.equity * limitsQuery.data.limits.daily_loss_limit_pct,
                      },
                      {
                        label: 'Drawdown',
                        used: telemetry.drawdown_pct === null ? null : Math.max(0, telemetry.drawdown_pct),
                        limit: limitsQuery.data.limits.max_drawdown_pct,
                      },
                    ].map((item) => {
                      const percentage = item.used === null ? null : Math.min(100, Math.max(0, item.used / item.limit * 100))
                      return <div className="utilization-row" key={item.label}>
                        <div><span>{item.label}</span><strong>{percentage === null ? 'Not instrumented' : `${percentage.toFixed(1)}%`}</strong></div>
                        <div className="utilization-track" role="progressbar" aria-label={`${item.label} limit utilization`} aria-valuenow={percentage ?? 0} aria-valuemin={0} aria-valuemax={100}>
                          <span style={{ width: `${percentage ?? 0}%` }} />
                        </div>
                      </div>
                    })}
                  </div>
                )}
                <div className="risk-history">
                  <h3>VaR / ES history</h3>
                  {telemetryHistory.length ? (
                    <div className="risk-history-chart">
                      <svg className="risk-history-svg" viewBox="0 0 300 125" role="img" aria-label="Portfolio VaR and expected shortfall history">
                        <path d="M12 110H288M12 60H288M12 10H288" stroke="var(--border-soft)" strokeDasharray="3 3" />
                        <polyline points={historyPath('portfolio_var')} fill="none" stroke="var(--blue)" strokeWidth="2" />
                        <polyline points={historyPath('portfolio_es')} fill="none" stroke="var(--amber)" strokeWidth="2" />
                        {telemetryHistory.map((point, index) => {
                          const x = 12 + index / Math.max(1, telemetryHistory.length - 1) * 276
                          return <g key={`${point.timestamp}-${index}`}>
                            {point.portfolio_var !== null && <circle cx={x} cy={110 - (point.portfolio_var - historyMin) / historyRange * 100} r="2.5" fill="var(--blue)"><title>VaR {point.portfolio_var} · {formatTimestamp(point.timestamp)}</title></circle>}
                            {point.portfolio_es !== null && <circle cx={x} cy={110 - (point.portfolio_es - historyMin) / historyRange * 100} r="2.5" fill="var(--amber)"><title>ES {point.portfolio_es} · {formatTimestamp(point.timestamp)}</title></circle>}
                          </g>
                        })}
                      </svg>
                      <div className="risk-history-legend"><span><i className="legend-var" /> VaR</span><span><i className="legend-es" /> ES</span></div>
                      <div className="muted-copy">Updated {formatTimestamp(telemetryHistory[telemetryHistory.length - 1]?.timestamp)} · values are sourced from the active replay.</div>
                    </div>
                  ) : <div className="empty-state compact">Not instrumented: no active replay VaR/ES history is available.</div>}
                </div>
                <div className="blackout-calendar"><h3>Blackout calendar</h3><span>Not instrumented: no macro-event calendar is connected.</span></div>
              </div>
              <div className="risk-limit-actions">
                {!draft ? (
                  <button
                    className="button button-quiet"
                    type="button"
                    disabled={limitsQuery.data.active_jobs > 0 || limitsQuery.data.kill_switch_armed}
                    onClick={() => setDraft(structuredClone(limitsQuery.data!.limits))}
                  >
                    Propose limit change
                  </button>
                ) : (
                  <div className="limit-proposal">
                    <h3>Propose new limits</h3>
                    <p>Changes are rejected by the server while any replay is active. Drawdown tiers are unchanged in this editor.</p>
                    <div className="limit-edit-grid">
                      {(Object.keys(draft) as (keyof RiskLimitValues)[]).filter((key) => key !== 'drawdown_tiers').map((key) => (
                        <label className="field" key={key}>
                          {key.replaceAll('_', ' ')}
                          <input
                            type="number"
                            step={key.endsWith('_pct') || key === 'var_confidence' ? '0.001' : '1'}
                            value={draft[key] as number}
                            onChange={(event) => setNumeric(key, event.target.value)}
                            aria-label={`New ${key.replaceAll('_', ' ')}`}
                          />
                        </label>
                      ))}
                    </div>
                    {!proposalId ? (
                      <div className="form-actions">
                        <button className="button button-primary" type="button" disabled={propose.isPending || limitsQuery.data.active_jobs > 0} onClick={() => propose.mutate(draft)}>
                          {propose.isPending ? 'Proposing…' : 'Submit proposal'}
                        </button>
                        <button className="button button-quiet" type="button" onClick={() => { setDraft(null); propose.reset() }}>Cancel</button>
                      </div>
                    ) : (
                      <div className="confirm-limit-box">
                        <div className="notice notice-warning"><AlertTriangle size={17} /> Proposal {proposalId} expires {formatTimestamp(propose.data?.expires_at)}. Confirm with a typed reason.</div>
                        <label className="field">Reason for this risk-limit change
                          <textarea value={reason} onChange={(event) => setReason(event.target.value)} minLength={12} maxLength={1000} rows={3} />
                        </label>
                        <div className="form-actions">
                          <button className="button button-danger" type="button" disabled={reason.trim().length < 12 || confirm.isPending} onClick={() => confirm.mutate()}>
                            {confirm.isPending ? 'Confirming…' : 'Confirm change'}
                          </button>
                          <button className="button button-quiet" type="button" onClick={() => { setProposalId(null); setDraft(null); setReason(''); propose.reset() }}>Discard proposal</button>
                        </div>
                      </div>
                    )}
                    {(propose.error || confirm.error) && <div className="inline-error" role="alert">{(propose.error ?? confirm.error)?.message}</div>}
                  </div>
                )}
                {limitsQuery.data.active_jobs > 0 && <span className="muted-copy">Limit changes are disabled while a replay is active.</span>}
              </div>
            </>
          ) : <div className="empty-state">Risk limits unavailable; cached values are hidden.</div>}
        </article>

        <article className="panel">
          <div className="panel-heading">
            <div><h2>Reconciliation</h2><p>OMS vs broker snapshot · updated {formatTimestamp(reconciliation?.updated_at)}</p></div>
            {reconciliation?.status === 'clear' ? <CheckCircle2 size={18} /> : <ShieldAlert size={18} />}
          </div>
          {reconciliationQuery.isPending ? <div className="empty-state">Loading reconciliation…</div> : reconciliation ? (
            <>
              <div className={`notice ${reconciliation.status === 'clear' ? 'notice-success' : 'notice-danger'}`}>
                {reconciliation.status === 'clear' ? <CheckCircle2 size={18} /> : <ShieldAlert size={18} />}
                <div><strong>{reconciliation.status.replaceAll('_', ' ')}</strong><span>{reconciliation.available ? (reconciliation.halt_reason ?? 'OMS and broker snapshots reported by the active paper replay.') : 'Not instrumented: there is no persistent/global broker OMS in this console.'}</span></div>
              </div>
              <div className="reconciliation-meta"><Clock3 size={14} /> Last reconciliation: {formatTimestamp(reconciliation.last_reconciliation_at)}</div>
              {reconciliation.divergences.length > 0 && <ul className="blocker-list">{reconciliation.divergences.map((item) => <li key={item}><AlertTriangle size={14} />{item}</li>)}</ul>}
              <div className="reconciliation-columns">
                <div><h3>OMS positions</h3>{reconciliation.local_positions.length ? reconciliation.local_positions.map((position, index) => <p key={`${position.symbol}-${index}`}>{position.symbol} · {position.side} · {position.units}</p>) : <div className="empty-state compact">No positions reported</div>}</div>
                <div><h3>Broker positions</h3>{reconciliation.broker_positions.length ? reconciliation.broker_positions.map((position, index) => <p key={`${position.symbol}-${index}`}>{position.symbol} · {position.side} · {position.units}</p>) : <div className="empty-state compact">No positions reported</div>}</div>
              </div>
              <div className="panel-footnote">Limitations: blackout calendar, historical VaR/ES outside an active replay, and broker reconciliation when no replay OMS is active are not instrumented.</div>
            </>
          ) : <div className="empty-state">Reconciliation unavailable; stale values are not shown.</div>}
        </article>
      </section>
    </div>
  )
}

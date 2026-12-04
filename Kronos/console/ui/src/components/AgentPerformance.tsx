import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { formatTimestamp, getRunAgents, getRuns } from '../api/client'
import type { RunSummary } from '../api/client'

const EMPTY_RUNS: RunSummary[] = []

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return 'Not instrumented'
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : 'Not instrumented'
  }
  if (typeof value === 'boolean' || typeof value === 'string') return String(value)
  if (Array.isArray(value)) return value.length ? value.map(displayValue).join(', ') : 'None recorded'
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
    return entries.length
      ? entries.map(([key, item]) => `${key.replaceAll('_', ' ')}: ${displayValue(item)}`).join(' · ')
      : 'Not instrumented'
  }
  return 'Not instrumented'
}

function label(value: string): string {
  return value.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export function AgentPerformance() {
  const [runId, setRunId] = useState('')
  const runsQuery = useQuery({ queryKey: ['runs'], queryFn: getRuns })
  const completedRuns = (runsQuery.data?.runs ?? EMPTY_RUNS).filter((run) => run.status === 'completed')
  const selectedRunId = runId || completedRuns[0]?.run_id || ''
  const agentQuery = useQuery({
    queryKey: ['run-agents', selectedRunId],
    queryFn: () => getRunAgents(selectedRunId),
    enabled: Boolean(selectedRunId),
  })
  const response = agentQuery.data
  const latencyRows = response?.agents.map((agent) => ({
    agent: agent.agent,
    p50: agent.latency.p50_ms,
    p95: agent.latency.p95_ms,
    p99: agent.latency.p99_ms,
  })) ?? []

  return (
    <div className="page agent-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">PIPELINE TELEMETRY</div>
          <h1>Agent Performance</h1>
          <p>Per-run metrics use persisted replay artifacts and audit records. Unrecorded metrics are explicitly marked.</p>
        </div>
        <label className="run-select">
          <span>Completed run</span>
          <select aria-label="Select agent performance run" value={selectedRunId} onChange={(event) => setRunId(event.target.value)}>
            <option value="">Select a completed run</option>
            {completedRuns.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id.slice(0, 12)} · seed {run.seed}</option>)}
          </select>
        </label>
      </div>

      {runsQuery.isLoading && <div className="panel empty-state">Loading runs…</div>}
      {runsQuery.isError && <div className="notice notice-danger" role="alert">Could not load runs: {runsQuery.error.message}</div>}
      {!runsQuery.isLoading && !runsQuery.isError && completedRuns.length === 0 && <div className="panel empty-state">No completed replay runs are available.</div>}
      {agentQuery.isLoading && <div className="panel empty-state">Loading agent telemetry…</div>}
      {agentQuery.isError && <div className="notice notice-danger" role="alert">Agent telemetry unavailable: {agentQuery.error.message}</div>}
      {response && (
        <>
          <div className={`notice ${response.audit_chain_status === 'intact' ? 'notice-success' : 'notice-danger'}`} role={response.audit_chain_status === 'intact' ? 'status' : 'alert'}>
            <div><strong>Audit chain: {response.audit_chain_status}</strong><span>{response.audit_event_count ?? 'Not instrumented'} events · Last updated {formatTimestamp(response.updated_at)}{response.audit_first_broken_line ? ` · First broken line ${response.audit_first_broken_line}` : ''}</span></div>
          </div>
          <section className="panel latency-panel">
            <div className="panel-heading"><div><h2>Audit-recorded latency distribution</h2><p>Latency percentiles from recorded audit events; no latency samples are omitted silently.</p></div></div>
            {latencyRows.some((row) => row.p50 !== null || row.p95 !== null || row.p99 !== null) ? (
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={latencyRows} margin={{ left: 8, right: 15 }}>
                  <CartesianGrid stroke="#253242" strokeDasharray="3 3" />
                  <XAxis dataKey="agent" interval={0} angle={-15} textAnchor="end" height={65} />
                  <YAxis unit=" ms" />
                  <Tooltip />
                  <Bar dataKey="p50" name="p50 ms" fill="#66a8ff" />
                  <Bar dataKey="p95" name="p95 ms" fill="#45d6a0" />
                  <Bar dataKey="p99" name="p99 ms" fill="#f2b85c" />
                </BarChart>
              </ResponsiveContainer>
            ) : <div className="empty-state">Latency samples are not instrumented for this run.</div>}
          </section>

          <section className="agent-card-grid" aria-label="Agent metric cards">
            {response.agents.map((agent) => (
              <article className="panel agent-card" key={agent.agent}>
                <div className="panel-heading">
                  <div><h2>{agent.agent}</h2><p>{agent.latency.sample_count} latency samples</p></div>
                  <span className={`tag ${response.audit_chain_status === 'intact' ? 'tag-green' : 'tag-red'}`}>Audit {response.audit_chain_status}</span>
                </div>
                <dl className="agent-summary-grid">
                  <div><dt>Calls</dt><dd>{displayValue(agent.call_count)}</dd></div>
                  <div><dt>Errors</dt><dd>{displayValue(agent.error_count)}</dd></div>
                  <div><dt>Timeouts</dt><dd>{displayValue(agent.timeout_count)}</dd></div>
                  <div><dt>p50 / p95 / p99</dt><dd>{[agent.latency.p50_ms, agent.latency.p95_ms, agent.latency.p99_ms].map((value) => value === null ? 'Not instrumented' : `${value.toFixed(2)} ms`).join(' / ')}</dd></div>
                </dl>
                <h3>Domain metrics</h3>
                <dl className="agent-metric-list">
                  {Object.entries(agent.metrics).map(([name, value]) => (
                    <div key={name}><dt>{label(name)}</dt><dd>{displayValue(value)}</dd></div>
                  ))}
                </dl>
                {agent.not_instrumented.length > 0 && (
                  <div className="agent-missing"><strong>Not instrumented</strong><ul>{agent.not_instrumented.map((item) => <li key={item}>{item}</li>)}</ul></div>
                )}
              </article>
            ))}
          </section>
          <section className="panel">
            <div className="panel-heading"><div><h2>Agent comparison</h2><p>Audit event counts are shown separately from call counts.</p></div></div>
            <div className="analytics-table-wrap"><table className="analytics-table">
              <thead><tr><th>Agent</th><th>Audit events</th><th>Calls</th><th>Errors</th><th>Timeouts</th><th>p50 ms</th><th>p95 ms</th><th>p99 ms</th></tr></thead>
              <tbody>{response.agents.map((agent) => {
                const auditEvents = agent.agent === 'Audit' ? response.audit_event_count : null
                return <tr key={agent.agent}><td>{agent.agent}</td><td>{displayValue(auditEvents)}</td><td>{displayValue(agent.call_count)}</td><td>{displayValue(agent.error_count)}</td><td>{displayValue(agent.timeout_count)}</td><td>{displayValue(agent.latency.p50_ms)}</td><td>{displayValue(agent.latency.p95_ms)}</td><td>{displayValue(agent.latency.p99_ms)}</td></tr>
              })}</tbody>
            </table></div>
          </section>
        </>
      )}
    </div>
  )
}

export default AgentPerformance

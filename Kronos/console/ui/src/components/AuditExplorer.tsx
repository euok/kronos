import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, Search, ShieldAlert, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import { formatTimestamp, getAuditEvents, verifyAuditChain } from '../api/client'
import { useConsoleStore } from '../store'

const PAGE_SIZE = 25

export function AuditExplorer() {
  const queryClient = useQueryClient()
  const addAlert = useConsoleStore((state) => state.addAlert)
  const [search, setSearch] = useState('')
  const [runId, setRunId] = useState('')
  const [component, setComponent] = useState('')
  const [eventType, setEventType] = useState('')
  const [offset, setOffset] = useState(0)
  const filters = {
    q: search.trim() || undefined,
    run_id: runId.trim() || undefined,
    component: component.trim() || undefined,
    event_type: eventType.trim() || undefined,
    offset,
    limit: PAGE_SIZE,
  }
  const eventsQuery = useQuery({
    queryKey: ['audit-events', filters],
    queryFn: () => getAuditEvents(filters),
    refetchInterval: 20_000,
  })
  const verification = useMutation({
    mutationFn: () => verifyAuditChain(runId.trim() || undefined),
    onSuccess: async (result) => {
      await queryClient.invalidateQueries({ queryKey: ['audit-events'] })
      if (!result.verified) {
        const broken = result.files.find((file) => file.verified === false)
        addAlert('audit', `Audit chain verification failed${broken?.first_broken_line ? ` at ${broken.run_id}, line ${broken.first_broken_line}` : '.'}`, `audit-broken-${broken?.run_id ?? 'all'}-${broken?.first_broken_line ?? 'unknown'}`)
      }
    },
  })
  const response = eventsQuery.data
  useEffect(() => {
    if (response?.events.some((event) => event.source_status === 'broken')) {
      addAlert('audit', 'Audit explorer detected a broken hash-chain event.', 'audit-chain-broken')
    }
  }, [addAlert, response])

  const exportEvents = () => {
    if (!response?.events.length) return
    const blob = new Blob([JSON.stringify(response.events, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'kronos-audit-events.json'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const updateFilter = (setter: (value: string) => void) => (value: string) => {
    setter(value)
    setOffset(0)
  }

  return (
    <div className="page audit-page">
      <div className="page-heading">
        <div><div className="eyebrow">GOVERNANCE / IMMUTABLE RECORDS</div><h1>Audit Explorer</h1><p>Search paper/replay audit events and verify their cryptographic hash chains.</p></div>
        <div className="audit-actions">
          <button type="button" className="button button-quiet" disabled={!response?.events.length} onClick={exportEvents}><Download size={15} /> Export JSON</button>
          <button type="button" className="button button-primary" disabled={verification.isPending} onClick={() => verification.mutate()}>
            {verification.isPending ? 'Verifying…' : 'Verify chain'}
          </button>
        </div>
      </div>

      {eventsQuery.isError && <div className="notice notice-danger" role="alert"><ShieldAlert size={17} /> Audit service unavailable. No cached events are shown.</div>}
      {verification.data && (
        <div className={`notice ${verification.data.verified ? 'notice-success' : 'notice-danger'}`} role="status">
          {verification.data.verified ? <ShieldCheck size={18} /> : <ShieldAlert size={18} />}
          <div>
            <strong>{verification.data.verified ? 'All available chains verified' : 'Audit verification failed'}</strong>
            {verification.data.files.map((file) => (
              <span key={file.run_id}>{file.run_id}: {file.verified ? 'verified' : file.available ? `broken${file.first_broken_line ? ` at line ${file.first_broken_line}` : ''}` : file.error ?? 'unavailable'}</span>
            ))}
          </div>
        </div>
      )}
      {verification.error && <div className="notice notice-danger" role="alert"><ShieldAlert size={17} />{verification.error.message}</div>}

      <section className="panel">
        <div className="panel-heading"><div><h2>Event log</h2><p>{response ? `${response.total} matching events · updated ${formatTimestamp(response.updated_at)}` : 'Paginated, searchable audit records'}</p></div><Search size={17} /></div>
        <div className="audit-filters">
          <label className="field">Search event/payload<input value={search} onChange={(event) => updateFilter(setSearch)(event.target.value)} placeholder="Search text" /></label>
          <label className="field">Run ID<input value={runId} onChange={(event) => updateFilter(setRunId)(event.target.value)} placeholder="Any run" /></label>
          <label className="field">Component<input value={component} onChange={(event) => updateFilter(setComponent)(event.target.value)} placeholder="e.g. A6" /></label>
          <label className="field">Event type<input value={eventType} onChange={(event) => updateFilter(setEventType)(event.target.value)} placeholder="Any event" /></label>
        </div>
        {response?.source_issues.map((issue) => <div className="notice notice-warning" key={`${issue.run_id}-${issue.message}`}><ShieldAlert size={15} />{issue.run_id}: {issue.message}</div>)}
        {eventsQuery.isPending ? <div className="empty-state">Loading audit events…</div> : response?.events.length ? (
          <div className="audit-table-wrap">
            <table className="analytics-table audit-table">
              <thead><tr><th>Seq</th><th>Timestamp</th><th>Run</th><th>Component / event</th><th>Hash</th><th>Chain</th><th>Details</th></tr></thead>
              <tbody>{response.events.map((event) => (
                <tr key={`${event.run_id}-${event.sequence}`}>
                  <td>{event.sequence}</td>
                  <td>{formatTimestamp(event.timestamp)}</td>
                  <td>{event.run_id}</td>
                  <td>{event.component} · {event.event_type}</td>
                  <td><code title={event.event_hash}>{event.event_hash.slice(0, 14)}…</code></td>
                  <td><span className={`tag ${event.source_status === 'intact' ? 'tag-green' : 'tag-red'}`}>{event.source_status}</span></td>
                  <td><details><summary>JSON</summary><pre className="inspector-json">{JSON.stringify(event, null, 2)}</pre></details></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        ) : <div className="empty-state">{eventsQuery.isError ? 'Audit events unavailable.' : 'No matching audit events.'}</div>}
        <div className="audit-pagination">
          <span>Showing {response?.total ? offset + 1 : 0}–{Math.min(offset + PAGE_SIZE, response?.total ?? 0)} of {response?.total ?? 0}</span>
          <div>
            <button type="button" className="button button-quiet" disabled={offset === 0 || eventsQuery.isFetching} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous</button>
            <button type="button" className="button button-quiet" disabled={!response || offset + PAGE_SIZE >= response.total || eventsQuery.isFetching} onClick={() => setOffset(offset + PAGE_SIZE)}>Next</button>
          </div>
        </div>
        {response && <div className="panel-footnote">Every audit panel updated {formatTimestamp(response.updated_at)}. Event hashes and payloads are read-only.</div>}
      </section>
    </div>
  )
}

export function AlertCenter() {
  const alerts = useConsoleStore((state) => state.alerts)
  const dismissAlert = useConsoleStore((state) => state.dismissAlert)
  return (
    <div className="page alerts-page">
      <div className="page-heading"><div><div className="eyebrow">OPERATIONS / NOTIFICATIONS</div><h1>Alert Center</h1><p>Persistent in-console record of safety and service notifications.</p></div><span className="tag tag-neutral">{alerts.length} active</span></div>
      <section className="panel">
        <div className="panel-heading"><div><h2>Alerts</h2><p>Dismiss only after reviewing the underlying state.</p></div></div>
        {alerts.length ? <div className="alert-list">{alerts.map((alert) => (
          <article className="alert-row" key={alert.id}>
            <ShieldAlert size={17} />
            <div><strong>{alert.kind.replaceAll('_', ' ')}</strong><p>{alert.message}</p><small>{formatTimestamp(alert.createdAt)}</small></div>
            <button className="button button-quiet" type="button" onClick={() => dismissAlert(alert.id)}>Dismiss</button>
          </article>
        ))}</div> : <div className="empty-state">No active alerts. Errors, stale data and safety events will appear here.</div>}
      </section>
    </div>
  )
}

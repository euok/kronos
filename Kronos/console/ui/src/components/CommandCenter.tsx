import { useQuery } from '@tanstack/react-query'
import { Activity, ArrowRight, Clock3, Database, ShieldAlert, ShieldCheck } from 'lucide-react'
import { formatTimestamp, getHealth, getRuns } from '../api/client'

type Props = { onOpenRuns: () => void }

function HealthBadge({ label, value, severity = 'neutral' }: { label: string; value: string; severity?: 'good' | 'bad' | 'warn' | 'neutral' }) {
  return (
    <div className="health-badge">
      <span className={`status-dot ${severity}`} />
      <span className="health-label">{label}</span>
      <strong>{value.replaceAll('_', ' ')}</strong>
    </div>
  )
}

export function CommandCenter({ onOpenRuns }: Props) {
  const health = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 15_000,
  })
  const runs = useQuery({
    queryKey: ['runs'],
    queryFn: getRuns,
    refetchInterval: 10_000,
  })
  const healthData = health.data
  const activeRun = runs.data?.runs.find((run) => run.status === 'queued' || run.status === 'running')
  const healthyServices = healthData?.services.filter((service) => service.status === 'up').length ?? 0
  const servicesUp = healthData?.services.length ? `${healthyServices}/${healthData.services.length}` : 'Unavailable'
  const timestamp = healthData?.last_updated

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">OVERVIEW / LOCAL REPLAY</div>
          <h1>Command Center</h1>
          <p>System status and replay activity. No live trading telemetry is connected.</p>
        </div>
        <button type="button" className="button button-primary" onClick={onOpenRuns}>Open Run Control <ArrowRight size={16} /></button>
      </div>

      {health.isError && <div className="notice notice-danger" role="alert"><ShieldAlert size={18} /> Health service unavailable. Run controls remain disabled until status can be verified.</div>}
      {healthData && (healthData.status !== 'healthy' || healthData.live_data_status !== 'fresh') && (
        <div className="notice notice-danger" role="alert">
          <ShieldAlert size={18} />
          <div><strong>Degraded system state</strong><span>Live data is {healthData.live_data_status.replaceAll('_', ' ')}. This console supports historical replay only; these values are not live market state.</span></div>
        </div>
      )}

      <section className="health-strip" aria-label="System health">
        <HealthBadge label="Services up" value={health.isPending ? 'Loading' : servicesUp} severity={healthData?.status === 'healthy' ? 'good' : 'bad'} />
        <HealthBadge label="Data freshness" value={healthData?.live_data_status ?? 'Unavailable'} severity={healthData?.live_data_status === 'fresh' ? 'good' : 'bad'} />
        <HealthBadge label="Reconciliation" value={healthData?.reconciliation_status ?? 'Unavailable'} severity={healthData?.reconciliation_status === 'clear' ? 'good' : 'bad'} />
        <HealthBadge label="Kill switch" value={healthData?.kill_switch_status ?? 'Unavailable'} severity={healthData?.kill_switch_status === 'armed' ? 'bad' : 'warn'} />
        <div className="strip-updated"><Clock3 size={13} /> Updated {formatTimestamp(timestamp)}</div>
      </section>

      <section className="metric-grid" aria-label="Trading and replay metrics">
        <article className="metric-card">
          <div className="metric-icon blue"><Activity size={18} /></div>
          <div className="metric-label">Active replay</div>
          <div className="metric-value">{activeRun ? activeRun.status : 'None'}</div>
          <div className="metric-foot">{activeRun ? `Run ${activeRun.run_id.slice(0, 10)} · seed ${activeRun.seed}` : 'No queued or running replay'}</div>
        </article>
        <article className="metric-card">
          <div className="metric-icon green"><ShieldCheck size={18} /></div>
          <div className="metric-label">Today's equity</div>
          <div className="metric-value subdued">Not instrumented</div>
          <div className="metric-foot">No portfolio-level equity endpoint</div>
        </article>
        <article className="metric-card">
          <div className="metric-icon amber"><Database size={18} /></div>
          <div className="metric-label">Open positions</div>
          <div className="metric-value subdued">Not instrumented</div>
          <div className="metric-foot">OMS is isolated inside replay jobs</div>
        </article>
        <article className="metric-card">
          <div className="metric-icon amber"><Activity size={18} /></div>
          <div className="metric-label">Drawdown</div>
          <div className="metric-value subdued">Not instrumented</div>
          <div className="metric-foot">No portfolio analytics endpoint</div>
        </article>
      </section>

      <section className="dashboard-grid">
        <article className="panel">
          <div className="panel-heading"><div><h2>Service health</h2><p>Current API-reported state</p></div><span className={`tag ${healthData?.status === 'healthy' ? 'tag-green' : 'tag-red'}`}>{healthData?.status ?? (health.isPending ? 'loading' : 'unavailable')}</span></div>
          {health.isPending ? <div className="empty-state">Loading service health…</div> : healthData ? (
            <div className="service-list">
              {healthData.services.map((service) => (
                <div className="service-row" key={service.name}>
                  <span className={`status-dot ${service.status === 'up' ? 'green' : 'red'}`} />
                  <div className="service-name"><strong>{service.name.replaceAll('_', ' ')}</strong><small>{service.detail}</small></div>
                  <div className="service-state"><span className={`tag ${service.status === 'up' ? 'tag-green' : 'tag-red'}`}>{service.status.replaceAll('_', ' ')}</span><small>{formatTimestamp(service.last_updated)}</small></div>
                </div>
              ))}
            </div>
          ) : <div className="empty-state">Service state unavailable.</div>}
        </article>

        <article className="panel">
          <div className="panel-heading"><div><h2>Recent runs</h2><p>Persisted replay jobs</p></div><button type="button" className="text-button" onClick={onOpenRuns}>View all <ArrowRight size={14} /></button></div>
          {runs.isPending ? <div className="empty-state">Loading recent runs…</div> : runs.data?.runs.length ? (
            <div className="run-list">
              {runs.data.runs.slice(0, 5).map((run) => (
                <div className="run-row" key={run.run_id}>
                  <span className={`status-dot ${run.status === 'completed' ? 'green' : run.status === 'failed' ? 'red' : 'amber'}`} />
                  <div className="run-name"><strong>{run.run_id.slice(0, 12)}</strong><small>Seed {run.seed} · {formatTimestamp(run.updated_at)}</small></div>
                  <span className={`tag ${run.status === 'completed' ? 'tag-green' : run.status === 'failed' ? 'tag-red' : 'tag-amber'}`}>{run.status}</span>
                </div>
              ))}
            </div>
          ) : <div className="empty-state">{runs.isError ? 'Run history unavailable.' : 'No replay runs recorded yet.'}</div>}
        </article>
      </section>

      <section className="panel alert-panel">
        <div className="panel-heading"><div><h2>Alerts & blockers</h2><p>Explicitly surfaced from health status</p></div></div>
        {healthData?.blockers.length ? (
          <ul className="blocker-list">{healthData.blockers.map((blocker) => <li key={blocker}><ShieldAlert size={15} />{blocker.replaceAll('_', ' ')}</li>)}</ul>
        ) : healthData ? <div className="empty-state compact">No reported blockers.</div> : <div className="empty-state compact">Health alert state unavailable.</div>}
        <div className="panel-footnote">Audit events and kill-switch state are not exposed by the Phase 1 API.</div>
      </section>
    </div>
  )
}

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { AlertTriangle, Check, Clock3, Copy, Pause, Play, RotateCcw, Save, Square } from 'lucide-react'
import { formatTimestamp, getHealth, getJob, getRun, getRuns, streamJobEvents, submitReplay, type JobEvent, type ReplayJobRequest } from '../api/client'

const PRESETS_KEY = 'kronos-console-presets'
type Preset = { name: string; config: ReplayJobRequest }

const initialForm: ReplayJobRequest = {
  data_file: 'historical_prices.csv',
  symbol: 'XAU/USD',
  bars: 1000,
  step: 5,
  lookback: 400,
  risk_window: 250,
  pred_len: 12,
  timeframe: '1d',
  bar_timestamp_convention: 'start',
  profile: 'config/profiles/xauusd_1d_v1.yaml',
  overrides: [],
  n_paths: 100,
  device: 'cpu',
  seed: 42,
  spread_bps: 1,
  commission_per_unit: 0.005,
  risk_profile: 'default',
  forecaster_mode: 'stub',
  model: 'NeoQuasar/Kronos-small',
  tokenizer: 'NeoQuasar/Kronos-Tokenizer-base',
}

function readPresets(): Preset[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(PRESETS_KEY) ?? '[]')
    return Array.isArray(parsed) ? parsed as Preset[] : []
  } catch {
    return []
  }
}

function NumberField({ label, name, value, min, max, onChange, step = 'any' }: {
  label: string
  name: keyof ReplayJobRequest
  value: number
  min: number
  max: number
  onChange: (name: keyof ReplayJobRequest, value: number) => void
  step?: number | 'any'
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" name={name} value={value} min={min} max={max} step={step} required onChange={(event) => {
        const parsed = Number(event.target.value)
        if (Number.isFinite(parsed)) onChange(name, parsed)
      }} />
    </label>
  )
}

export function RunControl() {
  const queryClient = useQueryClient()
  const [form, setForm] = useState<ReplayJobRequest>(initialForm)
  const [presets, setPresets] = useState(readPresets)
  const [presetName, setPresetName] = useState('')
  const [selectedPreset, setSelectedPreset] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [streamEvents, setStreamEvents] = useState<JobEvent[]>([])
  const [streamError, setStreamError] = useState('')
  const [notice, setNotice] = useState('')
  const [reproduceBusy, setReproduceBusy] = useState(false)

  const health = useQuery({ queryKey: ['health'], queryFn: getHealth, refetchInterval: 15_000 })
  const runs = useQuery({ queryKey: ['runs'], queryFn: getRuns, refetchInterval: 10_000 })
  const currentJob = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => getJob(jobId ?? ''),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status
      return status === 'completed' || status === 'failed' ? false : 2_000
    },
  })

  const start = useMutation({
    mutationFn: submitReplay,
    onSuccess: (result) => {
      setJobId(result.job_id)
      setStreamEvents([])
      setStreamError('')
      setNotice('')
      queryClient.invalidateQueries({ queryKey: ['runs'] })
    },
    onError: (error) => setNotice(error instanceof Error ? error.message : 'Replay could not be started'),
  })

  const canRun = Boolean(
    health.data?.replay_ready
    && health.data.services.some((service) => service.name === 'console_api' && service.status === 'up')
    && health.data.services.some((service) => service.name === 'replay_worker' && service.status === 'up')
    && health.data.live_data_status !== 'stale',
  )

  useEffect(() => {
    if (!jobId || currentJob.data?.status === 'completed' || currentJob.data?.status === 'failed') return
    const controller = new AbortController()
    streamJobEvents(jobId, (event) => {
      setStreamEvents((previous) => previous.some((item) => item.sequence === event.sequence) ? previous : [...previous, event])
      if (event.event_type === 'completed' || event.event_type === 'failed') {
        queryClient.invalidateQueries({ queryKey: ['job', jobId] })
        queryClient.invalidateQueries({ queryKey: ['runs'] })
      }
    }, controller.signal).catch((error: unknown) => {
      if (!controller.signal.aborted) setStreamError(error instanceof Error ? error.message : 'Progress stream disconnected')
    })
    return () => controller.abort()
  }, [currentJob.data?.status, jobId, queryClient])

  const latestProgress = streamEvents.at(-1)?.progress ?? currentJob.data?.progress ?? 0
  const currentStatus = currentJob.data?.status ?? (start.isPending ? 'queued' : null)
  const estimate = useMemo(() => {
    const windowCount = Math.max(0, Math.floor(((form.bars ?? 0) - form.lookback - form.pred_len) / form.step) + 1)
    return { windowCount, seconds: Math.max(1, Math.ceil(windowCount * (form.forecaster_mode === 'stub' ? 0.02 : 0.5))) }
  }, [form])
  const formError = form.bars !== null && form.bars < form.lookback + form.pred_len
    ? 'Bars must be at least lookback + prediction length.'
    : null

  const updateNumber = (name: keyof ReplayJobRequest, value: number) => setForm((previous) => ({ ...previous, [name]: value }))
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setNotice('')
    if (formError) {
      setNotice(formError)
      return
    }
    if (!canRun) {
      setNotice('Replay is disabled because API health or signing configuration is not ready.')
      return
    }
    start.mutate(form)
  }

  const savePreset = () => {
    const name = presetName.trim()
    if (!name) return
    const next = [...presets.filter((item) => item.name !== name), { name, config: form }]
    setPresets(next)
    localStorage.setItem(PRESETS_KEY, JSON.stringify(next))
    setPresetName('')
    setNotice(`Preset “${name}” saved in this browser.`)
  }

  const loadPreset = () => {
    const preset = presets.find((item) => item.name === selectedPreset)
    if (preset) setForm(preset.config)
  }

  const reproduce = async (runId: string) => {
    setReproduceBusy(true)
    setNotice('')
    try {
      const record = await getRun(runId)
      const config = record.config as Partial<ReplayJobRequest>
      setForm({ ...initialForm, ...config })
      setNotice(`Loaded configuration from run ${runId.slice(0, 12)}. Review it, then start a new replay.`)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not load previous run configuration')
    } finally {
      setReproduceBusy(false)
    }
  }

  return (
    <div className="page">
      <div className="page-heading">
        <div><div className="eyebrow">WORKSPACE / DETERMINISTIC JOBS</div><h1>Run Control</h1><p>Configure and launch isolated historical replay jobs. No live data or venue orders.</p></div>
        <div className="run-safety"><span className="status-dot green" /> Submission requires healthy replay worker and signing configuration</div>
      </div>

      {health.data && !canRun && (
        <div className="notice notice-danger" role="alert"><AlertTriangle size={18} /><div><strong>Replay submission disabled</strong><span>{health.data.blockers.join(', ').replaceAll('_', ' ') || 'Required API services are not ready.'}</span></div></div>
      )}
      {health.isError && <div className="notice notice-danger" role="alert"><AlertTriangle size={18} /><div><strong>Health check failed</strong><span>Configuration and run controls are disabled until service health can be verified.</span></div></div>}
      {notice && <div className={`notice ${notice.includes('saved') || notice.includes('Loaded') ? 'notice-success' : 'notice-warning'}`} role="status">{notice}</div>}

      <div className="run-layout">
        <section className="panel run-form-panel">
          <div className="panel-heading"><div><h2>Replay configuration</h2><p>Values are validated again by the API before execution</p></div><span className="tag tag-blue">STUB FORECASTER</span></div>
          <form onSubmit={submit}>
            <div className="form-grid">
              <label className="field field-wide"><span>Historical CSV file</span><input name="data_file" value={form.data_file} required maxLength={240} onChange={(event) => setForm({ ...form, data_file: event.target.value })} /><small>Must be an existing CSV under the API's configured data directory.</small></label>
              <label className="field"><span>Symbol</span><select name="symbol" value={form.symbol} onChange={(event) => setForm({ ...form, symbol: event.target.value })}><option value="XAU/USD">XAU/USD</option><option value="EUR/USD">EUR/USD</option><option value="BTC/USDT">BTC/USDT</option></select></label>
              <NumberField label="Bars" name="bars" value={form.bars ?? 1000} min={2} max={2_000_000} onChange={updateNumber} />
              <NumberField label="Step" name="step" value={form.step} min={1} max={100_000} onChange={updateNumber} />
              <NumberField label="Lookback" name="lookback" value={form.lookback} min={1} max={100_000} onChange={updateNumber} />
              <NumberField label="Prediction length" name="pred_len" value={form.pred_len} min={1} max={10_000} onChange={updateNumber} />
              <NumberField label="Forecast paths" name="n_paths" value={form.n_paths} min={1} max={10_000} onChange={updateNumber} />
              <label className="field"><span>Device</span><select name="device" value={form.device} onChange={(event) => setForm({ ...form, device: event.target.value })}><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
              <NumberField label="Random seed" name="seed" value={form.seed} min={0} max={4_294_967_295} onChange={updateNumber} />
              <NumberField label="Spread (bps)" name="spread_bps" value={form.spread_bps} min={0} max={10_000} onChange={updateNumber} />
              <NumberField label="Commission / unit" name="commission_per_unit" value={form.commission_per_unit} min={0} max={1_000_000} onChange={updateNumber} />
              <label className="field"><span>Risk profile</span><select name="risk_profile" value={form.risk_profile} disabled><option value="default">Default (read-only)</option></select></label>
              <label className="field field-wide"><span>Forecaster mode</span><select name="forecaster_mode" value={form.forecaster_mode} onChange={(event) => setForm({ ...form, forecaster_mode: event.target.value as ReplayJobRequest['forecaster_mode'] })}><option value="stub">Stub forecaster — deterministic offline demo</option><option value="kronos">Kronos model — requires model runtime and assets</option></select></label>
            </div>

            {formError && <div className="inline-error" role="alert">{formError}</div>}
            <div className="estimate-row"><Clock3 size={15} /><span>Runtime estimate (heuristic): <strong>~{estimate.seconds}s</strong></span><span className="estimate-separator">·</span><span>{estimate.windowCount.toLocaleString()} forecast windows</span></div>

            <div className="form-actions">
              <button type="submit" className="button button-primary" disabled={!canRun || Boolean(formError) || start.isPending || health.isPending}><Play size={15} />{start.isPending ? 'Queueing…' : 'Start replay'}</button>
              <button type="button" className="button button-quiet" onClick={() => setForm(initialForm)}><RotateCcw size={15} /> Reset</button>
            </div>
          </form>

          <div className="preset-box">
            <div className="preset-title"><Save size={15} /> Presets <small>Stored in this browser only</small></div>
            <div className="preset-controls">
              <input aria-label="Preset name" placeholder="Name this configuration" value={presetName} onChange={(event) => setPresetName(event.target.value)} />
              <button type="button" className="button button-quiet" disabled={!presetName.trim()} onClick={savePreset}>Save</button>
              <select aria-label="Saved preset" value={selectedPreset} onChange={(event) => setSelectedPreset(event.target.value)}><option value="">Choose preset</option>{presets.map((preset) => <option value={preset.name} key={preset.name}>{preset.name}</option>)}</select>
              <button type="button" className="button button-quiet" disabled={!selectedPreset} onClick={loadPreset}>Load</button>
            </div>
          </div>
        </section>

        <aside className="run-side-column">
          <section className="panel active-job-panel">
            <div className="panel-heading"><div><h2>Job progress</h2><p>Authenticated server-sent events</p></div>{currentStatus && <span className={`tag ${currentStatus === 'completed' ? 'tag-green' : currentStatus === 'failed' ? 'tag-red' : 'tag-amber'}`}>{currentStatus}</span>}</div>
            {jobId ? (
              <>
                <div className="job-id-row"><code>{jobId}</code><button type="button" className="icon-button small" aria-label="Copy run ID" onClick={() => navigator.clipboard?.writeText(jobId)}><Copy size={14} /></button></div>
                <div className="progress-track" role="progressbar" aria-label="Replay progress" aria-valuenow={latestProgress} aria-valuemin={0} aria-valuemax={100}><div className="progress-fill" style={{ width: `${latestProgress}%` }} /></div>
                <div className="progress-meta"><strong>{latestProgress}%</strong><span>Updated {formatTimestamp(currentJob.data?.updated_at)}</span></div>
                {currentJob.data?.error_code && <div role="alert" className="inline-error">Replay failed: {currentJob.data.error_code}</div>}
                {streamError && <div className="stream-warning" role="status">{streamError} · status polling remains active</div>}
                <div className="job-events" aria-label="Replay event history">
                  {streamEvents.slice(-5).map((event) => <div className="event-line" key={event.sequence}><span className="event-time">{new Date(event.timestamp).toLocaleTimeString()}</span><span>{event.message}</span><span>{event.progress}%</span></div>)}
                  {!streamEvents.length && <div className="empty-state compact">Waiting for replay events…</div>}
                </div>
              </>
            ) : <div className="empty-state">Start a replay to view progress and events.</div>}
            <div className="job-controls">
              <button type="button" className="button button-quiet" disabled title="The replay API does not expose pause controls"><Pause size={14} /> Pause unavailable</button>
              <button type="button" className="button button-quiet" disabled title="The replay API does not expose cancellation controls"><Square size={13} /> Cancel unavailable</button>
            </div>
            <div className="panel-footnote">Pause and cancel are disabled because the API does not implement these operations.</div>
          </section>

          <section className="panel">
            <div className="panel-heading"><div><h2>Past runs</h2><p>Reproduce a prior configuration</p></div></div>
            {runs.isPending ? <div className="empty-state">Loading runs…</div> : runs.data?.runs.length ? (
              <div className="past-runs">
                {runs.data.runs.slice(0, 6).map((run) => (
                  <div className="past-run" key={run.run_id}>
                    <div><strong>{run.run_id.slice(0, 10)}</strong><small>{run.status} · seed {run.seed}</small></div>
                    <button type="button" className="text-button" disabled={reproduceBusy} onClick={() => void reproduce(run.run_id)} aria-label={`Reproduce run ${run.run_id}`}><Copy size={14} /> Reproduce</button>
                  </div>
                ))}
              </div>
            ) : <div className="empty-state">{runs.isError ? 'Run history unavailable.' : 'No persisted runs yet.'}</div>}
          </section>

          {currentJob.data?.status === 'completed' && <div className="notice notice-success"><Check size={17} /><span>Replay complete. Results are available in persisted run history.</span></div>}
        </aside>
      </div>
    </div>
  )
}

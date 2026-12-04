import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { lazy, Suspense, useEffect, useState } from 'react'
import { Activity, AlertTriangle, BarChart3, Bell, Bot, Command, FileSearch, FlaskConical, LayoutDashboard, LogOut, Moon, Play, Shield, Sun, X } from 'lucide-react'
import { AuthGate } from './components/AuthGate'
import { CommandCenter } from './components/CommandCenter'
import { RunControl } from './components/RunControl'
import { MarketForecast } from './components/MarketForecast'
import { AlertCenter, AuditExplorer } from './components/AuditExplorer'
import { RiskReconciliation } from './components/RiskReconciliation'
import { armKillSwitch, getHealth, getRuns, type KillSwitchResponse } from './api/client'
import { useConsoleStore } from './store'
import './App.css'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

const PerformanceAnalytics = lazy(() => import('./components/PerformanceAnalytics'))
const AgentPerformance = lazy(() => import('./components/AgentPerformance'))

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
})

type View = 'home' | 'runs' | 'market' | 'analytics' | 'agents' | 'risk' | 'audit' | 'alerts'

function ConsoleShell() {
  const { token, theme, setTheme, clearAuth, addAlert, alerts } = useConsoleStore()
  const queryClient = useQueryClient()
  const [view, setView] = useState<View>('home')
  const [killDialog, setKillDialog] = useState(false)
  const [killReason, setKillReason] = useState('operator emergency stop')
  const [killResult, setKillResult] = useState<KillSwitchResponse | null>(null)
  const health = useQuery({ queryKey: ['health'], queryFn: getHealth, enabled: Boolean(token), refetchInterval: 15_000 })
  const runs = useQuery({ queryKey: ['runs'], queryFn: getRuns, enabled: Boolean(token), refetchInterval: 10_000 })
  const killMutation = useMutation({
    mutationFn: () => armKillSwitch(killReason.trim()),
    onSuccess: async (result) => {
      setKillResult(result)
      addAlert('kill_switch', `Kill switch armed. Canceled ${result.canceled_order_ids.length} orders, flattened ${result.flattened_positions.length} positions. Audit event ${result.audit_event_id}.`, result.audit_event_id)
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['risk-limits'] }),
        queryClient.invalidateQueries({ queryKey: ['reconciliation'] }),
        queryClient.invalidateQueries({ queryKey: ['audit-events'] }),
      ])
    },
  })

  useEffect(() => {
    if (!token) return
    if (health.isError) addAlert('stale_data', 'Health endpoint unavailable; the current system state cannot be verified.', 'health-unavailable')
    if (health.data && health.data.live_data_status !== 'fresh') {
      addAlert('stale_data', `Live data is ${health.data.live_data_status.replaceAll('_', ' ')}; this console is PAPER/REPLAY only.`, `live-data-${health.data.live_data_status}`)
    }
    if (health.data && ['mismatch', 'halted', 'error'].includes(health.data.reconciliation_status)) {
      addAlert('reconciliation', `System health reports reconciliation ${health.data.reconciliation_status}.`, `health-reconciliation-${health.data.reconciliation_status}`)
    }
    if (health.data?.kill_switch_status === 'armed') addAlert('kill_switch', 'The persistent kill-switch latch is armed; new replay runs are blocked.', 'kill-switch-latched')
    if (runs.isError) addAlert('stale_data', 'Run history is unavailable; active and failed run status cannot be verified.', 'run-history-unavailable')
    runs.data?.runs.filter((run) => run.status === 'failed').forEach((run) => {
      addAlert('run_failure', `Replay run ${run.run_id} failed. Review its persisted result before retrying.`, `run-failed-${run.run_id}`)
    })
  }, [addAlert, health.data, health.isError, runs.data, runs.isError, token])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.altKey && event.key === '1') setView('home')
      if (event.altKey && event.key === '2') setView('runs')
      if (event.altKey && event.key === '3') setView('market')
      if (event.altKey && event.key === '4') setView('analytics')
      if (event.altKey && event.key === '5') setView('agents')
      if (event.altKey && event.key === '6') setView('risk')
      if (event.altKey && event.key === '7') setView('audit')
      if (event.altKey && event.key === '8') setView('alerts')
      if (event.altKey && event.key.toLowerCase() === 't') {
        setTheme(theme === 'dark' ? 'light' : 'dark')
      }
      if (event.key === 'Escape') setKillDialog(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [setTheme, theme])

  return (
    <div className="app-shell">
      <div className="paper-banner" role="status">
        <FlaskConical size={15} aria-hidden="true" />
        <span>PAPER MODE</span>
        <span className="banner-detail">Replay-only control plane · No live venue access</span>
      </div>
      <header className="topbar">
        <a className="brand" href="#home" aria-label="Kronos Operations home">
          <div className="brand-mark"><Activity size={20} /></div>
          <span>KRONOS <small>OPERATIONS</small></span>
        </a>
        <div className="topbar-actions">
          <span className="mode-pill"><span className="status-dot amber" /> REPLAY CONSOLE</span>
          <button
            type="button"
            className="button button-danger"
            onClick={() => { setKillResult(null); killMutation.reset(); setKillDialog(true) }}
            aria-label="Open emergency kill switch confirmation"
          >
            <AlertTriangle size={16} /> Kill switch {alerts.length > 0 && <span className="alert-count">{alerts.length}</span>}
          </button>
          <button
            type="button"
            className="icon-button"
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          >
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>
          {token && <button type="button" className="icon-button" aria-label="Sign out" onClick={clearAuth}><LogOut size={18} /></button>}
        </div>
      </header>

      <div className="workspace">
        {token && (
          <aside className="sidebar" aria-label="Main navigation">
            <div className="side-label">WORKSPACE</div>
            <button type="button" className={`nav-item ${view === 'home' ? 'selected' : ''}`} onClick={() => setView('home')}>
              <LayoutDashboard size={17} /> Command Center <kbd>Alt 1</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'runs' ? 'selected' : ''}`} onClick={() => setView('runs')}>
              <Play size={17} /> Run Control <kbd>Alt 2</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'market' ? 'selected' : ''}`} onClick={() => setView('market')}>
              <Activity size={17} /> Market &amp; Forecast <kbd>Alt 3</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'analytics' ? 'selected' : ''}`} onClick={() => setView('analytics')}>
              <BarChart3 size={17} /> Performance Analytics <kbd>Alt 4</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'agents' ? 'selected' : ''}`} onClick={() => setView('agents')}>
              <Bot size={17} /> Agent Performance <kbd>Alt 5</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'risk' ? 'selected' : ''}`} onClick={() => setView('risk')}>
              <Shield size={17} /> Risk &amp; Reconciliation <kbd>Alt 6</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'audit' ? 'selected' : ''}`} onClick={() => setView('audit')}>
              <FileSearch size={17} /> Audit Explorer <kbd>Alt 7</kbd>
            </button>
            <button type="button" className={`nav-item ${view === 'alerts' ? 'selected' : ''}`} onClick={() => setView('alerts')}>
              <Bell size={17} /> Alert Center <span className="nav-count">{alerts.length}</span><kbd>Alt 8</kbd>
            </button>
            <div className="sidebar-footer">
              <div className="side-label">SYSTEM</div>
              <div className="sidebar-status"><span className="status-dot green" /> Local console</div>
              <div className="sidebar-status muted"><Command size={13} /> Keyboard shortcuts: Alt+1–5, Alt+T</div>
            </div>
          </aside>
        )}

        <main className={`main-content ${token ? '' : 'main-content-auth'}`}>
          {!token ? (
            <AuthGate />
          ) : (
            <Suspense fallback={<div className="panel empty-state">Loading console view…</div>}>
              {view === 'home' ? (
                <CommandCenter onOpenRuns={() => setView('runs')} />
              ) : view === 'runs' ? (
                <RunControl />
              ) : view === 'market' ? (
                <MarketForecast />
              ) : view === 'analytics' ? (
                <PerformanceAnalytics />
              ) : view === 'agents' ? (
                <AgentPerformance />
              ) : view === 'risk' ? (
                <RiskReconciliation />
              ) : view === 'audit' ? (
                <AuditExplorer />
              ) : (
                <AlertCenter />
              )}
            </Suspense>
          )}
        </main>
      </div>

      {killDialog && (
        <div className="dialog-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setKillDialog(false)
        }}>
          <section className="dialog" role="dialog" aria-modal="true" aria-labelledby="kill-title">
            <button type="button" className="dialog-close icon-button" aria-label="Close dialog" onClick={() => setKillDialog(false)}><X size={18} /></button>
            <div className="dialog-icon"><AlertTriangle size={22} /></div>
            <h2 id="kill-title">Emergency kill switch</h2>
            <p>This arms the persistent PAPER/REPLAY kill latch and invokes the existing OMS cancel-and-flatten path for active replay instances. It cannot reach a live venue.</p>
            {!token && <div className="notice notice-warning">Authenticate before arming the kill switch.</div>}
            {!killResult && (
              <label className="field">Operator reason
                <input value={killReason} onChange={(event) => setKillReason(event.target.value)} minLength={3} maxLength={500} />
              </label>
            )}
            {killMutation.error && <div className="notice notice-danger" role="alert">{killMutation.error.message}</div>}
            {killResult && (
              <div className="notice notice-success" role="status">
                <div>
                  <strong>Kill switch armed</strong>
                  <span>Orders canceled: {killResult.canceled_order_ids.length ? killResult.canceled_order_ids.join(', ') : 'none reported'}</span>
                  <span>Positions flattened: {killResult.flattened_positions.length}</span>
                  <span>Audit event ID: <code>{killResult.audit_event_id}</code></span>
                  {killResult.errors.map((error) => <span key={error} className="risk-check-reason">{error}</span>)}
                </div>
              </div>
            )}
            <div className="dialog-actions">
              <button type="button" className="button button-quiet" onClick={() => setKillDialog(false)}>Cancel</button>
              {!killResult && <button type="button" className="button button-danger" disabled={!token || killReason.trim().length < 3 || killMutation.isPending} onClick={() => killMutation.mutate()}>
                {killMutation.isPending ? 'Arming…' : 'Confirm and arm'}
              </button>}
            </div>
          </section>
        </div>
      )}
    </div>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ConsoleShell />
    </QueryClientProvider>
  )
}

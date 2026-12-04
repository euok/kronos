import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { useConsoleStore } from '../store'

describe('console shell', () => {
  beforeEach(() => {
    useConsoleStore.getState().clearAuth()
    useConsoleStore.getState().alerts.forEach((alert) => useConsoleStore.getState().dismissAlert(alert.id))
    vi.restoreAllMocks()
  })
  afterEach(cleanup)

  it('keeps the paper-mode banner visible at the authentication gate', () => {
    render(<App />)
    expect(screen.getByText('PAPER MODE')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Operations console' })).toBeInTheDocument()
  })

  it('keeps the kill control visible and requires authentication before arming', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Open emergency kill switch confirmation' }))
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(screen.getByText('Authenticate before arming the kill switch.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Confirm and arm' })).toBeDisabled()
  })

  it('arms the authenticated paper kill switch and reports its audit event', async () => {
    useConsoleStore.getState().setAuth('a'.repeat(32), 'csrf-value')
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = input instanceof Request ? input.url : String(input)
      if (url.endsWith('/api/oms/kill-switch')) {
        expect(new Headers(init?.headers).get('X-CSRF-Token')).toBe('csrf-value')
        return new Response(JSON.stringify({
          armed: true, canceled_order_ids: ['order-1'], flattened_positions: [], active_oms_count: 1,
          audit_event_id: 'a'.repeat(64), errors: [], updated_at: new Date().toISOString(),
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }
      if (url.endsWith('/api/health')) {
        return new Response(JSON.stringify({
          status: 'degraded', mode: 'PAPER', paper_mode_banner: 'PAPER MODE', live_venue_access: false,
          services: [], live_data_status: 'not_configured', reconciliation_status: 'not_configured',
          kill_switch_status: 'not_configured', replay_ready: false, blockers: [], active_jobs: 0,
          last_updated: new Date().toISOString(),
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }
      return new Response(JSON.stringify({ runs: [] }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Open emergency kill switch confirmation' }))
    fireEvent.click(screen.getByRole('button', { name: 'Confirm and arm' }))
    expect(await screen.findByText(/Audit event ID:/)).toBeInTheDocument()
    expect(screen.getByText('a'.repeat(64))).toBeInTheDocument()
    expect(useConsoleStore.getState().alerts.some((alert) => alert.kind === 'kill_switch')).toBe(true)
  })

  it('stores the access token only after successful in-memory verification', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      authenticated: true,
      mode: 'PAPER',
      csrf_token: 'csrf-value',
    }), { status: 200, headers: { 'Content-Type': 'application/json' } }))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(screen.getByLabelText('Console access token'), { target: { value: 'x'.repeat(32) } })
    fireEvent.click(screen.getByRole('button', { name: 'Authenticate' }))
    await waitFor(() => expect(useConsoleStore.getState().token).toBe('x'.repeat(32)))
    expect(useConsoleStore.getState().csrfToken).toBe('csrf-value')
    expect(localStorage.getItem('token')).toBeNull()
    expect(localStorage.getItem('kronos-console-ui-state')).not.toContain('x'.repeat(32))
  })
})

describe('run control', () => {
  it('shows health-gated replay controls and explicitly disables unsupported cancel/pause', async () => {
    useConsoleStore.getState().setAuth('a'.repeat(32), 'csrf')
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = input instanceof Request ? input.url : String(input)
      if (url.endsWith('/api/health')) {
        return new Response(JSON.stringify({
          status: 'degraded', mode: 'PAPER', paper_mode_banner: 'PAPER MODE', live_venue_access: false,
          services: [
            { name: 'console_api', status: 'up', detail: 'api', last_updated: new Date().toISOString() },
            { name: 'replay_worker', status: 'up', detail: 'worker', last_updated: new Date().toISOString() },
          ],
          live_data_status: 'not_configured', reconciliation_status: 'not_configured', kill_switch_status: 'not_configured',
          replay_ready: true, blockers: ['live_market_data_not_configured'], active_jobs: 0, last_updated: new Date().toISOString(),
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }
      return new Response(JSON.stringify({ runs: [] }), { status: 200, headers: { 'Content-Type': 'application/json' } })
    })
    vi.stubGlobal('fetch', fetchMock)
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><App /></QueryClientProvider>)
    fireEvent.click(screen.getByRole('button', { name: 'Open Run Control' }))
    await waitFor(() => expect(screen.getByRole('button', { name: /Start replay/ })).toBeEnabled())
    expect(screen.getByRole('button', { name: /Pause unavailable/ })).toBeDisabled()
    expect(screen.getByRole('button', { name: /Cancel unavailable/ })).toBeDisabled()
    client.clear()
  })
})

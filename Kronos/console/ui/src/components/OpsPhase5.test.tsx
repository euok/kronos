import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuditExplorer } from './AuditExplorer'
import { RiskReconciliation } from './RiskReconciliation'
import { useConsoleStore } from '../store'

const api = vi.hoisted(() => ({
  getRiskLimits: vi.fn(),
  getReconciliation: vi.fn(),
  proposeRiskLimits: vi.fn(),
  confirmRiskLimits: vi.fn(),
  getAuditEvents: vi.fn(),
  verifyAuditChain: vi.fn(),
  formatTimestamp: vi.fn((value: string | null | undefined) => value ?? 'Not available'),
}))

vi.mock('../api/client', () => api)

const riskLimits = {
  limits: {
    min_risk_pct: 0.001,
    max_risk_pct: 0.01,
    daily_loss_limit_pct: 0.02,
    max_drawdown_pct: 0.1,
    max_open_positions: 8,
    max_orders_per_minute: 10,
    price_collar_pct: 0.02,
    max_var_pct_equity: 0.03,
    max_es_pct_equity: 0.04,
    var_confidence: 0.99,
    drawdown_tiers: [[0.05, 0.5], [0.1, 0]],
  },
  limits_digest: 'd'.repeat(64),
  updated_at: '2026-02-01T12:00:00Z',
  active_jobs: 0,
  kill_switch_armed: false,
  telemetry: {
    available: false,
    active: false,
    updated_at: null,
    equity: null,
    daily_pnl: null,
    peak_equity: null,
    drawdown_pct: null,
    drawdown_tier: null,
    portfolio_var: null,
    portfolio_es: null,
    exposure_units: {},
    orders_last_minute: null,
    blackout_active: null,
    not_instrumented: ['active OMS unavailable'],
  },
  telemetry_history: [],
}

const auditEvents = {
  events: [{
    sequence: 12,
    timestamp: '2026-02-01T12:00:00Z',
    run_id: 'paper-run',
    decision_id: 'decision-1',
    component: 'A6',
    event_type: 'risk_limits_confirmed',
    latency_ms: null,
    previous_hash: 'b'.repeat(64),
    event_hash: 'a'.repeat(64),
    payload: { reason: 'Reviewed paper exposure settings' },
    source_status: 'intact',
  }],
  total: 1,
  offset: 0,
  limit: 25,
  updated_at: '2026-02-01T12:00:00Z',
  source_issues: [],
}

function renderWithQuery(element: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{element}</QueryClientProvider>)
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('Phase 5 risk and audit controls', () => {
  it('requires a proposal and typed reason before confirming risk limit changes', async () => {
    api.getRiskLimits.mockResolvedValue(riskLimits)
    api.getReconciliation.mockResolvedValue({
      status: 'not_configured',
      available: false,
      reconciliation_halted: null,
      halt_reason: null,
      last_reconciliation_at: null,
      local_positions: [],
      broker_positions: [],
      local_orders: [],
      broker_orders: [],
      divergences: [],
      updated_at: '2026-02-01T12:00:00Z',
    })
    api.proposeRiskLimits.mockResolvedValue({
      proposal_id: 'p'.repeat(32),
      limits_digest: 'e'.repeat(64),
      expires_at: '2026-02-01T12:05:00Z',
      status: 'proposed',
    })
    api.confirmRiskLimits.mockResolvedValue({
      limits: riskLimits.limits,
      limits_digest: 'e'.repeat(64),
      updated_at: '2026-02-01T12:01:00Z',
      audit_event_id: 'f'.repeat(64),
      status: 'confirmed',
    })
    renderWithQuery(<RiskReconciliation />)

    expect(await screen.findByText('max open positions')).toBeInTheDocument()
    expect(screen.getByText(/Not instrumented while no replay OMS is active/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Propose limit change' }))
    fireEvent.change(screen.getByLabelText('New max open positions'), { target: { value: '9' } })
    fireEvent.click(screen.getByRole('button', { name: 'Submit proposal' }))
    await screen.findByText(/Proposal p{10}/)
    const confirmButton = screen.getByRole('button', { name: 'Confirm change' })
    expect(confirmButton).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Reason for this risk-limit change'), {
      target: { value: 'Reviewed paper exposure settings with the risk owner' },
    })
    fireEvent.click(confirmButton)
    await waitFor(() => expect(api.confirmRiskLimits).toHaveBeenCalledWith(
      'p'.repeat(32),
      'Reviewed paper exposure settings with the risk owner',
    ))
    expect(useConsoleStore.getState().alerts.some((alert) => alert.kind === 'audit')).toBe(true)
  })

  it('searches and paginates audit events and reports a broken chain', async () => {
    api.getAuditEvents.mockResolvedValue(auditEvents)
    api.verifyAuditChain.mockResolvedValue({
      verified: false,
      files: [{ run_id: 'paper-run', available: true, verified: false, first_broken_line: 12, error: 'invalid hash' }],
      updated_at: '2026-02-01T12:01:00Z',
    })
    renderWithQuery(<AuditExplorer />)

    await waitFor(() => expect(screen.queryAllByText(/risk_limits_confirmed/).length).toBeGreaterThan(0))
    expect(screen.getByText('aaaaaaaaaaaaaa…')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Search event/payload'), { target: { value: 'limits' } })
    await waitFor(() => expect(api.getAuditEvents).toHaveBeenCalledWith(expect.objectContaining({ q: 'limits', offset: 0 })))
    fireEvent.click(screen.getByRole('button', { name: 'Verify chain' }))
    expect(await screen.findByText('Audit verification failed')).toBeInTheDocument()
    expect(screen.getByText(/paper-run: broken at line 12/)).toBeInTheDocument()
  })
})

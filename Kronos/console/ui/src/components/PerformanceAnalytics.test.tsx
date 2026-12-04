import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type {
  AgentPerformanceResponse,
  RunAnalyticsResponse,
  RunSummary,
} from '../api/client'
import { AgentPerformance } from './AgentPerformance'
import { PerformanceAnalytics } from './PerformanceAnalytics'

const api = vi.hoisted(() => ({
  getRuns: vi.fn(),
  getRunAnalytics: vi.fn(),
  getRunAgents: vi.fn(),
  compareRuns: vi.fn(),
  getSeedSweep: vi.fn(),
  formatTimestamp: vi.fn((value: string | null | undefined) => value ?? 'Not available'),
}))

vi.mock('../api/client', () => api)

const run: RunSummary = {
  run_id: 'a'.repeat(32),
  status: 'completed',
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-02T00:00:00Z',
  config_digest: 'digest',
  model_revision: 'stub-v1',
  tokenizer_revision: 'stub-tokenizer-v1',
  code_git_commit: 'commit',
  seed: 7,
  artifacts_available: true,
}

const analytics = {
  run_id: run.run_id,
  updated_at: run.updated_at,
  metrics: {
    total_return: 0.1,
    annualized_return: null,
    volatility: 0.2,
    sharpe_ratio: 1.5,
    sortino_ratio: 2,
    max_drawdown: -0.05,
    win_rate: 0.6,
    profit_factor: 1.4,
    expectancy: 2,
    turnover: 1.2,
    total_pnl: 20,
    trade_count: 2,
  },
  equity_curve: [{ timestamp: run.updated_at, value: 1020 }],
  drawdown_curve: [{ timestamp: run.updated_at, value: -0.05 }],
  return_histogram: [{ lower: -0.1, upper: 0.1, count: 2 }],
  rolling_sharpe: [],
  rolling_sortino: [],
  monthly_returns: [{ year: 2026, month: 1, return_fraction: 0.1 }],
  attribution: [{
    category: 'taken',
    decision_count: 1,
    trade_count: 1,
    realized_pnl: 20,
    win_rate: 1,
    counterfactual_win_rate: null,
  }, {
    category: 'vetoed',
    decision_count: 1,
    trade_count: 0,
    realized_pnl: null,
    win_rate: null,
    counterfactual_win_rate: null,
  }],
  costs: {
    spread_usd: null,
    commission_usd: 1,
    slippage_usd: 2,
    delay_cost_usd: null,
    opportunity_cost_usd: null,
    total_is_usd: 3,
    not_instrumented: ['spread-only cost'],
  },
  total_trades: 2,
  matching_trades: 1,
  offset: 0,
  limit: 50,
  trades: [{
    decision_id: 'd1',
    symbol: 'XAU/USD',
    side: 'long',
    units: 1,
    pnl: 20,
    return_fraction: 0.02,
    exit_timestamp: run.updated_at,
    exit_reason: 'target',
    commission_usd: 1,
    slippage_usd: 2,
  }],
} as RunAnalyticsResponse

const agentPerformance = {
  run_id: run.run_id,
  updated_at: run.updated_at,
  audit_chain_status: 'intact',
  audit_event_count: 4,
  audit_first_broken_line: null,
  agents: [{
    agent: 'Forecaster',
    call_count: null,
    error_count: null,
    timeout_count: null,
    latency: { sample_count: 2, p50_ms: 2, p95_ms: 3, p99_ms: 3 },
    metrics: {
      directional_hit_rate: 0.75,
      conformal_coverage: null,
      path_dispersion: { mean: 0.02, count: 3 },
    },
    not_instrumented: ['agent call counts', 'seed sensitivity without matched seed runs'],
  }],
} as unknown as AgentPerformanceResponse

function renderWithQuery(element: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{element}</QueryClientProvider>)
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('performance analytics screens', () => {
  it('shows persisted metrics, missing cost instrumentation, and filterable trade rows', async () => {
    api.getRuns.mockResolvedValue({ runs: [run] })
    api.getRunAnalytics.mockResolvedValue(analytics)
    renderWithQuery(<PerformanceAnalytics />)

    expect(await screen.findByText('1.5')).toBeInTheDocument()
    expect(screen.getAllByText('Not instrumented').length).toBeGreaterThan(0)
    expect(screen.getByText('XAU/USD')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Monthly return heatmap' })).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Filter trade side'), { target: { value: 'long' } })
    await waitFor(() => expect(api.getRunAnalytics).toHaveBeenLastCalledWith(
      run.run_id,
      expect.objectContaining({ side: 'long', offset: 0, limit: 50 }),
    ))
  })

  it('shows audit-backed latency and labels absent agent counters as not instrumented', async () => {
    api.getRuns.mockResolvedValue({ runs: [run] })
    api.getRunAgents.mockResolvedValue(agentPerformance)
    renderWithQuery(<AgentPerformance />)

    expect(await screen.findByText('Audit chain: intact')).toBeInTheDocument()
    expect(screen.getByText('p50 / p95 / p99')).toBeInTheDocument()
    expect(screen.getByText('agent call counts')).toBeInTheDocument()
    expect(screen.getAllByText('Not instrumented').length).toBeGreaterThan(0)
    expect(screen.getByText('Directional Hit Rate')).toBeInTheDocument()
  })
})

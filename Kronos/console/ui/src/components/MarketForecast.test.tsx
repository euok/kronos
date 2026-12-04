import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { DecisionTrace, RunBar, RunSummary } from '../api/client'
import { DecisionInspector } from './DecisionInspector'
import { MarketForecast } from './MarketForecast'

const api = vi.hoisted(() => ({
  getRuns: vi.fn(),
  getRunBars: vi.fn(),
  getRunDecisions: vi.fn(),
  formatTimestamp: vi.fn((value: string) => value),
}))

vi.mock('../api/client', () => api)
vi.mock('lightweight-charts', () => ({
  ColorType: { Solid: 'solid' },
  LineStyle: { Solid: 0, Dashed: 2 },
  createChart: () => {
    const candleSeries = {
      setData: vi.fn(),
      setMarkers: vi.fn(),
      createPriceLine: vi.fn(() => ({})),
      removePriceLine: vi.fn(),
    }
    return {
      addCandlestickSeries: () => candleSeries,
      addLineSeries: () => ({ setData: vi.fn() }),
      removeSeries: vi.fn(),
      subscribeClick: vi.fn(),
      unsubscribeClick: vi.fn(),
      timeScale: () => ({ fitContent: vi.fn() }),
      remove: vi.fn(),
    }
  },
}))

const run: RunSummary = {
  run_id: 'a'.repeat(32),
  status: 'completed',
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:01:00Z',
  config_digest: 'digest',
  model_revision: 'stub-v1',
  tokenizer_revision: 'stub-tokenizer-v1',
  code_git_commit: 'commit',
  seed: 7,
  artifacts_available: true,
}

const bar: RunBar = {
  index: 8,
  timestamp: '2026-01-01T00:00:00Z',
  open: 100,
  high: 102,
  low: 99,
  close: 101,
  volume: 1000,
  regime_label: 'CALM',
  permutation_entropy: 0.3,
  efficiency_ratio: 0.8,
  blackout_active: false,
  stop_loss: 98,
  take_profit: 105,
  markers: [{ kind: 'entry', decision_id: 'd1', side: 'long', price: 100 }],
}

const decision: DecisionTrace = {
  decision_id: 'd1',
  symbol: 'XAU/USD',
  timestamp: bar.timestamp,
  bar_index: bar.index,
  outcome: 'rejected',
  rejection_stage: 'risk_gate',
  rejection_reasons: ['maximum_drawdown_exceeded'],
  forecaster: {
    calibration_observation_count: 0,
    uncertainty: { terminal_return_std: 0.01 },
    bands: [{
      horizon: 1,
      timestamp: '2026-01-01T00:05:00Z',
      q10_price: 99,
      q50_price: 101,
      q90_price: 103,
      conformal_lower_price: null,
      conformal_upper_price: null,
    }],
  },
  macro: {
    event_type: 'None',
    expected_impact: 0,
    confidence: 1,
    blackout_active: false,
    scheduled_at: null,
    blackout_start: null,
    blackout_end: null,
    regime_label: 'CALM',
    regime_permission_multiplier: 1,
    permutation_entropy: 0.3,
    candidate_regime_label: 'CALM',
  },
  trigger: {
    approved: true,
    setup_identified: true,
    setup: null,
    rejection_reasons: [],
    kronos_edge: 1,
    round_trip_cost: 0.1,
    net_alpha: 1,
    net_edge_threshold: 0,
    macro_adjusted_confidence: 0.8,
    sigma_alpha: 0.01,
    normalized_entropy: 0.3,
    permutation_entropy: 0.3,
    efficiency_ratio: 0.8,
    regime_label: 'CALM',
  },
  risk_gate: {
    evaluated: true,
    approved: false,
    mode: 'REDUCE_ONLY',
    checks: [{ name: 'maximum_drawdown', status: 'FAIL', measured: 0.2, limit: 0.15, reason: 'maximum_drawdown_exceeded' }],
  },
  approval: { present: false, signature_verified: null },
  execution: { state: 'not_submitted', fill: null },
  exit: { state: 'not_evaluated', orders: [] },
}

function renderMarket() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={queryClient}>
      <MarketForecast />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('market forecast and decision inspection', () => {
  it('renders replay bars and opens the ordered decision trace for a selected bar', async () => {
    api.getRuns.mockResolvedValue({ runs: [run] })
    api.getRunBars.mockResolvedValue({
      run_id: run.run_id,
      status: 'completed',
      available: true,
      updated_at: run.updated_at,
      total: 1,
      offset: 0,
      limit: 500,
      bars: [bar],
    })
    api.getRunDecisions.mockResolvedValue({
      run_id: run.run_id,
      status: 'completed',
      available: true,
      updated_at: run.updated_at,
      total: 1,
      offset: 0,
      limit: 1,
      decisions: [decision],
    })
    renderMarket()

    expect(await screen.findByTestId('market-chart')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Select bar timestamp'), { target: { value: '8' } })
    expect(await screen.findByRole('heading', { name: 'Decision Inspector' })).toBeInTheDocument()
    expect(await screen.findByRole('alert')).toHaveTextContent('maximum_drawdown_exceeded')
    expect(screen.getByText('1 · Forecaster')).toBeInTheDocument()
    expect(screen.getByText('2 · Macro / Regime')).toBeInTheDocument()
    expect(screen.getByText('3 · Trigger')).toBeInTheDocument()
    expect(screen.getByText('4 · Risk Gate')).toBeInTheDocument()
    expect(screen.getByText('5 · Approval & Execution (OMS)')).toBeInTheDocument()
    expect(screen.getByText('FAIL')).toBeInTheDocument()
    await waitFor(() => expect(api.getRunDecisions).toHaveBeenCalledWith(run.run_id, 8))
  })

  it('shows explicit not-instrumented and empty states without inventing values', () => {
    render(
      <DecisionInspector
        decision={undefined}
        selectedTimestamp="2026-01-01T00:00:00Z"
      />,
    )
    expect(screen.getByText('No decision trace is available for this bar.')).toBeInTheDocument()
  })

  it('shows unavailable active-run artifacts as pending rather than live data', async () => {
    api.getRuns.mockResolvedValue({ runs: [{ ...run, status: 'running', artifacts_available: false }] })
    api.getRunBars.mockResolvedValue({
      run_id: run.run_id,
      status: 'running',
      available: false,
      updated_at: run.updated_at,
      total: 0,
      offset: 0,
      limit: 500,
      bars: [],
    })
    renderMarket()
    expect(await screen.findByText(/inspection artifacts become available when replay completes/)).toBeInTheDocument()
  })
})

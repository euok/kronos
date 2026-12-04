import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  compareRuns,
  formatTimestamp,
  getRunAnalytics,
  getRuns,
  getSeedSweep,
} from '../api/client'
import type {
  AnalyticsFilters,
  RunSummary,
} from '../api/client'

const EMPTY_RUNS: RunSummary[] = []
const COLORS = ['#66a8ff', '#45d6a0', '#f2b85c', '#b28be8', '#ff6e78']
const METRICS = [
  ['Total return', 'total_return', true],
  ['Annualized return', 'annualized_return', true],
  ['Annualized volatility', 'volatility', true],
  ['Sharpe ratio', 'sharpe_ratio', false],
  ['Sortino ratio', 'sortino_ratio', false],
  ['Maximum drawdown', 'max_drawdown', true],
  ['Win rate', 'win_rate', true],
  ['Profit factor', 'profit_factor', false],
  ['Expectancy', 'expectancy', false],
  ['Turnover', 'turnover', false],
  ['Total P&L', 'total_pnl', false],
  ['Trades', 'trade_count', false],
] as const

function formatNumber(value: number | null | undefined, percent = false): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'Not instrumented'
  if (percent) return `${(value * 100).toFixed(2)}%`
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 })
}

function csvCell(value: string | number | null | undefined): string {
  const text = value === null || value === undefined ? '' : String(value)
  return `"${text.replaceAll('"', '""')}"`
}

export function PerformanceAnalytics() {
  const [runId, setRunId] = useState('')
  const [side, setSide] = useState<'all' | 'long' | 'short'>('all')
  const [winnerFilter, setWinnerFilter] = useState<'all' | 'winning' | 'losing'>('all')
  const [symbol, setSymbol] = useState('')
  const [offset, setOffset] = useState(0)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [compareIds, setCompareIds] = useState<string[]>([])
  const [seedIds, setSeedIds] = useState<string[]>([])

  const runsQuery = useQuery({ queryKey: ['runs'], queryFn: getRuns })
  const runs = runsQuery.data?.runs ?? EMPTY_RUNS
  const completedRuns = runs.filter((run) => run.status === 'completed')
  const selectedRunId = runId || completedRuns[0]?.run_id || ''
  const filters: AnalyticsFilters = {
    ...(side === 'all' ? {} : { side }),
    ...(winnerFilter === 'all' ? {} : { winning: winnerFilter === 'winning' }),
    ...(symbol.trim() ? { symbol: symbol.trim() } : {}),
    offset,
    limit: 50,
  }
  const analyticsQuery = useQuery({
    queryKey: ['run-analytics', selectedRunId, filters],
    queryFn: () => getRunAnalytics(selectedRunId, filters),
    enabled: Boolean(selectedRunId),
  })
  const analytics = analyticsQuery.data
  const comparisonQuery = useQuery({
    queryKey: ['run-comparison', compareIds],
    queryFn: () => compareRuns(compareIds),
    enabled: compareIds.length >= 2,
  })
  const seedQuery = useQuery({
    queryKey: ['run-seed-sweep', seedIds],
    queryFn: () => getSeedSweep(seedIds),
    enabled: seedIds.length >= 2,
  })

  const comparisonCurve = useMemo(() => {
    const values = new Map<string, Record<string, string | number>>()
    for (const run of comparisonQuery.data?.runs ?? []) {
      run.equity_curve.forEach((point) => {
        const row = values.get(point.timestamp) ?? { timestamp: point.timestamp }
        row[run.run_id.slice(0, 8)] = point.value
        values.set(point.timestamp, row)
      })
    }
    return [...values.values()].sort((left, right) =>
      String(left.timestamp).localeCompare(String(right.timestamp)),
    )
  }, [comparisonQuery.data])

  const changeRun = (nextRunId: string) => {
    setRunId(nextRunId)
    setOffset(0)
  }
  const toggleSelected = (id: string) => {
    setSelectedIds((current) => current.includes(id)
      ? current.filter((value) => value !== id)
      : [...current, id])
  }
  const exportCsv = () => {
    if (!analytics) return
    const rows = [
      ['decision_id', 'symbol', 'side', 'units', 'pnl', 'return_fraction', 'exit_timestamp', 'exit_reason'],
      ...analytics.trades.map((trade) => [
        trade.decision_id,
        trade.symbol,
        trade.side,
        trade.units,
        trade.pnl,
        trade.return_fraction,
        trade.exit_timestamp,
        trade.exit_reason,
      ]),
    ]
    const content = rows.map((row) => row.map(csvCell).join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob([content], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `kronos-trades-${selectedRunId.slice(0, 8)}.csv`
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 0)
  }

  return (
    <div className="page analytics-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">REPLAY PERFORMANCE</div>
          <h1>Performance Analytics</h1>
          <p>Metrics are calculated from completed, persisted replay artifacts. Missing inputs remain unavailable.</p>
        </div>
        <label className="run-select">
          <span>Completed run</span>
          <select aria-label="Select analytics run" value={selectedRunId} onChange={(event) => changeRun(event.target.value)}>
            <option value="">Select a completed run</option>
            {completedRuns.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id.slice(0, 12)} · seed {run.seed}</option>)}
          </select>
        </label>
      </div>

      {runsQuery.isLoading && <div className="panel empty-state">Loading runs…</div>}
      {runsQuery.isError && <div className="notice notice-danger" role="alert">Could not load runs: {runsQuery.error.message}</div>}
      {!runsQuery.isLoading && !runsQuery.isError && completedRuns.length === 0 && (
        <div className="panel empty-state">No completed replay results are available yet.</div>
      )}
      {analyticsQuery.isLoading && <div className="panel empty-state">Loading persisted replay analytics…</div>}
      {analyticsQuery.isError && <div className="notice notice-danger" role="alert">Analytics unavailable: {analyticsQuery.error.message}</div>}
      {analytics && (
        <>
          <div className="market-meta">
            <span className="tag tag-blue">Completed replay</span>
            <span>{analytics.total_trades} persisted trades</span>
            <span>Last updated {formatTimestamp(analytics.updated_at)}</span>
          </div>
          <section className="metric-grid analytics-metrics" aria-label="Performance metrics">
            {METRICS.map(([label, key, percent]) => (
              <article className="metric-card" key={key}>
                <div className="metric-label">{label}</div>
                <div className={`metric-value ${analytics.metrics[key] === null ? 'subdued' : ''}`}>
                  {formatNumber(analytics.metrics[key], percent)}
                </div>
              </article>
            ))}
          </section>

          <div className="analytics-grid">
            <section className="panel analytics-chart">
              <div className="panel-heading"><div><h2>Equity curve</h2><p>Recorded trade-exit equity points · updated {formatTimestamp(analytics.updated_at)}</p></div></div>
              {analytics.equity_curve.length > 0 ? (
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={analytics.equity_curve}>
                    <CartesianGrid stroke="#253242" strokeDasharray="3 3" />
                    <XAxis dataKey="timestamp" tickFormatter={(value: string) => new Date(value).toLocaleDateString()} minTickGap={30} />
                    <YAxis domain={['auto', 'auto']} />
                    <Tooltip labelFormatter={(value) => formatTimestamp(String(value))} />
                    <Line type="monotone" dataKey="value" name="Equity" stroke="#66a8ff" dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : <div className="empty-state">Equity curve is not instrumented for this result.</div>}
            </section>
            <section className="panel analytics-chart">
              <div className="panel-heading"><div><h2>Drawdown</h2><p>Peak-to-trough fraction · updated {formatTimestamp(analytics.updated_at)}</p></div></div>
              {analytics.drawdown_curve.length > 0 ? (
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={analytics.drawdown_curve}>
                    <CartesianGrid stroke="#253242" strokeDasharray="3 3" />
                    <XAxis dataKey="timestamp" tickFormatter={(value: string) => new Date(value).toLocaleDateString()} minTickGap={30} />
                    <YAxis tickFormatter={(value: number) => `${(value * 100).toFixed(0)}%`} />
                    <Tooltip labelFormatter={(value) => formatTimestamp(String(value))} />
                    <Line type="monotone" dataKey="value" name="Drawdown" stroke="#ff6e78" dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : <div className="empty-state">Drawdown series is not instrumented.</div>}
            </section>
            <section className="panel analytics-chart">
              <div className="panel-heading"><div><h2>Return distribution</h2><p>Trade returns · {analytics.return_histogram.reduce((count, item) => count + item.count, 0)} observations</p></div></div>
              {analytics.return_histogram.length > 0 ? (
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={analytics.return_histogram}>
                    <CartesianGrid stroke="#253242" strokeDasharray="3 3" />
                    <XAxis dataKey="lower" tickFormatter={(value: number) => `${(value * 100).toFixed(1)}%`} />
                    <YAxis allowDecimals={false} />
                    <Tooltip labelFormatter={(value) => `Return from ${(Number(value) * 100).toFixed(2)}%`} />
                    <Bar dataKey="count" name="Trades" fill="#66a8ff" />
                  </BarChart>
                </ResponsiveContainer>
              ) : <div className="empty-state">No finite trade returns were persisted.</div>}
            </section>
            <section className="panel analytics-chart">
              <div className="panel-heading"><div><h2>Rolling risk-adjusted return</h2><p>Rolling trade-window ratios</p></div></div>
              {analytics.rolling_sharpe.length > 0 || analytics.rolling_sortino.length > 0 ? (
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart data={analytics.rolling_sharpe.map((point, index) => ({
                    timestamp: point.timestamp,
                    sharpe: point.value,
                    sortino: analytics.rolling_sortino[index]?.value,
                  }))}>
                    <CartesianGrid stroke="#253242" strokeDasharray="3 3" />
                    <XAxis dataKey="timestamp" tickFormatter={(value: string) => new Date(value).toLocaleDateString()} minTickGap={30} />
                    <YAxis />
                    <Tooltip labelFormatter={(value) => formatTimestamp(String(value))} />
                    <Legend />
                    <Line type="monotone" dataKey="sharpe" stroke="#66a8ff" dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="sortino" stroke="#45d6a0" dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : <div className="empty-state">At least two valid rolling observations are required.</div>}
            </section>
          </div>

          <section className="panel">
            <div className="panel-heading"><div><h2>Monthly return heatmap</h2><p>Compounded trade returns by exit month</p></div></div>
            {analytics.monthly_returns.length > 0 ? (
              <div className="monthly-heatmap" role="table" aria-label="Monthly return heatmap">
                {Array.from(new Set(analytics.monthly_returns.map((item) => item.year))).map((year) => (
                  <div className="heatmap-row" role="row" key={year}>
                    <strong>{year}</strong>
                    {Array.from({ length: 12 }, (_, index) => {
                      const month = index + 1
                      const item = analytics.monthly_returns.find((entry) => entry.year === year && entry.month === month)
                      const intensity = item ? Math.min(0.75, 0.18 + Math.abs(item.return_fraction) * 2) : 0
                      const background = item
                        ? item.return_fraction >= 0
                          ? `color-mix(in srgb, var(--green) ${Math.round(intensity * 100)}%, var(--surface-raised))`
                          : `color-mix(in srgb, var(--red) ${Math.round(intensity * 100)}%, var(--surface-raised))`
                        : 'var(--surface-raised)'
                      return <div key={month} className="heatmap-cell" role="cell" title={item ? `${year}-${String(month).padStart(2, '0')}: ${formatNumber(item.return_fraction, true)}` : `${year}-${String(month).padStart(2, '0')}: Not instrumented`} style={{ background }}><span>{new Date(2000, month - 1).toLocaleString(undefined, { month: 'short' })}</span><strong>{item ? formatNumber(item.return_fraction, true) : '—'}</strong></div>
                    })}
                  </div>
                ))}
              </div>
            ) : <div className="empty-state compact">Monthly returns not available.</div>}
          </section>

          <div className="analytics-grid">
            <section className="panel">
              <div className="panel-heading"><div><h2>Decision attribution</h2><p>Counterfactual outcomes are never inferred.</p></div></div>
              <div className="analytics-table-wrap"><table className="analytics-table">
                <thead><tr><th>Decision class</th><th>Decisions</th><th>Trades</th><th>Realized P&amp;L</th><th>Counterfactual win rate</th></tr></thead>
                <tbody>{analytics.attribution.map((item) => <tr key={item.category}><td>{item.category}</td><td>{item.decision_count}</td><td>{item.trade_count}</td><td>{formatNumber(item.realized_pnl)}</td><td>{formatNumber(item.counterfactual_win_rate, true)}</td></tr>)}</tbody>
              </table></div>
            </section>
            <section className="panel">
              <div className="panel-heading"><div><h2>Implementation Shortfall costs</h2><p>Not all cost categories are instrumented</p></div></div>
              <div className="analytics-cost-grid">
                {([
                  ['Spread', analytics.costs.spread_usd],
                  ['Commission / fees', analytics.costs.commission_usd],
                  ['Execution slippage', analytics.costs.slippage_usd],
                  ['Delay', analytics.costs.delay_cost_usd],
                  ['Opportunity', analytics.costs.opportunity_cost_usd],
                  ['Total IS', analytics.costs.total_is_usd],
                ] as const).map(([label, value]) => <div key={label}><span>{label}</span><strong>{formatNumber(value)}</strong></div>)}
              </div>
              {analytics.costs.not_instrumented.length > 0 && <p className="panel-footnote">Not instrumented: {analytics.costs.not_instrumented.join(', ')}</p>}
            </section>
          </div>

          <section className="panel">
            <div className="panel-heading">
              <div><h2>Trade list</h2><p>Filtered {analytics.matching_trades} of {analytics.total_trades} trades · last updated {formatTimestamp(analytics.updated_at)}</p></div>
              <button type="button" className="button button-quiet" onClick={exportCsv} disabled={analytics.trades.length === 0}>Export page CSV</button>
            </div>
            <div className="analytics-filters">
              <label className="run-select"><span>Side</span><select aria-label="Filter trade side" value={side} onChange={(event) => { setSide(event.target.value as typeof side); setOffset(0) }}><option value="all">All</option><option value="long">Long</option><option value="short">Short</option></select></label>
              <label className="run-select"><span>Outcome</span><select aria-label="Filter trade outcome" value={winnerFilter} onChange={(event) => { setWinnerFilter(event.target.value as typeof winnerFilter); setOffset(0) }}><option value="all">All</option><option value="winning">Winning</option><option value="losing">Losing</option></select></label>
              <label className="run-select"><span>Symbol</span><input aria-label="Filter trade symbol" value={symbol} onChange={(event) => { setSymbol(event.target.value); setOffset(0) }} placeholder="Any symbol" /></label>
            </div>
            {analytics.trades.length > 0 ? (
              <div className="analytics-table-wrap"><table className="analytics-table">
                <thead><tr><th>Exit time</th><th>Symbol</th><th>Side</th><th>Units</th><th>P&amp;L</th><th>Return</th><th>Exit reason</th></tr></thead>
                <tbody>{analytics.trades.map((trade) => <tr key={trade.decision_id}><td>{formatTimestamp(trade.exit_timestamp)}</td><td>{trade.symbol}</td><td>{trade.side}</td><td>{formatNumber(trade.units)}</td><td>{formatNumber(trade.pnl)}</td><td>{formatNumber(trade.return_fraction, true)}</td><td>{trade.exit_reason ?? 'Not instrumented'}</td></tr>)}</tbody>
              </table></div>
            ) : <div className="empty-state compact">No trades match the selected filters.</div>}
            <div className="analytics-pagination">
              <span>Page {Math.floor(offset / filters.limit!) + 1}</span>
              <div className="chart-paging">
                <button className="button button-quiet" type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button>
                <button className="button button-quiet" type="button" disabled={offset + analytics.trades.length >= analytics.matching_trades} onClick={() => setOffset(offset + 50)}>Next</button>
              </div>
            </div>
          </section>
        </>
      )}

      <section className="panel">
        <div className="panel-heading"><div><h2>Run comparison &amp; seed sweep</h2><p>Select completed runs. Seed sweeps require matching configurations except for seed.</p></div></div>
        {completedRuns.length === 0 ? <div className="empty-state compact">No completed runs to compare.</div> : (
          <>
            <div className="run-choice-list">
              {completedRuns.map((run) => (
                <label key={run.run_id}><input type="checkbox" checked={selectedIds.includes(run.run_id)} onChange={() => toggleSelected(run.run_id)} /> <span>{run.run_id.slice(0, 12)} · seed {run.seed}</span></label>
              ))}
            </div>
            <div className="form-actions">
              <button className="button button-primary" type="button" disabled={selectedIds.length < 2 || selectedIds.length > 5} onClick={() => setCompareIds([...selectedIds])}>Compare selected (2–5)</button>
              <button className="button button-quiet" type="button" disabled={selectedIds.length < 2} onClick={() => setSeedIds([...selectedIds])}>Calculate seed sweep</button>
            </div>
            {comparisonQuery.isError && <div className="notice notice-danger" role="alert">{comparisonQuery.error.message}</div>}
            {comparisonQuery.data && (
              <div className="analytics-grid compare-results">
                <div className="analytics-chart">
                  <h3>Equity overlays</h3>
                  {comparisonCurve.length > 0 ? <ResponsiveContainer width="100%" height={260}><LineChart data={comparisonCurve}><CartesianGrid stroke="#253242" strokeDasharray="3 3" /><XAxis dataKey="timestamp" tickFormatter={(value: string) => new Date(value).toLocaleDateString()} minTickGap={30} /><YAxis /><Tooltip /><Legend />{comparisonQuery.data.runs.map((run, index) => <Line key={run.run_id} type="monotone" dataKey={run.run_id.slice(0, 8)} stroke={COLORS[index % COLORS.length]} dot={false} isAnimationActive={false} />)}</LineChart></ResponsiveContainer> : <div className="empty-state">No equity points available for comparison.</div>}
                </div>
                <div className="analytics-table-wrap"><h3>Configuration differences</h3><table className="analytics-table"><thead><tr><th>Setting</th>{comparisonQuery.data.runs.map((run) => <th key={run.run_id}>{run.run_id.slice(0, 8)}</th>)}</tr></thead><tbody>{Object.entries(comparisonQuery.data.configuration_differences).map(([key, values]) => <tr key={key}><td>{key}</td>{values.map((value, index) => <td key={`${key}-${index}`}>{String(value ?? 'Not set')}</td>)}</tr>)}</tbody></table></div>
                <div className="analytics-table-wrap"><h3>Metric comparison</h3><table className="analytics-table"><thead><tr><th>Run</th><th>Return</th><th>Sharpe</th><th>Max DD</th><th>Win rate</th></tr></thead><tbody>{comparisonQuery.data.runs.map((run) => <tr key={run.run_id}><td>{run.run_id.slice(0, 8)}</td><td>{formatNumber(run.metrics.total_return, true)}</td><td>{formatNumber(run.metrics.sharpe_ratio)}</td><td>{formatNumber(run.metrics.max_drawdown, true)}</td><td>{formatNumber(run.metrics.win_rate, true)}</td></tr>)}</tbody></table></div>
              </div>
            )}
            {seedQuery.isError && <div className="notice notice-danger" role="alert">{seedQuery.error.message}</div>}
            {seedQuery.data && (
              <div className="analytics-grid compare-results">
                <div className="analytics-table-wrap"><h3>Seed run outcomes</h3><table className="analytics-table"><thead><tr><th>Run</th><th>Seed</th><th>Return</th><th>Sharpe</th><th>Max DD</th><th>Win rate</th></tr></thead><tbody>{seedQuery.data.runs.map((run) => <tr key={run.run_id}><td>{run.run_id.slice(0, 8)}</td><td>{run.seed}</td><td>{formatNumber(run.total_return, true)}</td><td>{formatNumber(run.sharpe_ratio)}</td><td>{formatNumber(run.max_drawdown, true)}</td><td>{formatNumber(run.win_rate, true)}</td></tr>)}</tbody></table></div>
                <div className="analytics-table-wrap"><h3>Across-seed distributions</h3><table className="analytics-table"><thead><tr><th>Metric</th><th>Mean</th><th>Std dev</th><th>Min</th><th>Max</th></tr></thead><tbody>{Object.entries(seedQuery.data.metric_distributions).map(([key, value]) => <tr key={key}><td>{key.replaceAll('_', ' ')}</td><td>{formatNumber(value.mean)}</td><td>{formatNumber(value.standard_deviation)}</td><td>{formatNumber(value.minimum)}</td><td>{formatNumber(value.maximum)}</td></tr>)}</tbody></table></div>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  )
}

export default PerformanceAnalytics

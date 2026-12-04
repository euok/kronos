import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  ColorType,
  LineStyle,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts'
import { getRunBars, getRunDecisions, getRuns, formatTimestamp } from '../api/client'
import type { RunBar, RunSummary } from '../api/client'
import { DecisionInspector } from './DecisionInspector'

type ChartSeries = ISeriesApi<'Candlestick'>
type LineSeries = ISeriesApi<'Line'>
const EMPTY_RUNS: RunSummary[] = []
const EMPTY_BARS: RunBar[] = []

function chartTime(value: string): UTCTimestamp {
  return Math.floor(new Date(value).getTime() / 1000) as UTCTimestamp
}

function regimeColor(label: string | null | undefined, blackout: boolean | null | undefined) {
  if (blackout) return { up: '#d48a39', down: '#d48a39' }
  if (label === 'CALM') return { up: '#47c895', down: '#ed6b78' }
  if (label === 'STRESSED') return { up: '#ed7d65', down: '#bb5063' }
  return { up: '#68a9f5', down: '#e27682' }
}

function objectValue(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}

function numericValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

export function MarketForecast() {
  const [runId, setRunId] = useState('')
  const [offset, setOffset] = useState(0)
  const [selectedBarIndex, setSelectedBarIndex] = useState<number | null>(null)
  const chartElement = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const candleSeriesRef = useRef<ChartSeries | null>(null)
  const forecastSeriesRef = useRef<LineSeries[]>([])
  const priceLinesRef = useRef<ReturnType<ChartSeries['createPriceLine']>[]>([])

  const runsQuery = useQuery({
    queryKey: ['runs'],
    queryFn: getRuns,
    refetchInterval: 5_000,
  })
  const runs = runsQuery.data?.runs ?? EMPTY_RUNS
  const selectedRunId = runId || runs[0]?.run_id || ''
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) ?? null

  const barsQuery = useQuery({
    queryKey: ['run-bars', selectedRunId, offset],
    queryFn: () => getRunBars(selectedRunId, offset, 500),
    enabled: Boolean(selectedRunId),
    refetchInterval: (query) => query.state.data?.status === 'completed' ? false : 2_000,
  })
  const barsResponse = barsQuery.data
  const bars = barsResponse?.bars ?? EMPTY_BARS
  const selectedBar = bars.find((bar) => bar.index === selectedBarIndex) ?? null
  const decisionQuery = useQuery({
    queryKey: ['run-decision', selectedRunId, selectedBarIndex],
    queryFn: () => getRunDecisions(selectedRunId, selectedBarIndex as number),
    enabled: Boolean(selectedRunId && selectedBarIndex !== null && barsResponse?.available),
  })
  const selectedDecision = decisionQuery.data?.decisions[0]

  const timestamps = useMemo(
    () => new Map(bars.map((bar) => [chartTime(bar.timestamp), bar])),
    [bars],
  )

  useEffect(() => {
    const element = chartElement.current
    if (!element || bars.length === 0) return
    const chart = createChart(element, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: '#111923' },
        textColor: '#91a0b2',
      },
      grid: {
        vertLines: { color: '#1d2a37' },
        horzLines: { color: '#1d2a37' },
      },
      timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#253242' },
      rightPriceScale: { borderColor: '#253242' },
      crosshair: { vertLine: { color: '#718196' }, horzLine: { color: '#718196' } },
    })
    const candles = chart.addCandlestickSeries({
      upColor: '#47c895',
      downColor: '#ed6b78',
      borderVisible: false,
      wickUpColor: '#47c895',
      wickDownColor: '#ed6b78',
    })
    candles.setData(bars.map((bar) => {
      const colors = regimeColor(bar.regime_label, bar.blackout_active)
      const rising = bar.close >= bar.open
      return {
        time: chartTime(bar.timestamp),
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        color: rising ? colors.up : colors.down,
        borderColor: rising ? colors.up : colors.down,
        wickColor: rising ? colors.up : colors.down,
      }
    }))
    candles.setMarkers(bars.flatMap((bar) => (bar.markers ?? []).map((marker) => ({
      time: chartTime(bar.timestamp),
      position: marker.kind === 'entry' ? 'belowBar' as const : 'aboveBar' as const,
      color: marker.kind === 'entry' ? '#66a8ff' : '#f2b85c',
      shape: marker.side === 'long' || marker.side === 'buy' ? 'arrowUp' as const : 'arrowDown' as const,
      text: marker.kind === 'entry' ? 'Entry' : marker.kind === 'partial_exit' ? 'Partial exit' : 'Exit',
    }))))
    const handleClick = (param: { time?: unknown }) => {
      if (typeof param.time !== 'number') return
      const bar = timestamps.get(param.time as UTCTimestamp)
      if (bar) setSelectedBarIndex(bar.index)
    }
    chart.subscribeClick(handleClick)
    chart.timeScale().fitContent()
    chartRef.current = chart
    candleSeriesRef.current = candles
    return () => {
      chart.unsubscribeClick(handleClick)
      chart.remove()
      chartRef.current = null
      candleSeriesRef.current = null
    }
  }, [bars, timestamps])

  useEffect(() => {
    const chart = chartRef.current
    const candles = candleSeriesRef.current
    if (!chart || !candles) return
    forecastSeriesRef.current.forEach((series) => chart.removeSeries(series))
    forecastSeriesRef.current = []
    priceLinesRef.current.forEach((line) => candles.removePriceLine(line))
    priceLinesRef.current = []

    if (selectedBar?.stop_loss && selectedBar.stop_loss > 0) {
      priceLinesRef.current.push(candles.createPriceLine({
        price: selectedBar.stop_loss,
        color: '#ff6e78',
        lineStyle: LineStyle.Dashed,
        title: 'Stop loss',
      }))
    }
    if (selectedBar?.take_profit && selectedBar.take_profit > 0) {
      priceLinesRef.current.push(candles.createPriceLine({
        price: selectedBar.take_profit,
        color: '#45d6a0',
        lineStyle: LineStyle.Dashed,
        title: 'Take profit',
      }))
    }
    const forecast = objectValue(selectedDecision?.forecaster)
    const bands = Array.isArray(forecast.bands) ? forecast.bands : []
    const fields = [
      { key: 'q10_price', title: 'q10', color: '#738da8' },
      { key: 'q50_price', title: 'q50', color: '#66a8ff' },
      { key: 'q90_price', title: 'q90', color: '#738da8' },
      { key: 'conformal_lower_price', title: 'Conformal low', color: '#b28be8' },
      { key: 'conformal_upper_price', title: 'Conformal high', color: '#b28be8' },
    ]
    for (const field of fields) {
      const data = bands.flatMap((raw) => {
        const band = objectValue(raw)
        const value = numericValue(band[field.key])
        return value === undefined || typeof band.timestamp !== 'string'
          ? []
          : [{ time: chartTime(band.timestamp), value }]
      })
      if (data.length === 0) continue
      const series = chart.addLineSeries({
        color: field.color,
        lineWidth: field.key === 'q50_price' ? 2 : 1,
        lineStyle: field.key.startsWith('conformal') ? LineStyle.Dashed : LineStyle.Solid,
        title: field.title,
        lastValueVisible: false,
        priceLineVisible: false,
      })
      series.setData(data)
      forecastSeriesRef.current.push(series)
    }
  }, [selectedBar, selectedDecision])

  const chooseRun = (nextRunId: string) => {
    setRunId(nextRunId)
    setOffset(0)
    setSelectedBarIndex(null)
  }
  const pageSize = 500
  const totalBars = barsResponse?.total ?? 0

  return (
    <div className="page market-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">REPLAY INSPECTION</div>
          <h1>Market &amp; Forecast</h1>
          <p>Historical paper/replay artifacts only. Chart values are not live market data.</p>
        </div>
        <label className="run-select">
          <span>Replay run</span>
          <select
            aria-label="Select replay run"
            value={selectedRunId}
            onChange={(event) => chooseRun(event.target.value)}
          >
            <option value="">Select a run</option>
            {runs.map((run: RunSummary) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id.slice(0, 8)} · {run.status}
              </option>
            ))}
          </select>
        </label>
      </div>

      {runsQuery.isLoading && <div className="panel empty-state">Loading replay runs…</div>}
      {runsQuery.isError && <div className="notice notice-danger" role="alert">Could not load replay runs: {runsQuery.error.message}</div>}
      {!runsQuery.isLoading && !runsQuery.isError && runs.length === 0 && (
        <div className="panel empty-state">No replay runs are available. Start a replay from Run Control first.</div>
      )}
      {barsQuery.isLoading && <div className="panel empty-state">Loading historical bars…</div>}
      {barsQuery.isError && <div className="notice notice-danger" role="alert">Could not load replay artifacts: {barsQuery.error.message}</div>}
      {barsResponse && !barsResponse.available && (
        <div className="notice notice-warning" role="status">
          {barsResponse.status === 'running'
            ? 'Run is active. Its inspection artifacts become available when replay completes.'
            : 'Replay artifacts are unavailable for this run.'}
          <span> Last updated {formatTimestamp(barsResponse.updated_at)}.</span>
        </div>
      )}
      {barsResponse?.available && (
        <>
          <div className="market-meta">
            <span className="tag tag-blue">Historical replay</span>
            <span>{barsResponse.total.toLocaleString()} bars</span>
            <span>Last updated {formatTimestamp(barsResponse.updated_at)}</span>
            <span className="regime-legend"><i className="legend-calm" /> Calm <i className="legend-elevated" /> Elevated <i className="legend-stressed" /> Stressed <i className="legend-blackout" /> Blackout</span>
          </div>
          <section className="panel chart-panel" aria-label="Market candlestick chart">
            <div className="panel-heading">
              <div><h2>{selectedRun?.run_id.slice(0, 12) ?? 'Replay'} · OHLCV</h2><p>Click a candle or choose a timestamp to inspect the pipeline.</p></div>
              <div className="chart-paging">
                <button type="button" className="button button-quiet" onClick={() => { setOffset(Math.max(0, offset - pageSize)); setSelectedBarIndex(null) }} disabled={offset === 0}>Earlier bars</button>
                <button type="button" className="button button-quiet" onClick={() => { setOffset(offset + pageSize); setSelectedBarIndex(null) }} disabled={offset + bars.length >= totalBars}>Later bars</button>
              </div>
            </div>
            {bars.length > 0 ? <div ref={chartElement} className="market-chart" data-testid="market-chart" /> : <div className="empty-state">No bars on this page.</div>}
            <div className="chart-footer">
              <label className="run-select">
                <span>Selected timestamp</span>
                <select
                  aria-label="Select bar timestamp"
                  value={selectedBarIndex ?? ''}
                  onChange={(event) => setSelectedBarIndex(event.target.value ? Number(event.target.value) : null)}
                >
                  <option value="">Choose a bar</option>
                  {bars.map((bar: RunBar) => (
                    <option key={bar.index} value={bar.index}>{formatTimestamp(bar.timestamp)}</option>
                  ))}
                </select>
              </label>
              {selectedBar && (
                <span>O {selectedBar.open} · H {selectedBar.high} · L {selectedBar.low} · C {selectedBar.close} · V {selectedBar.volume}</span>
              )}
              <span>Showing {offset + 1}–{Math.min(offset + bars.length, totalBars)} of {totalBars.toLocaleString()}</span>
            </div>
          </section>
          <DecisionInspector
            decision={selectedDecision}
            selectedTimestamp={selectedBar?.timestamp}
            loading={decisionQuery.isFetching && selectedBarIndex !== null}
            error={decisionQuery.isError ? decisionQuery.error.message : undefined}
          />
        </>
      )}
    </div>
  )
}

export default MarketForecast

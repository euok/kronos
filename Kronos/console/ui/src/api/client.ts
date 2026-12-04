import type { components } from './generated'
import { useConsoleStore } from '../store'

export type HealthResponse = components['schemas']['HealthResponse']
export type ReplayJobRequest = components['schemas']['ReplayJobRequest']
export type ReplayJobResponse = components['schemas']['ReplayJobResponse']
export type RunListResponse = components['schemas']['RunListResponse']
export type RunRecord = components['schemas']['RunRecord']
export type RunSummary = components['schemas']['RunSummary']
export type RunBarsResponse = components['schemas']['RunBarsResponse']
export type RunDecisionsResponse = components['schemas']['RunDecisionsResponse']
export type RunBar = components['schemas']['RunBar']
export type DecisionTrace = components['schemas']['DecisionTrace']
export type AuthVerifyResponse = components['schemas']['AuthVerifyResponse']
export type RunAnalyticsResponse = components['schemas']['RunAnalyticsResponse']
export type AgentPerformanceResponse = components['schemas']['AgentPerformanceResponse']
export type RunComparisonResponse = components['schemas']['RunComparisonResponse']
export type SeedSweepResponse = components['schemas']['SeedSweepResponse']
export type RiskLimitsResponse = components['schemas']['RiskLimitsResponse']
export type RiskLimitValues = components['schemas']['RiskLimitValues']
export type RiskLimitProposalResponse = components['schemas']['RiskLimitProposalResponse']
export type RiskLimitConfirmResponse = components['schemas']['RiskLimitConfirmResponse']
export type ReconciliationResponse = components['schemas']['ReconciliationResponse']
export type KillSwitchResponse = components['schemas']['KillSwitchResponse']
export type AuditEventsResponse = components['schemas']['AuditEventsResponse']
export type AuditVerifyResponse = components['schemas']['AuditVerifyResponse']
export type AnalyticsFilters = {
  side?: 'long' | 'short'
  winning?: boolean
  symbol?: string
  offset?: number
  limit?: number
}
export type JobEvent = {
  sequence: number
  timestamp: string
  event_type: 'queued' | 'started' | 'progress' | 'completed' | 'failed'
  message: string
  progress: number
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

async function decodeResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    if (response.status === 401) useConsoleStore.getState().clearAuth()
    const body = await response.json().catch(() => null) as { detail?: unknown } | null
    const detail = typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return response.json() as Promise<T>
}

async function apiRequest<T>(
  path: string,
  options: { method?: 'GET' | 'POST'; body?: unknown; csrf?: boolean } = {},
): Promise<T> {
  const { token, csrfToken } = useConsoleStore.getState()
  const headers: Record<string, string> = {}
  if (token) headers.Authorization = `Bearer ${token}`
  if (options.body !== undefined) headers['Content-Type'] = 'application/json'
  if (options.csrf && csrfToken) headers['X-CSRF-Token'] = csrfToken
  const response = await fetch(`${API_BASE}${path}`, {
    method: options.method ?? 'GET',
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  })
  return decodeResponse<T>(response)
}

export function verifyToken(token: string): Promise<AuthVerifyResponse> {
  return apiRequest<AuthVerifyResponse>('/api/auth/verify', { method: 'POST', body: { token } })
}

export function getHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>('/api/health')
}

export function getRuns(): Promise<RunListResponse> {
  return apiRequest<RunListResponse>('/api/runs')
}

export function getJob(jobId: string): Promise<ReplayJobResponse> {
  return apiRequest<ReplayJobResponse>(`/api/jobs/${encodeURIComponent(jobId)}`)
}

export function submitReplay(body: ReplayJobRequest): Promise<ReplayJobResponse> {
  return apiRequest<ReplayJobResponse>('/api/jobs/replay', { method: 'POST', body, csrf: true })
}

export function getRun(runId: string): Promise<RunRecord> {
  return apiRequest<RunRecord>(`/api/runs/${encodeURIComponent(runId)}`)
}

export function getRunAnalytics(
  runId: string,
  filters: AnalyticsFilters = {},
): Promise<RunAnalyticsResponse> {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== '') query.set(key, String(value))
  }
  const suffix = query.size > 0 ? `?${query.toString()}` : ''
  return apiRequest<RunAnalyticsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/analytics${suffix}`,
  )
}

export function getRunAgents(runId: string): Promise<AgentPerformanceResponse> {
  return apiRequest<AgentPerformanceResponse>(
    `/api/runs/${encodeURIComponent(runId)}/agents`,
  )
}

export function compareRuns(runIds: string[]): Promise<RunComparisonResponse> {
  const query = new URLSearchParams()
  runIds.forEach((runId) => query.append('run_ids', runId))
  return apiRequest<RunComparisonResponse>(`/api/runs/compare?${query.toString()}`)
}

export function getSeedSweep(runIds: string[]): Promise<SeedSweepResponse> {
  const query = new URLSearchParams()
  runIds.forEach((runId) => query.append('run_ids', runId))
  return apiRequest<SeedSweepResponse>(`/api/runs/seeds?${query.toString()}`)
}

export function getRiskLimits(): Promise<RiskLimitsResponse> {
  return apiRequest<RiskLimitsResponse>('/api/risk/limits')
}

export function getReconciliation(): Promise<ReconciliationResponse> {
  return apiRequest<ReconciliationResponse>('/api/risk/reconciliation')
}

export function proposeRiskLimits(
  limits: RiskLimitValues,
  expectedLimitsDigest: string,
): Promise<RiskLimitProposalResponse> {
  return apiRequest<RiskLimitProposalResponse>('/api/risk/limits/propose', {
    method: 'POST',
    body: { limits, expected_limits_digest: expectedLimitsDigest },
    csrf: true,
  })
}

export function confirmRiskLimits(
  proposalId: string,
  reason: string,
): Promise<RiskLimitConfirmResponse> {
  return apiRequest<RiskLimitConfirmResponse>('/api/risk/limits/confirm', {
    method: 'POST',
    body: { proposal_id: proposalId, reason },
    csrf: true,
  })
}

export type AuditFilters = {
  q?: string
  run_id?: string
  component?: string
  event_type?: string
  offset?: number
  limit?: number
}

export function getAuditEvents(filters: AuditFilters = {}): Promise<AuditEventsResponse> {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== '') query.set(key, String(value))
  }
  const suffix = query.size > 0 ? `?${query.toString()}` : ''
  return apiRequest<AuditEventsResponse>(`/api/audit/events${suffix}`)
}

export function verifyAuditChain(runId?: string): Promise<AuditVerifyResponse> {
  return apiRequest<AuditVerifyResponse>('/api/audit/verify', {
    method: 'POST',
    body: runId ? { run_id: runId } : {},
    csrf: true,
  })
}

export function armKillSwitch(reason: string): Promise<KillSwitchResponse> {
  return apiRequest<KillSwitchResponse>('/api/oms/kill-switch', {
    method: 'POST',
    body: { reason },
    csrf: true,
  })
}

export function getRunBars(
  runId: string,
  offset = 0,
  limit = 500,
): Promise<RunBarsResponse> {
  const query = new URLSearchParams({ offset: String(offset), limit: String(limit) })
  return apiRequest<RunBarsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/bars?${query.toString()}`,
  )
}

export function getRunDecisions(
  runId: string,
  barIndex: number,
): Promise<RunDecisionsResponse> {
  const query = new URLSearchParams({ bar_index: String(barIndex), limit: '1' })
  return apiRequest<RunDecisionsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/decisions?${query.toString()}`,
  )
}

export async function streamJobEvents(
  jobId: string,
  onEvent: (event: JobEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const { token } = useConsoleStore.getState()
  if (!token) throw new Error('Authentication required')
  const response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/events`, {
    headers: { Authorization: `Bearer ${token}`, Accept: 'text/event-stream' },
    signal,
  })
  if (!response.ok) {
    if (response.status === 401) useConsoleStore.getState().clearAuth()
    const body = await response.json().catch(() => null) as { detail?: unknown } | null
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Event stream failed (${response.status})`)
  }
  if (!response.body) throw new Error('Event stream is unavailable')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (!signal.aborted) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const chunks = buffer.split('\n\n')
    buffer = chunks.pop() ?? ''
    for (const chunk of chunks) {
      const data = chunk.split(/\r?\n/).find((line) => line.startsWith('data: '))
      if (!data) continue
      onEvent(JSON.parse(data.slice(6)) as JobEvent)
    }
  }
}

export function formatTimestamp(value: string | null | undefined): string {
  if (!value) return 'Not available'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? 'Not available' : date.toLocaleString()
}

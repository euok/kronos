import { useState, type FormEvent } from 'react'
import { useConsoleStore } from '../store'
import { verifyToken } from '../api/client'

export function AuthGate() {
  const setAuth = useConsoleStore((state) => state.setAuth)
  const [token, setToken] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      const result = await verifyToken(token)
      if (!result.authenticated || result.mode !== 'PAPER') throw new Error('Paper-mode authentication was not confirmed')
      setAuth(token, result.csrf_token)
      setToken('')
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Authentication failed. Check the console token and API availability.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="auth-card" aria-labelledby="auth-title">
      <div className="eyebrow"><span className="status-dot amber" /> RESTRICTED LOCAL ACCESS</div>
      <h1 id="auth-title">Operations console</h1>
      <p className="muted-copy">Authenticate with the server-configured console token. Credentials remain in memory for this session and are never persisted.</p>
      <form className="auth-form" onSubmit={submit}>
        <label htmlFor="console-token">Console access token</label>
        <input
          autoComplete="off"
          id="console-token"
          name="token"
          type="password"
          value={token}
          onChange={(event) => setToken(event.target.value)}
          required
          minLength={32}
          placeholder="Enter token"
        />
        {error && <div role="alert" className="inline-error">{error}</div>}
        <button className="button button-primary full-width" type="submit" disabled={busy || token.length < 32}>
          {busy ? 'Verifying…' : 'Authenticate'}
        </button>
      </form>
      <div className="auth-footnote">Loopback API · PAPER/REPLAY only · No live venue connectivity</div>
    </section>
  )
}

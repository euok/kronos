# Kronos Paper/Replay Operations Console

The console is an operator interface for local paper/replay runs. It is not a
live trading terminal and does not provide a path to a live venue.

## Architecture

- **API:** FastAPI under `console/api/`; the API wraps the existing replay,
  risk-gate, OMS, audit, and run-storage services. Replay jobs run in the
  background and publish progress over Server-Sent Events.
- **UI:** React, TypeScript, Vite, Tailwind CSS, TanStack Query, and Zustand
  under `console/ui/`. In local development Vite proxies `/api` to the API;
  in the container setup Nginx serves the static build and proxies `/api`.
- **Persistence:** replay records and artifacts are stored under `runs/`.
  The console control-plane audit journal is `audit/audit.jsonl` in Compose
  and `runs/console-audit.jsonl` in a default local run. Both contain
  operational state and must be kept on protected local storage.
- **API schema:** `openapi.json` is generated from the FastAPI application.
  Regenerate the TypeScript schema client with `npm run api:generate`.

## Security model and operating limits

- The API refuses to start unless `KRONOS_CONSOLE_AUTH_TOKEN` is configured
  with at least 32 bytes. Authenticate in the UI with that token. The UI keeps
  it only in memory; persisted browser state contains the theme and alert feed,
  not credentials.
- State-changing API calls require the server-issued CSRF token as well as
  bearer authentication. CORS is restricted to the configured loopback UI
  origin.
- Local development binds the API and Vite to `127.0.0.1`. Compose publishes
  both ports on `127.0.0.1` only. Inside Compose, the API listens on the
  container interface so the UI proxy can reach it; the API port is not
  externally published beyond the loopback host mapping, and the services
  share an isolated Docker network.
- `KRONOS_RISK_HMAC_KEY` is a server-side signing key, required for replay
  execution. It is injected only into the API container and is never returned
  by an API response or sent to the browser. Do not put either secret in source
  control, command history, screenshots, or frontend build variables.
- The API is explicitly PAPER/REPLAY only. It has no live venue or broker
  connection endpoints. The kill switch latches the local paper control plane,
  cancels and flattens only registered replay OMS instances, and blocks new
  replay jobs. There is intentionally no UI reset endpoint.
- An unavailable service, reconciliation fault, or missing/stale data must be
  treated as a blocked operational state. Never interpret unavailable telemetry
  as zero or as a live measurement.
- Persisted run and audit volumes contain trading and operator data. Limit
  filesystem access to authorized operators and back them up using your
  organization’s approved encrypted-storage procedure.

## Local development

Run commands from the `Kronos/` directory. Python 3.11+ and Node.js 22+ are
recommended.

1. Install backend dependencies and set local-only secrets in PowerShell:

   ```powershell
   python -m pip install -r requirements.txt
   $env:KRONOS_CONSOLE_AUTH_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
   $env:KRONOS_RISK_HMAC_KEY = python -c "import secrets; print(secrets.token_hex(32))"
   $env:KRONOS_CONSOLE_UI_ORIGIN = "http://127.0.0.1:5173"
   ```

   Keep the values in a trusted local secret manager if they need to persist.
   Do not commit them.

2. Start the API in one terminal:

   ```powershell
   python -m console.api
   ```

   It listens on `http://127.0.0.1:8000`. The API refuses non-loopback hosts in
   ordinary local execution.

3. Generate the typed client and start the UI in another terminal:

   ```powershell
   Set-Location console\ui
   npm ci
   npm run api:generate
   npm run dev -- --host 127.0.0.1
   ```

   Open `http://127.0.0.1:5173` and enter the auth token generated above.

## Docker Compose

The Compose stack builds the API and static UI from the multi-stage
`Dockerfile`. Create a local `.env` file (ignored by Git) with separate auth
and HMAC secrets of at least 32 bytes; blank values intentionally make Compose
fail configuration. `.env.example` documents the required and optional
variables. Generate independent values:

```powershell
$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
$hmac = python -c "import secrets; print(secrets.token_hex(32))"
@"
KRONOS_CONSOLE_AUTH_TOKEN=$token
KRONOS_RISK_HMAC_KEY=$hmac
"@ | Set-Content -Encoding ascii .env
```

`OANDA_PRACTICE_TOKEN`/`OANDA_ACCOUNT_ID` and Binance testnet credentials in
`.env.example` are optional for local `run_paper_soak.py` use and are not
passed into the Compose services. Feed and cycle selection are CLI flags, not
Compose environment settings: the runner defaults to `--cycle-mode monitor`
and `--broker mock`; explicit `--cycle-mode live` with
`--market-feed oanda_practice` or `binance_testnet` selects a paper feed and
requires the matching practice/testnet credentials. Compose itself provides
only the authenticated PAPER/REPLAY console, not a broker or feed.

Then start and stop the stack from `Kronos/`:

```powershell
docker compose up --build
# UI:  http://127.0.0.1:8080
# API: http://127.0.0.1:8000
docker compose down
```

Compose mounts `runs/` and `audit/audit.jsonl` on separate persistent,
Docker-managed volumes and mounts the repository's `../data/` read-only into
the API. The API service receives the secrets; the UI service does not. Do not
use `docker compose down -v` if you intend to retain persisted runs and audit
events.

## Build and verification

```powershell
# Backend, from Kronos/
python -m pytest -q tests

# Frontend, from Kronos/console/ui/
npm ci
npm run api:generate
npm test
npm run build
npm run lint
```

The API schema is available at `/openapi.json`; requests to operational routes
remain authenticated.

## Metrics and guardrails

The UI deliberately displays **Not instrumented** or **Unavailable** when a
metric cannot be supported by persisted service data. In particular:

- Portfolio/reconciliation snapshots and VaR/ES samples are scoped to active
  replay OMS instances; there is no persistent broker connection.
- No macro-event blackout calendar is connected.
- Some agent call/error counters, conformal nominal coverage, counterfactual
  blocked-trade results, seed sensitivity, and granular execution-cost
  components remain uninstrumented. See `../../docs/CONSOLE_TODO.md`.
- The paper kill latch persists across API restarts. Clearing it requires a
  separately reviewed operator procedure; no UI/API disarm route is provided.
- A successful replay or simulation is not evidence of live-trading readiness
  or production certification.

## Legacy Flask UI

`../webui/` is deprecated. Its module remains temporarily for compatibility
tests, but its launch scripts and direct application entry point refuse to
start. Use this console instead.

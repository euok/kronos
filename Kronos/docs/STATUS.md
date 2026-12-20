# Kronos Sprint 5 Status

This document replaces the removed `docs/CONSOLE_TODO.md` and
`docs/AEGIS_STATUS_REPORT.md` references.

## Replay status

- Replay timestamps can be normalized from end-stamped bars to bar-start labels.
- Replay decisions occur after positions have been advanced through the prior bar.
- Remaining positions are flushed at the replay boundary.
- Realized replay fills use the deterministic fill model and explicit cost stress.

## Risk status

- Minimum portfolio VaR/ES history is 250 observations.
- Mark-to-market equity and stop-risk are included in replay risk context.
- Default daily loss is 1.5 percent and hard drawdown is 4 percent.
- Calendar and circuit-breaker modules are available for fail-closed operation.

## Instrumentation gaps

- Practice/live macro-event calendars require explicit populated sources.
- Real pretrained forecast calibration remains dependent on realized outcomes.
- Live OANDA/Binance reconciliation requires external credentials.

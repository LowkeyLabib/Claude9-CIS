# Claude9 — Forecast Scorecard & Scaling Guard Integration

## Locked policy

- Forecasts 1–5 are verification-only.
- Predictive operations remain OFF until five forecasts have been compared with the next actual request-rate readings.
- After the fifth verified forecast:
  - rolling accuracy >= 85% -> TRUSTED -> Predictive Ops ON
  - rolling accuracy < 85% -> DEGRADED -> Predictive Ops OFF
- Forecast scoring continues after activation.
- If rolling accuracy later drops below 85%, predictive operations are disabled again.
- Reactive scaling from actual demand/CPU/memory/latency remains available at all trust states.

## New module responsibilities

1. Forecast Scorecard
2. Forecast Trust / Predictive Ops Gate
3. Action Reasoning
4. Scaling Guard + blocked-action logging

## Integration order per cycle

1. Generate current simulated metrics.
2. Score the previous pending forecast against the new actual request rate.
3. Re-evaluate forecast trust.
4. Generate the new XGBoost forecast.
5. Store the new forecast for the next cycle.
6. Run anomaly/risk evaluation.
7. Separate reactive and predictive scale signals.
8. Apply Forecast Trust Gate to predictive-only actions.
9. Apply Scaling Guard to scale-up/down requests.
10. Use existing snapshot -> apply -> validate -> commit/rollback transaction flow.
11. Persist scorecard, trust, guard, and audit state.

## Files changed

- `forecast_scorecard_guard.py` — all 15 requested functions.
- `config.py` — forecast trust and scaling-guard settings.
- `state.py` — trust-aware reactive/predictive scaling orchestration.
- `app.py` — correct score -> trust -> predict -> store integration order.
- `dashboard.py` — scorecard, trust state, predictive-ops state, action reason, guard state, blocked-action table.
- `recovery.py` — backward-compatible version-2 persistence for challenge state.
- `cluster.py` — bounded CPU/memory-aware distribution weights so a new empty node cannot receive nearly all workload and immediately fail validation.

`models.py`, `simulator.py`, and `utils.py` remain compatible and unchanged.

## Recovery compatibility

The supplied version-1 `recovery_state.json` is kept as-is. The new loader fills missing challenge fields safely. On the next successful persistence, the file is written in version-2 format.

A pending forecast is intentionally not restored after a process restart, because the first reading after restart is not guaranteed to be the strict next temporal reading required for fair forecast scoring.

## Validation performed

- Python compilation of all project files.
- Verified all 15 requested functions exist.
- Five-forecast trust transition test.
- TRUSTED predictive scale-up test.
- DEGRADED trust fallback test.
- UNVERIFIED predictive-action block test.
- Reactive scale-up while predictive ops are OFF.
- Scaling Guard repeated-action block test.
- Scaling Guard direction-reversal logic test.
- Version-1 recovery-state compatibility test.
- Version-2 recovery round-trip test.

A full Streamlit browser smoke test was not run in the sandbox because its Python runtime does not include Streamlit.

## Suggested Git commit

`feat: integrate forecast scorecard, trust gate, action reasoning, and scaling guard`

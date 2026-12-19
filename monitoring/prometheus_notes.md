# Monitoring & Drift Setup

- **API Telemetry:** Track `requests_total`, `errors_total`, and latency via `GET /metrics`.
- **Drift Detection:** Run `compute_psi(expected, actual)` from `src/monitoring/drift.py` on incoming batches (`< 0.1` no drift, `0.1 - 0.25` moderate drift, `> 0.25` significant drift).
# Tomato Disease Monitoring

This folder contains the Prometheus, Grafana, and Alertmanager configuration for the tomato disease detection app.

## Full Stack

From the repository root:

```bash
docker compose up --build
```

Ports:

- Backend API: `http://localhost:5000`
- Tomato ML service: `http://localhost:7000`
- Prometheus: `http://localhost:9091`
- Grafana: `http://localhost:3001`
- Alertmanager: `http://localhost:9093`

## Dashboard

Import `monitoring/grafana/tomato_disease_dashboard.json` in Grafana.

The dashboard uses backend metrics exported at `/metrics`, including:

- `api_requests_total`
- `api_request_duration_seconds`
- `ml_service_calls_total`
- `ml_service_call_duration_seconds`
- `active_requests`

## Alerts

Rules live in `monitoring/prometheus/alert_rules.yml` and cover:

- backend down
- high API error rate
- slow API latency
- slow backend-to-ML calls
- ML service call failures
- high active requests
- low disk space

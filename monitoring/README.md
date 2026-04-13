# Monitoring and Logging Setup

This directory contains the monitoring and logging infrastructure for the Cardiac Risk Assessment System.

## Overview

The monitoring stack includes:
- **Prometheus**: Metrics collection and alerting
- **Grafana**: Visualization and dashboards
- **Alertmanager**: Alert routing and notifications
- **Node Exporter**: System metrics collection

## Components

### 1. Structured Logging

#### Python ML Service
- **Location**: `ml_service/monitoring/structured_logger.py`
- **Library**: structlog
- **Features**:
  - JSON structured logging
  - Request/response logging
  - Error logging with context
  - Performance metrics logging

**Usage**:
```python
from monitoring.structured_logger import get_logger

logger = get_logger()
logger.log_prediction_request(
    patient_id="ANON_123",
    modalities=["xray", "tabular"],
    fusion_mode="late_fusion"
)
```

#### Node.js Backend
- **Location**: `backend/logging/winston_logger.js`
- **Library**: Winston
- **Features**:
  - JSON structured logging
  - Log rotation
  - API request/response logging
  - Error logging with context

**Usage**:
```javascript
const { logPredictionRequest } = require('./logging/winston_logger');

logPredictionRequest(patientId, modalities, fusionMode, requestId);
```

### 2. Health Check Endpoints

#### Backend Health Checks
- **GET /health**: Basic health check
- **GET /health/ml**: ML service health check
- **GET /health/detailed**: Detailed system health

**Example Response**:
```json
{
  "status": "healthy",
  "checks": {
    "ml_service": { "status": "healthy", "models_loaded": true },
    "disk_space": { "free_gb": 10.5 },
    "memory": { "usage_percent": 65 }
  }
}
```

#### ML Service Health Check
```bash
python ml_service/cardiac_risk_cli.py --health
```

### 3. Prometheus Metrics

#### Python ML Service Metrics
- **Location**: `ml_service/monitoring/prometheus_metrics.py`
- **Metrics**:
  - `prediction_requests_total`: Counter for total requests
  - `prediction_errors_total`: Counter for errors
  - `inference_latency_seconds`: Histogram for latency
  - `model_auc`: Gauge for model AUC
  - `branch_inference_latency_seconds`: Histogram for branch latency

**Start Metrics Server**:
```bash
python ml_service/metrics_server.py
# Metrics available at http://localhost:9090/metrics
```

#### Node.js Backend Metrics
- **Location**: `backend/monitoring/prometheus_metrics.js`
- **Metrics**:
  - `api_requests_total`: Counter for API requests
  - `api_request_duration_seconds`: Histogram for request duration
  - `ml_service_calls_total`: Counter for ML service calls
  - `active_requests`: Gauge for active requests

### 4. Grafana Dashboard

- **Location**: `monitoring/grafana/cardiac_risk_dashboard.json`
- **Panels**:
  - Prediction request rate
  - Inference latency (p50, p95, p99)
  - Error rate
  - Model AUC over time
  - Branch inference latency
  - Active requests
  - Risk score distribution
  - Risk category distribution
  - Modality usage
  - System resources

**Import Dashboard**:
1. Open Grafana (http://localhost:3001)
2. Login (admin/admin)
3. Go to Dashboards → Import
4. Upload `cardiac_risk_dashboard.json`

### 5. Alerting Rules

- **Location**: `monitoring/prometheus/alert_rules.yml`
- **Alerts**:
  - **HighErrorRate**: Error rate > 0.1 for 5 minutes
  - **SlowInference**: p95 latency > 2 seconds for 10 minutes
  - **LowModelAUC**: AUC < 0.85 for 1 hour
  - **LowDiskSpace**: Disk space < 1GB
  - **HighMemoryUsage**: Memory usage > 90%
  - **MLServiceDown**: ML service unavailable

## Setup Instructions

### Prerequisites
- Docker and Docker Compose
- Python 3.8+ with pip
- Node.js 18+ with npm

### 1. Install Python Dependencies
```bash
cd ml_service
pip install structlog prometheus-client
```

### 2. Install Node.js Dependencies
```bash
cd backend
npm install winston prom-client
```

### 3. Start Monitoring Stack
```bash
cd monitoring
docker-compose up -d
```

This will start:
- Prometheus on http://localhost:9091
- Grafana on http://localhost:3001
- Alertmanager on http://localhost:9093
- Node Exporter on http://localhost:9100

### 4. Start ML Service Metrics Server
```bash
cd ml_service
python metrics_server.py
# Metrics available at http://localhost:9090/metrics
```

### 5. Configure Backend Metrics Endpoint
Add to `backend/server.js`:
```javascript
const { getMetrics, getMetricsContentType } = require('./monitoring/prometheus_metrics');

app.get('/metrics', async (req, res) => {
  res.set('Content-Type', getMetricsContentType());
  res.send(await getMetrics());
});
```

### 6. Configure Alertmanager
Edit `monitoring/alertmanager/alertmanager.yml`:
- Update SMTP settings for email alerts
- Configure Slack webhook (optional)
- Configure PagerDuty integration (optional)

## Verification

### Check Prometheus Targets
1. Open http://localhost:9091/targets
2. Verify all targets are "UP"

### Check Grafana Dashboard
1. Open http://localhost:3001
2. Login (admin/admin)
3. Import dashboard from `grafana/cardiac_risk_dashboard.json`
4. Verify panels are showing data

### Check Alertmanager
1. Open http://localhost:9093
2. Verify no active alerts (or expected alerts)

### Test Health Endpoints
```bash
# Backend health
curl http://localhost:5000/health

# ML service health
curl http://localhost:5000/health/ml

# Detailed health
curl http://localhost:5000/health/detailed
```

### Test Metrics Endpoints
```bash
# ML service metrics
curl http://localhost:9090/metrics

# Backend metrics
curl http://localhost:5000/metrics
```

## Monitoring Best Practices

### 1. Log Levels
- **DEBUG**: Detailed information for debugging
- **INFO**: General informational messages
- **WARNING**: Warning messages for potential issues
- **ERROR**: Error messages for failures

### 2. Metrics Collection
- Use counters for cumulative values (requests, errors)
- Use histograms for distributions (latency, size)
- Use gauges for current values (active requests, memory)

### 3. Alert Thresholds
- **Critical**: Requires immediate action (service down, high error rate)
- **Warning**: Requires attention (high latency, low disk space)
- **Info**: Informational (traffic spike, deployment)

### 4. Dashboard Organization
- Group related metrics together
- Use consistent time ranges
- Add annotations for deployments
- Set appropriate refresh intervals

## Troubleshooting

### Prometheus Not Scraping Targets
- Check target URLs in `prometheus.yml`
- Verify services are running and accessible
- Check firewall rules

### Grafana Not Showing Data
- Verify Prometheus data source is configured
- Check time range in dashboard
- Verify metrics are being collected

### Alerts Not Firing
- Check alert rules syntax in `alert_rules.yml`
- Verify Alertmanager is running
- Check Alertmanager configuration

### High Memory Usage
- Increase Prometheus retention period
- Reduce scrape frequency
- Optimize metric cardinality

## Maintenance

### Log Rotation
Logs are automatically rotated when they reach 10MB (5 files kept).

### Metrics Retention
Prometheus retains metrics for 15 days by default. Configure in `prometheus.yml`:
```yaml
storage:
  tsdb:
    retention.time: 30d
```

### Backup
Backup these directories regularly:
- `prometheus-data`: Prometheus metrics
- `grafana-data`: Grafana dashboards and settings
- `alertmanager-data`: Alertmanager state

## References

- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)
- [Winston Documentation](https://github.com/winstonjs/winston)
- [Structlog Documentation](https://www.structlog.org/)

## Requirements Validation

This monitoring setup validates the following requirements:
- **18.1**: Prediction request logging
- **18.2**: Performance metrics collection
- **18.3**: Error logging with context
- **18.4**: Health check endpoints
- **18.5**: Alerting for critical issues

/**
 * Prometheus Metrics
 *
 * Thu thập metrics cho Tomato Disease Detection backend.
 * Expose tại GET /metrics (Prometheus format).
 */

const promClient = require('prom-client');

const register = new promClient.Registry();

// Default metrics: CPU, memory, event loop...
promClient.collectDefaultMetrics({ register });

// Counter: tổng số API request
const apiRequestsTotal = new promClient.Counter({
  name: 'api_requests_total',
  help: 'Total number of API requests',
  labelNames: ['method', 'route', 'status_code'],
  registers: [register],
});

// Histogram: thời gian xử lý API request
const apiRequestDuration = new promClient.Histogram({
  name: 'api_request_duration_seconds',
  help: 'API request duration in seconds',
  labelNames: ['method', 'route', 'status_code'],
  buckets: [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10],
  registers: [register],
});

// Counter: số lần gọi ML service
const mlServiceCallsTotal = new promClient.Counter({
  name: 'ml_service_calls_total',
  help: 'Total number of ML service calls',
  labelNames: ['endpoint', 'success'],
  registers: [register],
});

// Histogram: thời gian gọi ML service
const mlServiceCallDuration = new promClient.Histogram({
  name: 'ml_service_call_duration_seconds',
  help: 'ML service call duration in seconds',
  labelNames: ['endpoint', 'success'],
  buckets: [0.1, 0.5, 1, 2, 5, 10, 30],
  registers: [register],
});

const batchDiagnosisDuration = new promClient.Histogram({
  name: 'batch_diagnosis_duration_seconds',
  help: 'Batch diagnosis processing duration in seconds',
  buckets: [1, 5, 10, 30, 60, 120, 180],
  registers: [register],
});

const batchDiagnosisTotal = new promClient.Counter({
  name: 'batch_diagnosis_total',
  help: 'Total number of batch diagnosis requests processed',
  labelNames: ['success'],
  registers: [register],
});

const batchDiagnosisImagesTotal = new promClient.Counter({
  name: 'batch_diagnosis_images_total',
  help: 'Total number of images submitted through batch diagnosis',
  registers: [register],
});

const batchDiagnosisImagesSuccess = new promClient.Counter({
  name: 'batch_diagnosis_images_success',
  help: 'Total number of successfully processed batch diagnosis images',
  registers: [register],
});

const batchDiagnosisImagesFailed = new promClient.Counter({
  name: 'batch_diagnosis_images_failed',
  help: 'Total number of failed batch diagnosis images',
  registers: [register],
});

/**
 * Ghi nhận một API request hoàn thành.
 * @param {string} method - HTTP method (GET, POST...)
 * @param {string} route  - Route path
 * @param {number} statusCode - HTTP status code
 * @param {number} durationSeconds - Thời gian xử lý (giây)
 */
function recordApiRequest(method, route, statusCode, durationSeconds) {
  apiRequestsTotal.labels(method, route, statusCode).inc();
  apiRequestDuration.labels(method, route, statusCode).observe(durationSeconds);
}

/**
 * Ghi nhận một lần gọi ML service.
 * @param {string} endpoint - Endpoint ML service
 * @param {boolean} success - Thành công hay không
 * @param {number} durationSeconds - Thời gian gọi (giây)
 */
function recordMLServiceCall(endpoint, success, durationSeconds) {
  mlServiceCallsTotal.labels(endpoint, String(success)).inc();
  mlServiceCallDuration.labels(endpoint, String(success)).observe(durationSeconds);
}

function recordBatchDiagnosis({ success, total, successful, failed, durationSeconds }) {
  batchDiagnosisTotal.labels(String(success)).inc();
  batchDiagnosisImagesTotal.inc(total || 0);
  batchDiagnosisImagesSuccess.inc(successful || 0);
  batchDiagnosisImagesFailed.inc(failed || 0);
  batchDiagnosisDuration.observe(durationSeconds || 0);
}

module.exports = {
  register,
  recordApiRequest,
  recordMLServiceCall,
  recordBatchDiagnosis,
};

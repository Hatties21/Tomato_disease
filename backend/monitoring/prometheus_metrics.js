/**
 * Prometheus Metrics Module for Node.js Backend
 * 
 * Implements Prometheus metrics collection for backend API.
 * Validates: Requirements 18.2
 * 
 * Metrics:
 * - api_requests_total: Counter for total API requests
 * - api_request_duration_seconds: Histogram for request duration
 * - ml_service_calls_total: Counter for ML service calls
 * - ml_service_call_duration_seconds: Histogram for ML service call duration
 */

const promClient = require('prom-client');

// Create a Registry
const register = new promClient.Registry();

// Add default metrics (CPU, memory, etc.)
promClient.collectDefaultMetrics({ register });

// Counter: Total API requests
const apiRequestsTotal = new promClient.Counter({
  name: 'api_requests_total',
  help: 'Total number of API requests',
  labelNames: ['method', 'route', 'status_code'],
  registers: [register],
});

// Histogram: API request duration
const apiRequestDuration = new promClient.Histogram({
  name: 'api_request_duration_seconds',
  help: 'API request duration in seconds',
  labelNames: ['method', 'route', 'status_code'],
  buckets: [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10],
  registers: [register],
});

// Counter: ML service calls
const mlServiceCallsTotal = new promClient.Counter({
  name: 'ml_service_calls_total',
  help: 'Total number of ML service calls',
  labelNames: ['endpoint', 'success'],
  registers: [register],
});

// Histogram: ML service call duration
const mlServiceCallDuration = new promClient.Histogram({
  name: 'ml_service_call_duration_seconds',
  help: 'ML service call duration in seconds',
  labelNames: ['endpoint', 'success'],
  buckets: [0.1, 0.5, 1, 2, 5, 10, 30],
  registers: [register],
});

// Gauge: Active requests
const activeRequests = new promClient.Gauge({
  name: 'active_requests',
  help: 'Number of active API requests',
  registers: [register],
});

// Counter: Prediction requests by modality
const predictionRequestsByModality = new promClient.Counter({
  name: 'prediction_requests_by_modality_total',
  help: 'Total prediction requests by modality combination',
  labelNames: ['modalities'],
  registers: [register],
});

// Histogram: Prediction inference time
const predictionInferenceTime = new promClient.Histogram({
  name: 'prediction_inference_time_seconds',
  help: 'Prediction inference time in seconds',
  labelNames: ['fusion_mode'],
  buckets: [0.5, 1, 1.5, 2, 3, 5, 10],
  registers: [register],
});

/**
 * Record API request
 * 
 * @param {string} method - HTTP method
 * @param {string} route - Route path
 * @param {number} statusCode - HTTP status code
 * @param {number} durationSeconds - Request duration in seconds
 */
function recordApiRequest(method, route, statusCode, durationSeconds) {
  apiRequestsTotal.labels(method, route, statusCode).inc();
  apiRequestDuration.labels(method, route, statusCode).observe(durationSeconds);
}

/**
 * Record ML service call
 * 
 * @param {string} endpoint - ML service endpoint
 * @param {boolean} success - Whether call succeeded
 * @param {number} durationSeconds - Call duration in seconds
 */
function recordMLServiceCall(endpoint, success, durationSeconds) {
  mlServiceCallsTotal.labels(endpoint, success.toString()).inc();
  mlServiceCallDuration.labels(endpoint, success.toString()).observe(durationSeconds);
}

/**
 * Increment active requests
 */
function incrementActiveRequests() {
  activeRequests.inc();
}

/**
 * Decrement active requests
 */
function decrementActiveRequests() {
  activeRequests.dec();
}

/**
 * Record prediction request
 * 
 * @param {Array<string>} modalities - List of modalities used
 * @param {string} fusionMode - Fusion mode
 * @param {number} inferenceTimeSeconds - Inference time in seconds
 */
function recordPredictionRequest(modalities, fusionMode, inferenceTimeSeconds) {
  const modalitiesStr = modalities.sort().join(',');
  predictionRequestsByModality.labels(modalitiesStr).inc();
  predictionInferenceTime.labels(fusionMode).observe(inferenceTimeSeconds);
}

/**
 * Express middleware for metrics collection
 */
function metricsMiddleware(req, res, next) {
  const startTime = Date.now();
  
  // Increment active requests
  incrementActiveRequests();
  
  // Record metrics when response finishes
  res.on('finish', () => {
    const durationSeconds = (Date.now() - startTime) / 1000;
    const route = req.route ? req.route.path : req.path;
    
    recordApiRequest(req.method, route, res.statusCode, durationSeconds);
    decrementActiveRequests();
  });
  
  next();
}

/**
 * Get metrics in Prometheus format
 * 
 * @returns {Promise<string>} Metrics as string
 */
async function getMetrics() {
  return register.metrics();
}

/**
 * Get metrics content type
 * 
 * @returns {string} Content type
 */
function getMetricsContentType() {
  return register.contentType;
}

module.exports = {
  register,
  recordApiRequest,
  recordMLServiceCall,
  incrementActiveRequests,
  decrementActiveRequests,
  recordPredictionRequest,
  metricsMiddleware,
  getMetrics,
  getMetricsContentType,
};

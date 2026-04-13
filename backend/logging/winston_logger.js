/**
 * Winston Structured Logging Module
 * 
 * Implements structured logging with Winston for Node.js backend.
 * Validates: Requirements 18.1, 18.3
 * 
 * Features:
 * - Structured JSON logging
 * - Log rotation
 * - API request/response logging
 * - Error logging with context
 */

const winston = require('winston');
const path = require('path');
const fs = require('fs');

// Ensure logs directory exists
const logsDir = path.join(__dirname, '..', '..', 'logs');
if (!fs.existsSync(logsDir)) {
  fs.mkdirSync(logsDir, { recursive: true });
}

/**
 * Custom log format with timestamp and metadata
 */
const logFormat = winston.format.combine(
  winston.format.timestamp({ format: 'YYYY-MM-DD HH:mm:ss' }),
  winston.format.errors({ stack: true }),
  winston.format.splat(),
  winston.format.json()
);

/**
 * Console format for development
 */
const consoleFormat = winston.format.combine(
  winston.format.colorize(),
  winston.format.timestamp({ format: 'YYYY-MM-DD HH:mm:ss' }),
  winston.format.printf(({ timestamp, level, message, ...metadata }) => {
    let msg = `${timestamp} [${level}]: ${message}`;
    if (Object.keys(metadata).length > 0) {
      msg += ` ${JSON.stringify(metadata)}`;
    }
    return msg;
  })
);

/**
 * Create Winston logger instance
 */
const logger = winston.createLogger({
  level: process.env.LOG_LEVEL || 'info',
  format: logFormat,
  defaultMeta: { service: 'cardiac-risk-backend' },
  transports: [
    // Write all logs to combined.log
    new winston.transports.File({
      filename: path.join(logsDir, 'combined.log'),
      maxsize: 10485760, // 10MB
      maxFiles: 5,
    }),
    // Write errors to error.log
    new winston.transports.File({
      filename: path.join(logsDir, 'error.log'),
      level: 'error',
      maxsize: 10485760, // 10MB
      maxFiles: 5,
    }),
    // Write API requests to api.log
    new winston.transports.File({
      filename: path.join(logsDir, 'api.log'),
      maxsize: 10485760, // 10MB
      maxFiles: 5,
    }),
  ],
});

// Add console transport in development
if (process.env.NODE_ENV !== 'production') {
  logger.add(new winston.transports.Console({
    format: consoleFormat,
  }));
}

/**
 * Log API request
 * 
 * @param {Object} req - Express request object
 * @param {Object} res - Express response object
 * @param {number} responseTime - Response time in milliseconds
 */
function logApiRequest(req, res, responseTime) {
  const logData = {
    event_type: 'api_request',
    method: req.method,
    url: req.originalUrl || req.url,
    status_code: res.statusCode,
    response_time_ms: responseTime,
    ip: req.ip || req.connection.remoteAddress,
    user_agent: req.get('user-agent'),
    timestamp: new Date().toISOString(),
  };

  // Add request ID if available
  if (req.id) {
    logData.request_id = req.id;
  }

  // Add user ID if authenticated
  if (req.user && req.user.id) {
    logData.user_id = req.user.id;
  }

  // Log at appropriate level based on status code
  if (res.statusCode >= 500) {
    logger.error('API request failed', logData);
  } else if (res.statusCode >= 400) {
    logger.warn('API request error', logData);
  } else {
    logger.info('API request', logData);
  }
}

/**
 * Log prediction request
 * 
 * @param {string} patientId - Patient ID (hashed)
 * @param {Array<string>} modalities - List of modalities used
 * @param {string} fusionMode - Fusion mode (ensemble/late_fusion)
 * @param {string} requestId - Unique request ID
 */
function logPredictionRequest(patientId, modalities, fusionMode, requestId) {
  logger.info('Prediction request', {
    event_type: 'prediction_request',
    patient_id: patientId,
    modalities: modalities,
    fusion_mode: fusionMode,
    request_id: requestId,
    timestamp: new Date().toISOString(),
  });
}

/**
 * Log prediction result
 * 
 * @param {string} patientId - Patient ID (hashed)
 * @param {number} riskScore - Risk score (0-100)
 * @param {string} riskCategory - Risk category
 * @param {Array<string>} modalitiesUsed - Modalities used
 * @param {string} fusionMethod - Fusion method
 * @param {number} inferenceTime - Inference time in milliseconds
 * @param {string} requestId - Unique request ID
 */
function logPredictionResult(
  patientId,
  riskScore,
  riskCategory,
  modalitiesUsed,
  fusionMethod,
  inferenceTime,
  requestId
) {
  logger.info('Prediction result', {
    event_type: 'prediction_result',
    patient_id: patientId,
    risk_score: riskScore,
    risk_category: riskCategory,
    modalities_used: modalitiesUsed,
    fusion_method: fusionMethod,
    inference_time_ms: inferenceTime,
    request_id: requestId,
    timestamp: new Date().toISOString(),
  });
}

/**
 * Log error with context
 * 
 * @param {string} errorType - Type of error
 * @param {string} errorMessage - Error message
 * @param {Object} context - Additional context
 * @param {string} stackTrace - Stack trace
 * @param {string} requestId - Unique request ID
 */
function logError(errorType, errorMessage, context = {}, stackTrace = null, requestId = null) {
  const logData = {
    event_type: 'error',
    error_type: errorType,
    error_message: errorMessage,
    context: context,
    request_id: requestId,
    timestamp: new Date().toISOString(),
  };

  if (stackTrace) {
    logData.stack_trace = stackTrace;
  }

  logger.error('Error occurred', logData);
}

/**
 * Log ML service call
 * 
 * @param {string} endpoint - ML service endpoint
 * @param {number} responseTime - Response time in milliseconds
 * @param {boolean} success - Whether call succeeded
 * @param {string} error - Error message if failed
 */
function logMLServiceCall(endpoint, responseTime, success, error = null) {
  const logData = {
    event_type: 'ml_service_call',
    endpoint: endpoint,
    response_time_ms: responseTime,
    success: success,
    timestamp: new Date().toISOString(),
  };

  if (error) {
    logData.error = error;
  }

  if (success) {
    logger.info('ML service call', logData);
  } else {
    logger.error('ML service call failed', logData);
  }
}

/**
 * Express middleware for request logging
 */
function requestLoggingMiddleware(req, res, next) {
  const startTime = Date.now();

  // Generate request ID if not present
  if (!req.id) {
    req.id = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }

  // Log when response finishes
  res.on('finish', () => {
    const responseTime = Date.now() - startTime;
    logApiRequest(req, res, responseTime);
  });

  next();
}

/**
 * Express error logging middleware
 */
function errorLoggingMiddleware(err, req, res, next) {
  logError(
    err.name || 'UnknownError',
    err.message,
    {
      method: req.method,
      url: req.originalUrl || req.url,
      body: req.body,
    },
    err.stack,
    req.id
  );

  next(err);
}

module.exports = {
  logger,
  logApiRequest,
  logPredictionRequest,
  logPredictionResult,
  logError,
  logMLServiceCall,
  requestLoggingMiddleware,
  errorLoggingMiddleware,
};

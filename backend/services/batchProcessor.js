/**
 * Batch Processor Service
 *
 * Handles batch processing of multiple tomato leaf images with controlled
 * concurrency, per-image timeout, partial success, and batch grouping.
 */

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const axios = require('axios');
const mongoose = require('mongoose');
const pLimitModule = require('p-limit');

const TomatoDiagnosis = require('../models/TomatoDiagnosis');
const { logger } = require('../logging/winston_logger');
const {
  recordBatchDiagnosis,
  recordMLServiceCall
} = require('../monitoring/prometheus_metrics');

const pLimit = pLimitModule.default || pLimitModule;

function isDatabaseConnected() {
  return mongoose.connection.readyState === 1;
}

function normalizeSeverity(severity) {
  if (!severity) return null;

  return {
    severity: severity.severity || 'unknown',
    severityVi: severity.severity_vi || severity.severityVi || 'Chưa xác định',
    severityEn: severity.severity_en || severity.severityEn || 'Unknown',
    severityLevel: typeof severity.severity_level === 'number'
      ? severity.severity_level
      : (typeof severity.severityLevel === 'number' ? severity.severityLevel : -1),
    severityColor: severity.severity_color || severity.severityColor || '#6b7280',
    affectedPercentage: typeof severity.affected_percentage === 'number'
      ? severity.affected_percentage
      : (typeof severity.affectedPercentage === 'number' ? severity.affectedPercentage : 0),
    maxActivation: typeof severity.max_activation === 'number'
      ? severity.max_activation
      : (typeof severity.maxActivation === 'number' ? severity.maxActivation : null),
    meanActivation: typeof severity.mean_activation === 'number'
      ? severity.mean_activation
      : (typeof severity.meanActivation === 'number' ? severity.meanActivation : null)
  };
}

function normalizeWarnings(warnings) {
  if (!Array.isArray(warnings)) return [];

  return warnings.map(warning => {
    if (typeof warning === 'string') {
      return { level: 'MEDIUM', type: 'WARNING', message: warning };
    }
    return warning;
  });
}

class BatchProcessor {
  constructor() {
    this.concurrencyLimit = parseInt(process.env.BATCH_CONCURRENCY_LIMIT, 10) || 3;
    this.imageTimeout = parseInt(process.env.IMAGE_TIMEOUT_MS, 10) || 30000;
    this.batchTimeout = parseInt(process.env.BATCH_TIMEOUT_MS, 10) || 120000;
    this.mlServiceUrl = process.env.ML_SERVICE_URL || 'http://localhost:7000';
  }

  generateBatchId() {
    return crypto.randomUUID();
  }

  getErrorCode(error) {
    if (error.code === 'BATCH_TIMEOUT') return 'BATCH_TIMEOUT';
    if (error.code === 'ML_SERVICE_TIMEOUT') return 'ML_SERVICE_TIMEOUT';

    if (error.response) {
      const status = error.response.status;
      const dataCode = error.response.data?.code;
      if (dataCode) return dataCode;
      if (status === 400 || status === 422) return 'INVALID_IMAGE';
      if (status === 500) return 'ML_SERVICE_ERROR';
      if (status === 503) return 'ML_SERVICE_UNAVAILABLE';
    }

    if (error.code === 'ECONNABORTED' || error.message?.toLowerCase().includes('timeout')) {
      return 'ML_SERVICE_TIMEOUT';
    }

    if (error.code === 'ECONNREFUSED' || error.code === 'ENOTFOUND') {
      return 'ML_SERVICE_UNREACHABLE';
    }

    if (error.code === 'ENOENT') return 'FILE_NOT_FOUND';
    if (error.code === 'EACCES') return 'FILE_PERMISSION_DENIED';
    if (error.code === 'ENOSPC') return 'DISK_FULL';
    if (error.name === 'MongoError' || error.name === 'MongoServerError') return 'DATABASE_ERROR';
    if (error.name === 'ValidationError') return 'VALIDATION_ERROR';

    return 'PROCESSING_ERROR';
  }

  getErrorMessage(error) {
    const errorCode = this.getErrorCode(error);
    const errorMessages = {
      BATCH_TIMEOUT: 'Batch vượt quá thời gian xử lý',
      INVALID_IMAGE: 'Ảnh không hợp lệ hoặc không thể xử lý',
      NOT_TOMATO_LEAF: 'Ảnh không phù hợp, vui lòng tải ảnh lá cà chua',
      OUT_OF_DISTRIBUTION: 'Mô hình không xác nhận được đây là lá cà chua',
      ML_SERVICE_ERROR: 'Lỗi khi phân tích ảnh',
      ML_SERVICE_UNAVAILABLE: 'Dịch vụ phân tích tạm thời không khả dụng',
      ML_SERVICE_UNREACHABLE: 'Không thể kết nối đến dịch vụ phân tích',
      ML_SERVICE_TIMEOUT: 'Quá thời gian xử lý ảnh',
      FILE_NOT_FOUND: 'Không tìm thấy file ảnh',
      FILE_PERMISSION_DENIED: 'Không có quyền truy cập file',
      DISK_FULL: 'Không đủ dung lượng lưu trữ',
      DATABASE_ERROR: 'Lỗi khi lưu kết quả',
      VALIDATION_ERROR: 'Dữ liệu không hợp lệ',
      PROCESSING_ERROR: 'Lỗi không xác định khi xử lý ảnh'
    };

    return errorMessages[errorCode] || 'Lỗi không xác định';
  }

  formatDiagnosisData(diagnosis, mlResult = {}) {
    return {
      diagnosisId: diagnosis?._id ? diagnosis._id.toString() : null,
      diagnosis: {
        diseaseClass: diagnosis.diseaseClass,
        diseaseNameVi: diagnosis.diseaseNameVi,
        diseaseNameEn: diagnosis.diseaseNameEn,
        confidence: diagnosis.confidence,
        rawConfidence: diagnosis.rawConfidence,
        isReliable: diagnosis.isReliable,
        top3Predictions: diagnosis.top3Predictions || [],
        severity: diagnosis.severity || null
      },
      image: diagnosis.originalImagePath,
      heatmap: diagnosis.heatmapImagePath || null,
      overlay: diagnosis.overlayImagePath || null,
      recommendation: diagnosis.recommendation || null,
      severity: diagnosis.severity || null,
      warnings: diagnosis.warnings || [],
      oodDetection: diagnosis.oodDetection || null,
      qualityCheck: diagnosis.qualityCheck || null,
      calibration: diagnosis.calibration || null,
      performance: {
        processing_time_s: mlResult.processing_time || mlResult.processing_time_s || 0,
        total_time_ms: diagnosis.processingTime || null
      }
    };
  }

  async processBatch(files, userId) {
    if (!Array.isArray(files) || files.length === 0) {
      const error = new Error('Batch must contain at least one image');
      error.code = 'MISSING_IMAGES';
      throw error;
    }

    const startTime = Date.now();
    const batchId = this.generateBatchId();
    const results = new Array(files.length);
    let timedOut = false;
    let timeoutId = null;

    logger.info(`Starting batch ${batchId} with ${files.length} images`, {
      batchId,
      userId,
      total: files.length,
      concurrencyLimit: this.concurrencyLimit
    });

    const limit = pLimit(this.concurrencyLimit);
    const tasks = files.map((file, index) => limit(async () => {
      if (timedOut) {
        results[index] = this.buildTimeoutResult(file, index);
        return results[index];
      }

      const result = await this.processImage(
        file,
        userId,
        batchId,
        file.batchIndex ?? index
      );
      results[index] = result;
      return result;
    }));

    const timeoutPromise = new Promise(resolve => {
      timeoutId = setTimeout(() => {
        timedOut = true;
        resolve('BATCH_TIMEOUT');
      }, this.batchTimeout);
    });

    const completed = await Promise.race([
      Promise.allSettled(tasks),
      timeoutPromise
    ]);

    if (timeoutId) {
      clearTimeout(timeoutId);
    }

    if (completed === 'BATCH_TIMEOUT') {
      logger.warn(`Batch ${batchId} timed out after ${this.batchTimeout}ms`);
      for (let index = 0; index < files.length; index += 1) {
        if (!results[index]) {
          results[index] = this.buildTimeoutResult(files[index], index);
        }
      }
    } else {
      completed.forEach((settled, index) => {
        if (!results[index]) {
          results[index] = settled.status === 'fulfilled'
            ? settled.value
            : this.buildErrorResult(files[index], index, settled.reason);
        }
      });
    }

    const response = this.buildBatchResponse(batchId, files, results, startTime);
    recordBatchDiagnosis({
      success: response.success,
      total: response.summary.total,
      successful: response.summary.successful,
      failed: response.summary.failed,
      durationSeconds: response.summary.processingTimeMs / 1000
    });

    logger.info(`Batch ${batchId} completed`, response.summary);
    return response;
  }

  async processImage(file, userId, batchId, index) {
    const startTime = Date.now();

    try {
      logger.info(`[Batch ${batchId}] Processing image ${index + 1}: ${file.originalname}`);
      const savedImage = this.saveImage(file, batchId, index);
      const mlStartTime = Date.now();
      const mlResult = await this.callMLServiceWithTimeout(savedImage.filepath);
      const mlDuration = (Date.now() - mlStartTime) / 1000;
      recordMLServiceCall('/api/classify', true, mlDuration);

      if (!mlResult.success) {
        const error = new Error(mlResult.details || mlResult.error || 'ML service returned an unsuccessful response');
        error.response = { status: 500, data: mlResult };
        throw error;
      }

      const visualPaths = this.copyVisualizationOutputs(mlResult);
      const diagnosis = await this.saveDiagnosisRecord(
        mlResult,
        userId,
        batchId,
        savedImage.relativePath,
        visualPaths,
        Date.now() - startTime
      );

      logger.info(`[Batch ${batchId}] Image ${index + 1} succeeded in ${Date.now() - startTime}ms`);

      return {
        filename: file.originalname,
        index,
        status: 'success',
        data: this.formatDiagnosisData(diagnosis, mlResult)
      };
    } catch (error) {
      recordMLServiceCall('/api/classify', false, (Date.now() - startTime) / 1000);
      logger.error(`[Batch ${batchId}] Image ${index + 1} failed: ${error.message}`);
      return this.buildErrorResult(file, index, error);
    }
  }

  async callMLServiceWithTimeout(filepath) {
    try {
      const response = await axios.post(
        `${this.mlServiceUrl}/api/classify`,
        { image_path: filepath },
        {
          headers: { 'Content-Type': 'application/json' },
          timeout: this.imageTimeout
        }
      );
      return response.data;
    } catch (error) {
      if (error.code === 'ECONNABORTED') {
        error.code = 'ML_SERVICE_TIMEOUT';
      }
      throw error;
    }
  }

  buildBatchResponse(batchId, files, results, startTime) {
    const normalizedResults = results.map((result, index) => (
      result || this.buildTimeoutResult(files[index], index)
    ));
    const successful = normalizedResults.filter(result => result.status === 'success').length;
    const failed = normalizedResults.length - successful;
    const processingTimeMs = Date.now() - startTime;

    return {
      success: successful > 0,
      batchId,
      timestamp: new Date().toISOString(),
      summary: {
        total: normalizedResults.length,
        successful,
        failed,
        processingTimeMs
      },
      results: normalizedResults
    };
  }

  buildErrorResult(file, index, error) {
    const code = this.getErrorCode(error);
    const responseData = error.response?.data || {};

    return {
      filename: file?.originalname || `image_${index + 1}`,
      index,
      status: 'error',
      error: {
        code,
        message: responseData.details || responseData.error || this.getErrorMessage(error),
        details: error.message || responseData.details || null
      }
    };
  }

  buildTimeoutResult(file, index) {
    return {
      filename: file?.originalname || `image_${index + 1}`,
      index,
      status: 'error',
      error: {
        code: 'BATCH_TIMEOUT',
        message: 'Batch vượt quá thời gian xử lý',
        details: `Image ${index + 1} was not completed before ${this.batchTimeout}ms`
      }
    };
  }

  saveImage(file, batchId, index) {
    const uploadsDir = path.join(__dirname, '../uploads/tomato_images');
    fs.mkdirSync(uploadsDir, { recursive: true });

    const ext = path.extname(file.originalname || '.jpg') || '.jpg';
    const safeBatchId = String(batchId).replace(/[^a-zA-Z0-9-]/g, '');
    const filename = `${Date.now()}_${safeBatchId}_${index + 1}${ext}`;
    const filepath = path.join(uploadsDir, filename);
    fs.writeFileSync(filepath, file.buffer);

    return {
      filepath,
      filename,
      relativePath: `/uploads/tomato_images/${filename}`
    };
  }

  copyVisualizationOutputs(mlResult) {
    const heatmapsDir = path.join(__dirname, '../uploads/tomato_heatmaps');
    fs.mkdirSync(heatmapsDir, { recursive: true });

    const copyIfExists = sourcePath => {
      if (!sourcePath || !fs.existsSync(sourcePath)) return null;
      const filename = path.basename(sourcePath);
      fs.copyFileSync(sourcePath, path.join(heatmapsDir, filename));
      return `/uploads/tomato_heatmaps/${filename}`;
    };

    return {
      heatmapPath: copyIfExists(mlResult.heatmap_path),
      overlayPath: copyIfExists(mlResult.heatmap_overlay_path)
    };
  }

  async saveDiagnosisRecord(mlResult, userId, batchId, relativePath, visualPaths, processingTime) {
    const severity = normalizeSeverity(mlResult.severity);
    const fallbackDiagnosis = this.buildUnsavedDiagnosis(
      mlResult,
      userId,
      batchId,
      relativePath,
      visualPaths,
      severity,
      processingTime
    );

    if (!isDatabaseConnected()) {
      logger.warn(`[Batch ${batchId}] Database disconnected; returning unsaved diagnosis`);
      return fallbackDiagnosis;
    }

    const diagnosisData = {
      ...fallbackDiagnosis,
      _id: undefined
    };

    return TomatoDiagnosis.create(diagnosisData);
  }

  buildUnsavedDiagnosis(mlResult, userId, batchId, relativePath, visualPaths, severity, processingTime) {
    const top3 = mlResult.top3_predictions || [];
    const recommendation = mlResult.recommendation || null;
    const oodDetection = mlResult.ood_detection || {};
    const qualityCheck = mlResult.quality_check || {};

    return {
      _id: null,
      userId: userId || 'anonymous',
      batchId,
      diseaseClass: mlResult.disease_class,
      diseaseNameVi: mlResult.disease_name_vi,
      diseaseNameEn: mlResult.disease_name_en,
      confidence: mlResult.confidence,
      rawConfidence: mlResult.raw_confidence || mlResult.confidence,
      isReliable: mlResult.is_reliable !== undefined ? mlResult.is_reliable : true,
      top3Predictions: top3.map(prediction => ({
        class: prediction.class,
        nameVi: prediction.name_vi || prediction.nameVi,
        nameEn: prediction.name_en || prediction.nameEn,
        confidence: prediction.confidence,
        evidenceSource: prediction.evidence_source || 'detector'
      })),
      originalImagePath: relativePath,
      heatmapImagePath: visualPaths.heatmapPath,
      overlayImagePath: visualPaths.overlayPath,
      recommendation: recommendation ? {
        nameVi: recommendation.name_vi || recommendation.nameVi,
        nameEn: recommendation.name_en || recommendation.nameEn,
        symptoms: recommendation.symptoms,
        cause: recommendation.cause,
        treatment: recommendation.treatment,
        prevention: recommendation.prevention
      } : null,
      severity,
      warnings: normalizeWarnings(mlResult.warnings),
      oodDetection: {
        isOod: oodDetection.is_ood || false,
        confidenceLevel: oodDetection.confidence_level || 'HIGH',
        oodScore: oodDetection.ood_score || 0.0,
        action: oodDetection.action || 'ACCEPT'
      },
      qualityCheck: {
        overallQuality: qualityCheck.overall_quality || 'GOOD',
        qualityScore: qualityCheck.quality_score || 1.0,
        action: qualityCheck.action || 'ACCEPT',
        issues: qualityCheck.issues || []
      },
      calibration: mlResult.calibration || {},
      processingTime,
      mlServiceVersion: '1.0.0'
    };
  }
}

module.exports = new BatchProcessor();

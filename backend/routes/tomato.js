/**
 * Tomato Disease Detection Routes
 * 
 * API endpoints cho chẩn đoán bệnh cây cà chua
 */

const express = require('express');
const router = express.Router();
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const mongoose = require('mongoose');
const { spawn } = require('child_process');

// Import models
const TomatoDiagnosis = require('../models/TomatoDiagnosis');
const TomatoRecommendation = require('../models/TomatoRecommendation');
const fallbackRecommendations = require('../../ml_service/tomato/data/recommendations.json');

// Import logger
const { logger } = require('../logging/winston_logger');

// Import metrics
const {
  recordApiRequest,
  recordMLServiceCall
} = require('../monitoring/prometheus_metrics');

// Import auth middleware
const { optionalAuth } = require('../middleware/auth');
const batchProcessor = require('../services/batchProcessor');
const { validateBatchSize } = require('../utils/validators');

const isDatabaseConnected = () => mongoose.connection.readyState === 1;

function resolveRequestUserId(req) {
  const authUserId = req.userId && req.userId !== 'anonymous' ? String(req.userId).trim() : '';
  const queryUserId = typeof req.query?.userId === 'string' ? req.query.userId.trim() : '';
  const bodyUserId = typeof req.body?.userId === 'string' ? req.body.userId.trim() : '';

  return authUserId || queryUserId || bodyUserId || 'anonymous';
}

function canAccessRequestedUser(req, requestedUserId) {
  const authUserId = req.userId && req.userId !== 'anonymous' ? String(req.userId).trim() : '';
  const targetUserId = String(requestedUserId || '').trim();

  if (authUserId) {
    return authUserId === targetUserId;
  }

  return targetUserId === 'anonymous';
}

function getFallbackRecommendations() {
  return Object.entries(fallbackRecommendations).map(([diseaseClass, recommendation]) => ({
    diseaseClass,
    ...recommendation
  }));
}

function getFallbackRecommendation(diseaseClass) {
  const recommendation = fallbackRecommendations[diseaseClass];
  return recommendation ? { diseaseClass, ...recommendation } : null;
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

function isAllowedImageFile(file) {
  const allowedExt = /jpeg|jpg|png/;
  const extname = allowedExt.test(path.extname(file.originalname || '').toLowerCase());
  const mimetype = allowedExt.test(file.mimetype || '');
  return extname && mimetype;
}

function buildValidationResult(file, index, code, message, details = null) {
  return {
    filename: file?.originalname || `image_${index + 1}`,
    index,
    status: 'error',
    error: {
      code,
      message,
      details
    }
  };
}

function formatBatchSummary(diagnoses) {
  return {
    total: diagnoses.length,
    successful: diagnoses.length,
    failed: 0
  };
}

// ========== File Upload Configuration ==========

// Configure multer for memory storage (validate before saving)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 10 * 1024 * 1024 // 10MB limit
  },
  fileFilter: (req, file, cb) => {
    // Accept only images
    const allowedTypes = /jpeg|jpg|png/;
    const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
    const mimetype = allowedTypes.test(file.mimetype);
    
    if (extname && mimetype) {
      return cb(null, true);
    } else {
      cb(new Error('Chỉ chấp nhận file ảnh JPG, JPEG, hoặc PNG'));
    }
  }
});

const batchUpload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 100 * 1024 * 1024,
    files: 20
  }
});

// ========== Helper Functions ==========

/**
 * Call Python ML service for tomato disease diagnosis
 */
async function callMLService(imagePath) {
  const mlServiceUrl = process.env.ML_SERVICE_URL || 'http://localhost:7000';
  
  try {
    // Use node-fetch or axios to call ML service
    const axios = require('axios');
    
    const response = await axios.post(`${mlServiceUrl}/api/classify`, {
      image_path: imagePath
    }, {
      headers: {
        'Content-Type': 'application/json'
      },
      timeout: 30000
    });
    
    return response.data;
    
  } catch (error) {
    if (error.response) {
      const mlError = new Error(
        error.response.data?.details ||
        error.response.data?.error ||
        `ML service error: ${error.response.status}`
      );
      mlError.status = error.response.status;
      mlError.data = error.response.data;
      throw mlError;
    } else if (error.request) {
      // Request was made but no response
      throw new Error('ML service not responding');
    } else {
      // Error setting up request
      throw new Error(`Request error: ${error.message}`);
    }
  }
}

/**
 * Save uploaded image to disk
 */
function saveImage(buffer, originalName) {
  const uploadsDir = path.join(__dirname, '../uploads/tomato_images');
  if (!fs.existsSync(uploadsDir)) {
    fs.mkdirSync(uploadsDir, { recursive: true });
  }
  
  const timestamp = Date.now();
  const ext = path.extname(originalName);
  const filename = `${timestamp}${ext}`;
  const filepath = path.join(uploadsDir, filename);
  
  fs.writeFileSync(filepath, buffer);
  
  return {
    filepath,
    filename,
    relativePath: `/uploads/tomato_images/${filename}`
  };
}

// ========== API Endpoints ==========

/**
 * POST /api/tomato/diagnose
 * 
 * Chẩn đoán bệnh cà chua từ ảnh lá
 * 
 * Input:
 * - image: File ảnh lá cà chua (JPG, PNG)
 * - userId: ID người dùng (optional)
 * 
 * Output:
 * - diagnosis: Kết quả chẩn đoán
 * - heatmap: Đường dẫn Grad-CAM heatmap
 * - recommendation: Khuyến nghị điều trị
 * - performance: Metrics hiệu suất
 */
router.post('/diagnose', optionalAuth, upload.single('image'), async (req, res) => {
  const startTime = Date.now();
  
  try {
    logger.info('→ Tomato diagnosis request received');
    
    // Validate image
    if (!req.file) {
      const duration = (Date.now() - startTime) / 1000;
      recordApiRequest('POST', '/api/tomato/diagnose', 400, duration);
      
      return res.status(400).json({
        success: false,
        error: {
          code: 'MISSING_IMAGE',
          message: 'Vui lòng tải lên ảnh lá cà chua',
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Authenticated users always own their diagnoses; guests may provide a manual ID.
    const userId = resolveRequestUserId(req);
    
    // Save image to disk
    const { filepath, filename, relativePath } = saveImage(req.file.buffer, req.file.originalname);
    logger.info(`✓ Image saved: ${filename}`);
    
    // Call ML service
    logger.info('→ Calling ML service...');
    const mlStartTime = Date.now();
    
    let mlResult;
    try {
      mlResult = await callMLService(filepath);
      const mlDuration = (Date.now() - mlStartTime) / 1000;
      recordMLServiceCall('/api/classify', true, mlDuration);
      
      logger.info(`✓ ML service responded in ${mlDuration.toFixed(2)}s`);
    } catch (mlError) {
      logger.error('ML service error:', mlError);
      const duration = (Date.now() - startTime) / 1000;
      const rejectionStatus = mlError.status === 422 ? 422 : 500;
      recordApiRequest('POST', '/api/tomato/diagnose', rejectionStatus, duration);
      recordMLServiceCall('/api/classify', false, (Date.now() - mlStartTime) / 1000);

      if (rejectionStatus === 422) {
        try {
          fs.unlinkSync(filepath);
        } catch (cleanupError) {
          logger.warn(`Could not remove rejected upload ${filename}: ${cleanupError.message}`);
        }

        return res.status(422).json({
          success: false,
          error: {
            code: mlError.data?.code || 'NOT_TOMATO_LEAF',
            message: mlError.data?.details || mlError.message,
            timestamp: new Date().toISOString()
          },
          oodDetection: mlError.data?.ood_detection || {
            is_ood: true,
            action: 'REJECT'
          }
        });
      }
      
      return res.status(500).json({
        success: false,
        error: {
          code: 'ML_SERVICE_ERROR',
          message: 'Lỗi khi gọi ML service',
          details: mlError.message,
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Check ML service response
    if (!mlResult.success) {
      logger.error('ML service returned error:', mlResult.error);
      const duration = (Date.now() - startTime) / 1000;
      recordApiRequest('POST', '/api/tomato/diagnose', 500, duration);
      
      return res.status(500).json({
        success: false,
        error: {
          code: 'INFERENCE_ERROR',
          message: 'Lỗi khi phân tích ảnh',
          details: mlResult.error,
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Extract results
    const diseaseClass = mlResult.disease_class;
    const diseaseNameVi = mlResult.disease_name_vi;
    const diseaseNameEn = mlResult.disease_name_en;
    const confidence = mlResult.confidence;  // Calibrated confidence
    const rawConfidence = mlResult.raw_confidence || confidence;
    const isReliable = mlResult.is_reliable !== undefined ? mlResult.is_reliable : true;
    const top3 = mlResult.top3_predictions || [];
    let heatmapPath = mlResult.heatmap_path || null;
    let overlayPath = mlResult.heatmap_overlay_path || null;
    
    // Copy heatmap and overlay to uploads directory so frontend can access them
    const heatmapsDir = path.join(__dirname, '../uploads/tomato_heatmaps');
    if (!fs.existsSync(heatmapsDir)) {
      fs.mkdirSync(heatmapsDir, { recursive: true });
    }
    
    if (heatmapPath && fs.existsSync(heatmapPath)) {
      const heatmapFilename = path.basename(heatmapPath);
      fs.copyFileSync(heatmapPath, path.join(heatmapsDir, heatmapFilename));
      heatmapPath = `/uploads/tomato_heatmaps/${heatmapFilename}`;
    }
    
    if (overlayPath && fs.existsSync(overlayPath)) {
      const overlayFilename = path.basename(overlayPath);
      fs.copyFileSync(overlayPath, path.join(heatmapsDir, overlayFilename));
      overlayPath = `/uploads/tomato_heatmaps/${overlayFilename}`;
    }
    
    const recommendation = mlResult.recommendation || null;
    const processingTime = mlResult.processing_time || 0;
    const warnings = mlResult.warnings || [];
    const oodDetection = mlResult.ood_detection || {};
    const qualityCheck = mlResult.quality_check || {};
    const calibration = mlResult.calibration || {};
    const severity = normalizeSeverity(mlResult.severity);
    
    // Save to database (only for authenticated users)
    let savedDiagnosis = null;
    if (userId === 'anonymous') {
      logger.info('Guest user; skipping diagnosis persistence');
    } else if (!isDatabaseConnected()) {
      logger.warn('Database disconnected; skipping diagnosis persistence');
    } else {
    try {
      const diagnosisData = {
        userId,
        diseaseClass: diseaseClass,
        diseaseNameVi: diseaseNameVi,
        diseaseNameEn: diseaseNameEn,
        confidence: confidence,
        rawConfidence: rawConfidence,
        isReliable: isReliable,
        top3Predictions: top3.map(p => ({
          class: p.class,
          nameVi: p.name_vi,
          nameEn: p.name_en,
          confidence: p.confidence,
          evidenceSource: p.evidence_source || 'detector'
        })),
        originalImagePath: relativePath,
        heatmapImagePath: heatmapPath,
        overlayImagePath: overlayPath,
        recommendation: recommendation ? {
          nameVi: recommendation.name_vi || recommendation.nameVi,
          nameEn: recommendation.name_en || recommendation.nameEn,
          symptoms: recommendation.symptoms,
          cause: recommendation.cause,
          treatment: recommendation.treatment,
          prevention: recommendation.prevention
        } : null,
        severity: severity,
        warnings: warnings,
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
        calibration: calibration,
        processingTime: Date.now() - startTime,
        mlServiceVersion: '1.0.0'
      };
      
      savedDiagnosis = await TomatoDiagnosis.create(diagnosisData);
      logger.info(`✓ Diagnosis saved to database: ${savedDiagnosis._id}`);
      
    } catch (dbError) {
      logger.error('Database save error:', dbError);
      // Continue without saving (graceful degradation)
    }
    }
    
    // Calculate total time
    const totalTime = Date.now() - startTime;
    
    // Return response
    const response = {
      success: true,
      diagnosisId: savedDiagnosis ? savedDiagnosis._id : null,
      timestamp: new Date().toISOString(),
      diagnosis: {
        diseaseClass: diseaseClass,
        diseaseNameVi: diseaseNameVi,
        diseaseNameEn: diseaseNameEn,
        confidence: confidence,
        rawConfidence: rawConfidence,
        isReliable: isReliable,
        top3Predictions: top3,
        severity: severity
      },
      heatmap: heatmapPath,
      overlay: overlayPath,
      recommendation: recommendation,
      severity: severity,
      warnings: warnings,
      oodDetection: oodDetection,
      qualityCheck: qualityCheck,
      calibration: calibration,
      performance: {
        processing_time_s: processingTime,
        total_time_ms: totalTime
      }
    };
    
    logger.info(`✓ Diagnosis complete: ${diseaseNameVi} (${confidence}% calibrated, ${rawConfidence}% raw)`);
    if (!isReliable) {
      logger.warn(`⚠️ Diagnosis marked as UNRELIABLE - ${warnings.length} warnings`);
    }
    const duration = (Date.now() - startTime) / 1000;
    recordApiRequest('POST', '/api/tomato/diagnose', 200, duration);
    
    res.json(response);
    
  } catch (err) {
    logger.error('Unhandled error in /diagnose:', err);
    const duration = (Date.now() - startTime) / 1000;
    recordApiRequest('POST', '/api/tomato/diagnose', 500, duration);
    
    res.status(500).json({
      success: false,
      error: {
        code: 'INTERNAL_ERROR',
        message: 'Lỗi server nội bộ',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * POST /api/tomato/diagnose-batch
 *
 * Chẩn đoán hàng loạt 1-10 ảnh lá cà chua.
 */
router.post('/diagnose-batch', optionalAuth, (req, res, next) => {
  batchUpload.array('images', 20)(req, res, (err) => {
    if (!err) return next();

    const duration = 0;
    recordApiRequest('POST', '/api/tomato/diagnose-batch', 400, duration);

    if (err instanceof multer.MulterError) {
      const code = err.code === 'LIMIT_FILE_SIZE'
        ? 'BATCH_SIZE_EXCEEDED'
        : (err.code === 'LIMIT_FILE_COUNT' ? 'TOO_MANY_IMAGES' : 'UPLOAD_ERROR');
      return res.status(400).json({
        success: false,
        error: {
          code,
          message: err.message,
          timestamp: new Date().toISOString()
        }
      });
    }

    return res.status(400).json({
      success: false,
      error: {
        code: 'UPLOAD_ERROR',
        message: err.message,
        timestamp: new Date().toISOString()
      }
    });
  });
}, async (req, res) => {
  const startTime = Date.now();

  try {
    const files = req.files || [];
    const userId = resolveRequestUserId(req);
    const batchValidation = validateBatchSize(files);

    if (!batchValidation.valid && batchValidation.errors.some(error => (
      error.code === 'MISSING_IMAGES' ||
      error.code === 'TOO_MANY_IMAGES' ||
      error.code === 'BATCH_SIZE_EXCEEDED'
    ))) {
      const duration = (Date.now() - startTime) / 1000;
      recordApiRequest('POST', '/api/tomato/diagnose-batch', 400, duration);

      return res.status(400).json({
        success: false,
        error: {
          code: batchValidation.errors[0].code,
          message: batchValidation.errors[0].message,
          details: batchValidation.errors,
          timestamp: new Date().toISOString()
        }
      });
    }

    const validFiles = [];
    const invalidResults = [];
    const sizeErrorsByFile = new Map(
      batchValidation.errors
        .filter(error => error.file)
        .map(error => [error.file, error])
    );

    files.forEach((file, index) => {
      const sizeError = sizeErrorsByFile.get(file.originalname);
      if (sizeError) {
        invalidResults.push(buildValidationResult(
          file,
          index,
          sizeError.code,
          sizeError.message
        ));
        return;
      }

      if (!isAllowedImageFile(file)) {
        invalidResults.push(buildValidationResult(
          file,
          index,
          'INVALID_FORMAT',
          'Chỉ chấp nhận file ảnh JPG, JPEG, hoặc PNG'
        ));
        return;
      }

      file.batchIndex = index;
      validFiles.push(file);
    });

    if (validFiles.length === 0) {
      const duration = (Date.now() - startTime) / 1000;
      recordApiRequest('POST', '/api/tomato/diagnose-batch', 400, duration);

      return res.status(400).json({
        success: false,
        error: {
          code: 'ALL_IMAGES_INVALID',
          message: 'Tất cả ảnh trong batch không hợp lệ',
          details: invalidResults,
          timestamp: new Date().toISOString()
        },
        results: invalidResults
      });
    }

    const batchResult = await batchProcessor.processBatch(validFiles, userId);
    const mergedResults = [...batchResult.results, ...invalidResults]
      .sort((a, b) => (a.index || 0) - (b.index || 0));
    const successful = mergedResults.filter(result => result.status === 'success').length;
    const failed = mergedResults.length - successful;

    batchResult.results = mergedResults;
    batchResult.success = successful > 0;
    batchResult.summary = {
      ...batchResult.summary,
      total: mergedResults.length,
      successful,
      failed,
      validationFailed: invalidResults.length
    };

    const duration = (Date.now() - startTime) / 1000;
    recordApiRequest('POST', '/api/tomato/diagnose-batch', 200, duration);

    return res.status(200).json(batchResult);
  } catch (err) {
    logger.error('Unhandled error in /diagnose-batch:', err);
    const duration = (Date.now() - startTime) / 1000;
    recordApiRequest('POST', '/api/tomato/diagnose-batch', 500, duration);

    return res.status(500).json({
      success: false,
      error: {
        code: 'INTERNAL_ERROR',
        message: 'Lỗi server khi xử lý batch',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/batch-history/:userId
 *
 * Lấy danh sách batch diagnosis đã lưu của một user.
 */
router.get('/batch-history/:userId', async (req, res) => {
  try {
    const { userId } = req.params;
    const page = Math.max(1, parseInt(req.query.page || '1', 10));
    const limit = Math.min(50, Math.max(1, parseInt(req.query.limit || '10', 10)));
    const skip = (page - 1) * limit;

    if (!isDatabaseConnected()) {
      return res.json({
        success: true,
        data: [],
        batches: [],
        pagination: { page, limit, total: 0, pages: 0 },
        warning: 'Database disconnected; returning empty batch history'
      });
    }

    const match = { userId, batchId: { $ne: null } };
    const [batches, totalGroups] = await Promise.all([
      TomatoDiagnosis.aggregate([
        { $match: match },
        { $sort: { timestamp: -1 } },
        {
          $group: {
            _id: '$batchId',
            batchId: { $first: '$batchId' },
            timestamp: { $first: '$timestamp' },
            total: { $sum: 1 },
            successful: { $sum: 1 },
            failed: { $sum: 0 },
            diagnoses: { $push: '$$ROOT' }
          }
        },
        { $sort: { timestamp: -1 } },
        { $skip: skip },
        { $limit: limit }
      ]),
      TomatoDiagnosis.aggregate([
        { $match: match },
        { $group: { _id: '$batchId' } },
        { $count: 'total' }
      ])
    ]);

    const total = totalGroups[0]?.total || 0;

    return res.json({
      success: true,
      data: batches,
      batches,
      pagination: {
        page,
        limit,
        total,
        pages: Math.ceil(total / limit)
      }
    });
  } catch (err) {
    logger.error('Error fetching batch history:', err);
    return res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy lịch sử batch',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/batch/:batchId
 *
 * Lấy chi tiết tất cả diagnosis trong một batch.
 */
router.get('/batch/:batchId', async (req, res) => {
  try {
    const { batchId } = req.params;
    const requestUserId = resolveRequestUserId(req);

    if (!isDatabaseConnected()) {
      return res.status(404).json({
        success: false,
        error: {
          code: 'BATCH_NOT_FOUND',
          message: 'Không tìm thấy batch',
          timestamp: new Date().toISOString()
        },
        warning: 'Database disconnected'
      });
    }

    const diagnoses = await TomatoDiagnosis.find({ batchId })
      .sort({ timestamp: 1 })
      .lean();

    if (!diagnoses.length) {
      return res.status(404).json({
        success: false,
        error: {
          code: 'BATCH_NOT_FOUND',
          message: 'Không tìm thấy batch',
          timestamp: new Date().toISOString()
        }
      });
    }

    const ownerUserId = diagnoses[0].userId;
    if (ownerUserId !== requestUserId) {
      if (ownerUserId !== 'anonymous' || requestUserId !== 'anonymous') {
        return res.status(403).json({
          success: false,
          error: {
            code: 'FORBIDDEN',
            message: 'Bạn không có quyền xem batch này',
            timestamp: new Date().toISOString()
          }
        });
      }
    }

    return res.json({
      success: true,
      data: {
        batchId,
        timestamp: diagnoses[0].timestamp,
        summary: formatBatchSummary(diagnoses),
        diagnoses
      },
      batch: {
        batchId,
        timestamp: diagnoses[0].timestamp,
        summary: formatBatchSummary(diagnoses),
        diagnoses
      }
    });
  } catch (err) {
    logger.error('Error fetching batch details:', err);
    return res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy chi tiết batch',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/history/:userId
 * 
 * Lấy lịch sử chẩn đoán của người dùng
 * 
 * Query params:
 * - page: Trang (default: 1)
 * - limit: Số lượng mỗi trang (default: 10)
 * - diseaseClass: Lọc theo loại bệnh (optional)
 */
router.get('/history/:userId', optionalAuth, async (req, res) => {
  try {
    const requestedUserId = req.params.userId;
    const userId = resolveRequestUserId(req);
    const { page = 1, limit = 10, diseaseClass } = req.query;

    if (!canAccessRequestedUser(req, requestedUserId)) {
      return res.status(403).json({
        success: false,
        error: {
          code: 'FORBIDDEN',
          message: 'Ban khong co quyen xem lich su chan doan nay',
          timestamp: new Date().toISOString()
        }
      });
    }

    if (!isDatabaseConnected()) {
      return res.json({
        success: true,
        data: [],
        diagnoses: [],
        pagination: {
          page: parseInt(page),
          currentPage: parseInt(page),
          limit: parseInt(limit),
          total: 0,
          totalItems: 0,
          pages: 0,
          totalPages: 0
        },
        warning: 'Database disconnected; returning empty history'
      });
    }
    
    const options = {
      page: parseInt(page),
      limit: parseInt(limit),
      diseaseClass: diseaseClass || null
    };
    
    const result = await TomatoDiagnosis.getUserHistory(userId, options);
    
    const pagination = {
      ...result.pagination,
      currentPage: result.pagination.page,
      totalPages: result.pagination.pages,
      totalItems: result.pagination.total
    };

    res.json({
      success: true,
      data: result.diagnoses,
      diagnoses: result.diagnoses,
      pagination
    });
    
  } catch (err) {
    logger.error('Error fetching history:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy lịch sử chẩn đoán',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/statistics
 * 
 * Lấy thống kê chẩn đoán
 * 
 * Query params:
 * - userId: Lọc theo người dùng (optional)
 */
router.get('/statistics', optionalAuth, async (req, res) => {
  try {
    const userId = resolveRequestUserId(req);

    if (!isDatabaseConnected()) {
      const stats = { total: 0, byDisease: [] };
      return res.json({
        success: true,
        userId,
        data: stats,
        statistics: {
          totalDiagnoses: 0,
          diseaseDistribution: []
        },
        warning: 'Database disconnected; returning empty statistics'
      });
    }
    
    const stats = await TomatoDiagnosis.getStatistics(userId || null);
    
    res.json({
      success: true,
      userId,
      data: stats,
      statistics: {
        totalDiagnoses: stats.total,
        diseaseDistribution: stats.byDisease
      }
    });
    
  } catch (err) {
    logger.error('Error fetching statistics:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy thống kê',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/recommendations
 * 
 * Lấy danh sách tất cả khuyến nghị
 */
router.get('/recommendations', async (req, res) => {
  try {
    if (!isDatabaseConnected()) {
      const recommendations = getFallbackRecommendations();
      return res.json({
        success: true,
        data: recommendations,
        recommendations,
        source: 'fallback-json'
      });
    }

    const recommendations = await TomatoRecommendation.getAllRecommendations();
    
    res.json({
      success: true,
      data: recommendations,
      recommendations
    });
    
  } catch (err) {
    logger.error('Error fetching recommendations:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy danh sách khuyến nghị',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/recommendations/:diseaseClass
 * 
 * Lấy khuyến nghị cho một loại bệnh cụ thể
 */
router.get('/recommendations/:diseaseClass', async (req, res) => {
  try {
    const { diseaseClass } = req.params;

    if (!isDatabaseConnected()) {
      const recommendation = getFallbackRecommendation(diseaseClass);

      if (!recommendation) {
        return res.status(404).json({
          success: false,
          error: {
            code: 'NOT_FOUND',
            message: 'KhÃ´ng tÃ¬m tháº¥y khuyáº¿n nghá»‹ cho loáº¡i bá»‡nh nÃ y',
            timestamp: new Date().toISOString()
          }
        });
      }

      return res.json({
        success: true,
        data: recommendation,
        recommendation,
        source: 'fallback-json'
      });
    }
    
    const recommendation = await TomatoRecommendation.getByDiseaseClass(diseaseClass);
    
    if (!recommendation) {
      return res.status(404).json({
        success: false,
        error: {
          code: 'NOT_FOUND',
          message: 'Không tìm thấy khuyến nghị cho loại bệnh này',
          timestamp: new Date().toISOString()
        }
      });
    }
    
    res.json({
      success: true,
      data: recommendation,
      recommendation
    });
    
  } catch (err) {
    logger.error('Error fetching recommendation:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy khuyến nghị',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/diagnosis/:diagnosisId
 * 
 * Lấy chi tiết một chẩn đoán
 */
router.get('/diagnosis/:diagnosisId', optionalAuth, async (req, res) => {
  try {
    const { diagnosisId } = req.params;

    if (!mongoose.Types.ObjectId.isValid(diagnosisId)) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_ID',
          message: 'ID cháº©n Ä‘oÃ¡n khÃ´ng há»£p lá»‡',
          timestamp: new Date().toISOString()
        }
      });
    }

    if (!isDatabaseConnected()) {
      return res.status(404).json({
        success: false,
        error: {
          code: 'NOT_FOUND',
          message: 'KhÃ´ng tÃ¬m tháº¥y cháº©n Ä‘oÃ¡n',
          timestamp: new Date().toISOString()
        },
        warning: 'Database disconnected'
      });
    }
    
    const diagnosis = await TomatoDiagnosis.findById(diagnosisId);
    
    if (!diagnosis) {
      return res.status(404).json({
        success: false,
        error: {
          code: 'NOT_FOUND',
          message: 'Không tìm thấy chẩn đoán',
          timestamp: new Date().toISOString()
        }
      });
    }

    // SECURITY: Kiểm tra ownership - chỉ cho phép user xem chẩn đoán của chính họ
    const requestUserId = resolveRequestUserId(req);
    if (diagnosis.userId !== requestUserId) {
      // Nếu cả 2 đều không phải anonymous, từ chối truy cập
      if (diagnosis.userId !== 'anonymous' || requestUserId !== 'anonymous') {
        return res.status(403).json({
          success: false,
          error: {
            code: 'FORBIDDEN',
            message: 'Bạn không có quyền xem chẩn đoán này',
            timestamp: new Date().toISOString()
          }
        });
      }
    }
    
    res.json({
      success: true,
      data: diagnosis,
      diagnosis
    });
    
  } catch (err) {
    logger.error('Error fetching diagnosis:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy chi tiết chẩn đoán',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/statistics/timeline
 * 
 * Lấy thống kê theo thời gian (nhóm theo ngày)
 * 
 * Query params:
 * - userId: Lọc theo người dùng (optional)
 * - days: Số ngày gần đây (default: 30)
 */
router.get('/statistics/timeline', optionalAuth, async (req, res) => {
  try {
    const { days = 30 } = req.query;
    const userId = resolveRequestUserId(req);

    if (!isDatabaseConnected()) {
      return res.json({
        success: true,
        userId,
        data: { timeline: [], summary: {} },
        warning: 'Database disconnected; returning empty timeline'
      });
    }

    const startDate = new Date();
    startDate.setDate(startDate.getDate() - parseInt(days));

    const matchStage = { userId, timestamp: { $gte: startDate } };

    const timeline = await TomatoDiagnosis.aggregate([
      { $match: matchStage },
      {
        $group: {
          _id: {
            date: { $dateToString: { format: '%Y-%m-%d', date: '$timestamp' } },
            diseaseClass: '$diseaseClass'
          },
          count: { $sum: 1 },
          avgConfidence: { $avg: '$confidence' }
        }
      },
      { $sort: { '_id.date': 1 } }
    ]);

    // Group by date for the line chart
    const byDate = {};
    timeline.forEach(item => {
      const date = item._id.date;
      if (!byDate[date]) byDate[date] = { date, total: 0 };
      byDate[date][item._id.diseaseClass] = item.count;
      byDate[date].total += item.count;
    });

    // Summary stats
    const summary = await TomatoDiagnosis.aggregate([
      { $match: matchStage },
      {
        $group: {
          _id: null,
          totalDiagnoses: { $sum: 1 },
          avgConfidence: { $avg: '$confidence' },
          healthyCount: {
            $sum: { $cond: [{ $eq: ['$diseaseClass', 'Healthy'] }, 1, 0] }
          },
          diseasedCount: {
            $sum: { $cond: [{ $ne: ['$diseaseClass', 'Healthy'] }, 1, 0] }
          }
        }
      }
    ]);

    res.json({
      success: true,
      userId,
      data: {
        timeline: Object.values(byDate),
        summary: summary[0] || { totalDiagnoses: 0, avgConfidence: 0, healthyCount: 0, diseasedCount: 0 }
      }
    });

  } catch (err) {
    logger.error('Error fetching timeline:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'DATABASE_ERROR',
        message: 'Lỗi khi lấy thống kê timeline',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * GET /api/tomato/export-excel
 * 
 * Xuất dữ liệu chẩn đoán ra file Excel
 * 
 * Query params:
 * - userId: Lọc theo người dùng (optional)
 * - days: Số ngày gần đây (default: 30)
 * - diseaseClass: Lọc theo loại bệnh (optional)
 */
router.get('/export-excel', optionalAuth, async (req, res) => {
  try {
    const { days = 30, diseaseClass } = req.query;
    const userId = resolveRequestUserId(req);

    if (!isDatabaseConnected()) {
      return res.status(503).json({
        success: false,
        error: { code: 'DATABASE_DISCONNECTED', message: 'Database không khả dụng' }
      });
    }

    const ExcelJS = require('exceljs');

    const startDate = new Date();
    startDate.setDate(startDate.getDate() - parseInt(days));

    const query = { userId, timestamp: { $gte: startDate } };
    if (diseaseClass) query.diseaseClass = diseaseClass;

    const diagnoses = await TomatoDiagnosis.find(query)
      .sort({ timestamp: -1 })
      .lean();

    // Create workbook
    const workbook = new ExcelJS.Workbook();
    workbook.creator = 'Tomato Disease Detection System';
    workbook.created = new Date();

    // Sheet 1: Chi tiết chẩn đoán
    const detailSheet = workbook.addWorksheet('Chi tiết chẩn đoán');
    detailSheet.columns = [
      { header: 'STT', key: 'stt', width: 6 },
      { header: 'Ngày giờ', key: 'timestamp', width: 20 },
      { header: 'User ID', key: 'userId', width: 15 },
      { header: 'Loại bệnh (EN)', key: 'diseaseClass', width: 25 },
      { header: 'Loại bệnh (VI)', key: 'diseaseNameVi', width: 25 },
      { header: 'Độ tin cậy (%)', key: 'confidence', width: 15 },
      { header: 'Độ tin cậy gốc (%)', key: 'rawConfidence', width: 18 },
      { header: 'Đáng tin cậy', key: 'isReliable', width: 13 },
      { header: 'Thời gian xử lý (ms)', key: 'processingTime', width: 20 },
    ];

    // Style header
    detailSheet.getRow(1).font = { bold: true };
    detailSheet.getRow(1).fill = {
      type: 'pattern', pattern: 'solid', fgColor: { argb: 'FF4CAF50' }
    };
    detailSheet.getRow(1).font = { bold: true, color: { argb: 'FFFFFFFF' } };

    diagnoses.forEach((d, idx) => {
      detailSheet.addRow({
        stt: idx + 1,
        timestamp: new Date(d.timestamp).toLocaleString('vi-VN'),
        userId: d.userId,
        diseaseClass: d.diseaseClass,
        diseaseNameVi: d.diseaseNameVi || d.diseaseClass,
        confidence: d.confidence?.toFixed(2),
        rawConfidence: d.rawConfidence?.toFixed(2) || 'N/A',
        isReliable: d.isReliable ? 'Có' : 'Không',
        processingTime: d.processingTime || 'N/A',
      });
    });

    // Sheet 2: Thống kê tổng hợp
    const statsSheet = workbook.addWorksheet('Thống kê');
    statsSheet.columns = [
      { header: 'Loại bệnh', key: 'disease', width: 30 },
      { header: 'Tên tiếng Việt', key: 'nameVi', width: 25 },
      { header: 'Số lượng', key: 'count', width: 12 },
      { header: 'Tỷ lệ (%)', key: 'percentage', width: 12 },
      { header: 'Độ tin cậy TB (%)', key: 'avgConfidence', width: 18 },
    ];

    statsSheet.getRow(1).font = { bold: true };
    statsSheet.getRow(1).fill = {
      type: 'pattern', pattern: 'solid', fgColor: { argb: 'FF2196F3' }
    };
    statsSheet.getRow(1).font = { bold: true, color: { argb: 'FFFFFFFF' } };

    const diseaseNamesVi = {
      Bacterial_Spot: 'Đốm Vi Khuẩn',
      Early_Blight: 'Bệnh Héo Sớm',
      Late_Blight: 'Bệnh Héo Muộn',
      Leaf_Mold: 'Nấm Lá',
      Septoria_Leaf_Spot: 'Đốm Lá Septoria',
      Spider_Mites: 'Nhện Đỏ',
      Target_Spot: 'Đốm Mục Tiêu',
      Yellow_Leaf_Curl_Virus: 'Virus Xoăn Lá Vàng',
      Mosaic_Virus: 'Virus Khảm',
      Healthy: 'Khỏe Mạnh',
    };

    // Aggregate stats
    const statsMap = {};
    diagnoses.forEach(d => {
      if (!statsMap[d.diseaseClass]) {
        statsMap[d.diseaseClass] = { count: 0, totalConf: 0 };
      }
      statsMap[d.diseaseClass].count++;
      statsMap[d.diseaseClass].totalConf += d.confidence || 0;
    });

    const total = diagnoses.length;
    Object.entries(statsMap)
      .sort((a, b) => b[1].count - a[1].count)
      .forEach(([disease, stat]) => {
        statsSheet.addRow({
          disease,
          nameVi: diseaseNamesVi[disease] || disease,
          count: stat.count,
          percentage: ((stat.count / total) * 100).toFixed(1),
          avgConfidence: (stat.totalConf / stat.count).toFixed(2),
        });
      });

    // Add total row
    statsSheet.addRow({});
    statsSheet.addRow({
      disease: 'TỔNG CỘNG',
      nameVi: '',
      count: total,
      percentage: '100.0',
      avgConfidence: total > 0
        ? (diagnoses.reduce((s, d) => s + (d.confidence || 0), 0) / total).toFixed(2)
        : '0',
    });

    // Send file
    res.setHeader('Content-Type', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet');
    res.setHeader('Content-Disposition', `attachment; filename=bao_cao_chan_doan_${new Date().toISOString().slice(0, 10)}.xlsx`);

    await workbook.xlsx.write(res);
    res.end();

  } catch (err) {
    logger.error('Error exporting Excel:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'EXPORT_ERROR',
        message: 'Lỗi khi xuất file Excel',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

module.exports = router;

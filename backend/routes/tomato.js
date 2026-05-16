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

const isDatabaseConnected = () => mongoose.connection.readyState === 1;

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
      // ML service returned an error response
      throw new Error(`ML service error: ${error.response.status} - ${JSON.stringify(error.response.data)}`);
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
router.post('/diagnose', upload.single('image'), async (req, res) => {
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
    
    // Get userId (default to 'anonymous' if not provided)
    const userId = req.body.userId || 'anonymous';
    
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
      recordApiRequest('POST', '/api/tomato/diagnose', 500, duration);
      recordMLServiceCall('/api/classify', false, (Date.now() - mlStartTime) / 1000);
      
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
    
    // Save to database
    let savedDiagnosis = null;
    if (!isDatabaseConnected()) {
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
          confidence: p.confidence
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
 * GET /api/tomato/history/:userId
 * 
 * Lấy lịch sử chẩn đoán của người dùng
 * 
 * Query params:
 * - page: Trang (default: 1)
 * - limit: Số lượng mỗi trang (default: 10)
 * - diseaseClass: Lọc theo loại bệnh (optional)
 */
router.get('/history/:userId', async (req, res) => {
  try {
    const { userId } = req.params;
    const { page = 1, limit = 10, diseaseClass } = req.query;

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
router.get('/statistics', async (req, res) => {
  try {
    const { userId } = req.query;

    if (!isDatabaseConnected()) {
      const stats = { total: 0, byDisease: [] };
      return res.json({
        success: true,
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
router.get('/diagnosis/:diagnosisId', async (req, res) => {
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

module.exports = router;

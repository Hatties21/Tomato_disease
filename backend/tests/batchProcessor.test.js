/**
 * Unit tests for BatchProcessor service
 * 
 * Tests the basic functionality of the BatchProcessor class skeleton
 */

const batchProcessor = require('../services/batchProcessor');

describe('BatchProcessor', () => {
  describe('Configuration', () => {
    test('should load configuration from environment variables', () => {
      expect(batchProcessor.concurrencyLimit).toBe(3);
      expect(batchProcessor.imageTimeout).toBe(30000);
      expect(batchProcessor.batchTimeout).toBe(120000);
      expect(batchProcessor.mlServiceUrl).toBe('http://localhost:7000');
    });
  });

  describe('generateBatchId', () => {
    test('should generate a valid UUID v4', () => {
      const batchId = batchProcessor.generateBatchId();
      
      expect(batchId).toBeDefined();
      expect(typeof batchId).toBe('string');
      expect(batchId).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    });
  });

  describe('getErrorCode', () => {
    test('should return INVALID_IMAGE for 400 status', () => {
      const error = new Error('Bad request');
      error.response = { status: 400 };
      
      expect(batchProcessor.getErrorCode(error)).toBe('INVALID_IMAGE');
    });

    test('should return ML_SERVICE_ERROR for 500 status', () => {
      const error = new Error('Internal server error');
      error.response = { status: 500 };
      
      expect(batchProcessor.getErrorCode(error)).toBe('ML_SERVICE_ERROR');
    });

    test('should return IMAGE_TIMEOUT for timeout errors', () => {
      const error = new Error('timeout');
      error.code = 'ECONNABORTED';
      
      expect(batchProcessor.getErrorCode(error)).toBe('ML_SERVICE_TIMEOUT');
    });

    test('should return ML_SERVICE_UNREACHABLE for network errors', () => {
      const error = new Error('Connection refused');
      error.code = 'ECONNREFUSED';
      
      expect(batchProcessor.getErrorCode(error)).toBe('ML_SERVICE_UNREACHABLE');
    });

    test('should return DATABASE_ERROR for MongoDB errors', () => {
      const error = new Error('Database error');
      error.name = 'MongoError';
      
      expect(batchProcessor.getErrorCode(error)).toBe('DATABASE_ERROR');
    });

    test('should return PROCESSING_ERROR for unknown errors', () => {
      const error = new Error('Unknown error');
      
      expect(batchProcessor.getErrorCode(error)).toBe('PROCESSING_ERROR');
    });
  });

  describe('getErrorMessage', () => {
    test('should return user-friendly message for timeout errors', () => {
      const error = new Error('timeout');
      error.code = 'ECONNABORTED';
      
      expect(batchProcessor.getErrorMessage(error)).toBe('Quá thời gian xử lý ảnh');
    });

    test('should return user-friendly message for ML service errors', () => {
      const error = new Error('Internal server error');
      error.response = { status: 500 };
      
      expect(batchProcessor.getErrorMessage(error)).toBe('Lỗi khi phân tích ảnh');
    });

    test('should return default message for unknown errors', () => {
      const error = new Error('Unknown error');
      
      expect(batchProcessor.getErrorMessage(error)).toBe('Lỗi không xác định khi xử lý ảnh');
    });
  });

  describe('formatDiagnosisData', () => {
    test('should format diagnosis data correctly', () => {
      const diagnosis = {
        _id: { toString: () => '507f1f77bcf86cd799439011' },
        diseaseClass: 'Early_Blight',
        diseaseNameVi: 'Bệnh đốm lá sớm',
        diseaseNameEn: 'Early Blight',
        confidence: 95.5,
        rawConfidence: 92.3,
        isReliable: true,
        top3Predictions: [
          { class: 'Early_Blight', nameVi: 'Bệnh đốm lá sớm', nameEn: 'Early Blight', confidence: 95.5 }
        ],
        severity: {
          severity: 'moderate',
          severityVi: 'Vừa',
          severityLevel: 2
        },
        heatmapImagePath: '/uploads/heatmap.jpg',
        overlayImagePath: '/uploads/overlay.jpg',
        recommendation: {
          nameVi: 'Phun thuốc',
          nameEn: 'Spray pesticide'
        },
        warnings: [
          { level: 'MEDIUM', type: 'UNCERTAIN', message: 'Cảnh báo' }
        ]
      };

      const mlResult = {
        processing_time_s: 2.5
      };

      const formatted = batchProcessor.formatDiagnosisData(diagnosis, mlResult);

      expect(formatted).toMatchObject({
        diagnosisId: '507f1f77bcf86cd799439011',
        diagnosis: {
          diseaseClass: 'Early_Blight',
          diseaseNameVi: 'Bệnh đốm lá sớm',
          diseaseNameEn: 'Early Blight',
          confidence: 95.5,
          rawConfidence: 92.3,
          isReliable: true,
          top3Predictions: [
            { class: 'Early_Blight', nameVi: 'Bệnh đốm lá sớm', nameEn: 'Early Blight', confidence: 95.5 }
          ],
          severity: {
            severity: 'moderate',
            severityVi: 'Vừa',
            severityLevel: 2
          }
        },
        heatmap: '/uploads/heatmap.jpg',
        overlay: '/uploads/overlay.jpg',
        recommendation: {
          nameVi: 'Phun thuốc',
          nameEn: 'Spray pesticide'
        },
        warnings: [
          { level: 'MEDIUM', type: 'UNCERTAIN', message: 'Cảnh báo' }
        ],
        performance: {
          processing_time_s: 2.5
        }
      });
    });

    test('should handle null/missing fields', () => {
      const diagnosis = {
        _id: { toString: () => '507f1f77bcf86cd799439011' },
        diseaseClass: 'Healthy',
        diseaseNameVi: 'Khỏe mạnh',
        diseaseNameEn: 'Healthy',
        confidence: 98.0,
        rawConfidence: 98.0,
        isReliable: true,
        top3Predictions: [],
        severity: null,
        heatmapImagePath: null,
        overlayImagePath: null,
        recommendation: null,
        warnings: []
      };

      const mlResult = {
        processing_time_s: 1.8
      };

      const formatted = batchProcessor.formatDiagnosisData(diagnosis, mlResult);

      expect(formatted.diagnosis.severity).toBeNull();
      expect(formatted.heatmap).toBeNull();
      expect(formatted.overlay).toBeNull();
      expect(formatted.recommendation).toBeNull();
      expect(formatted.warnings).toEqual([]);
      expect(formatted.performance.processing_time_s).toBe(1.8);
    });
  });

  describe('processBatch', () => {
    test('should reject empty batches', async () => {
      await expect(batchProcessor.processBatch([], 'testUser'))
        .rejects
        .toThrow('Batch must contain at least one image');
    });
  });

  describe('processImage', () => {
    test('should return a structured error result when image processing fails', async () => {
      const result = await batchProcessor.processImage({}, 'testUser', 'batch-123', 0);

      expect(result).toMatchObject({
        filename: 'image_1',
        index: 0,
        status: 'error',
        error: {
          code: 'PROCESSING_ERROR'
        }
      });
    });
  });
});

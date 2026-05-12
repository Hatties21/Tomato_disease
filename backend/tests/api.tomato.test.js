/**
 * Integration Tests for Tomato Disease Detection API
 * Tests tomato diagnosis endpoints
 */

// Set test environment
process.env.NODE_ENV = 'test';
process.env.MONGODB_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017/tomato_disease_test';
process.env.ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:7000';
process.env.PORT = 5001; // Use different port for testing

const request = require('supertest');
const mongoose = require('mongoose');
const path = require('path');
const fs = require('fs');

// Import server after setting env vars
const app = require('../server');

describe('Tomato Disease Detection API Tests', () => {
  let testDiagnosisId;
  const testUserId = 'test_user_' + Date.now();

  // Setup: Wait for MongoDB connection
  beforeAll(async () => {
    await new Promise(resolve => setTimeout(resolve, 2000));
  });

  // Cleanup: Close connections
  afterAll(async () => {
    await mongoose.connection.close();
  });

  describe('GET /health', () => {
    it('should return health status', async () => {
      const res = await request(app)
        .get('/health')
        .expect(200);

      expect(res.body).toHaveProperty('status', 'healthy');
      expect(res.body).toHaveProperty('timestamp');
      expect(res.body).toHaveProperty('uptime');
    });
  });

  describe('GET /api/tomato/recommendations', () => {
    it('should return all recommendations', async () => {
      const res = await request(app)
        .get('/api/tomato/recommendations')
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('recommendations');
      expect(Array.isArray(res.body.recommendations)).toBe(true);
      
      // Should have 10 disease classes
      expect(res.body.recommendations.length).toBeGreaterThanOrEqual(10);
    });
  });

  describe('GET /api/tomato/recommendations/:diseaseClass', () => {
    it('should return recommendation for specific disease', async () => {
      const res = await request(app)
        .get('/api/tomato/recommendations/Early_Blight')
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('recommendation');
      expect(res.body.recommendation).toHaveProperty('diseaseClass', 'Early_Blight');
      expect(res.body.recommendation).toHaveProperty('nameVi');
      expect(res.body.recommendation).toHaveProperty('symptoms');
      expect(res.body.recommendation).toHaveProperty('cause');
      expect(res.body.recommendation).toHaveProperty('treatment');
      expect(res.body.recommendation).toHaveProperty('prevention');
    });

    it('should return 404 for invalid disease class', async () => {
      const res = await request(app)
        .get('/api/tomato/recommendations/Invalid_Disease')
        .expect(404);

      expect(res.body).toHaveProperty('success', false);
    });
  });

  describe('POST /api/tomato/diagnose', () => {
    it('should return 400 if no image provided', async () => {
      const res = await request(app)
        .post('/api/tomato/diagnose')
        .field('userId', testUserId)
        .expect(400);

      expect(res.body).toHaveProperty('success', false);
      expect(res.body.error).toHaveProperty('code', 'MISSING_IMAGE');
    });

    it('should diagnose tomato disease with valid image', async () => {
      // Create a test image file (1x1 PNG)
      const testImagePath = path.join(__dirname, 'test_tomato.png');
      const testImageBuffer = Buffer.from(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
        'base64'
      );
      fs.writeFileSync(testImagePath, testImageBuffer);

      const res = await request(app)
        .post('/api/tomato/diagnose')
        .field('userId', testUserId)
        .attach('image', testImagePath)
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('diagnosisId');
      expect(res.body).toHaveProperty('diagnosis');
      expect(res.body.diagnosis).toHaveProperty('diseaseClass');
      expect(res.body.diagnosis).toHaveProperty('confidence');
      expect(res.body.diagnosis).toHaveProperty('top3Predictions');

      // Save diagnosis ID for later tests
      testDiagnosisId = res.body.diagnosisId;

      // Cleanup test image
      fs.unlinkSync(testImagePath);
    }, 30000); // 30 second timeout for ML inference
  });

  describe('GET /api/tomato/history/:userId', () => {
    it('should return diagnosis history for user', async () => {
      const res = await request(app)
        .get(`/api/tomato/history/${testUserId}`)
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('diagnoses');
      expect(Array.isArray(res.body.diagnoses)).toBe(true);
      expect(res.body).toHaveProperty('pagination');
    });

    it('should support pagination', async () => {
      const res = await request(app)
        .get(`/api/tomato/history/${testUserId}`)
        .query({ page: 1, limit: 5 })
        .expect(200);

      expect(res.body.pagination).toHaveProperty('currentPage', 1);
      expect(res.body.pagination).toHaveProperty('limit', 5);
    });

    it('should support disease class filtering', async () => {
      const res = await request(app)
        .get(`/api/tomato/history/${testUserId}`)
        .query({ diseaseClass: 'Early_Blight' })
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      // All results should be Early_Blight if any exist
      if (res.body.diagnoses.length > 0) {
        res.body.diagnoses.forEach(diagnosis => {
          expect(diagnosis.diseaseClass).toBe('Early_Blight');
        });
      }
    });
  });

  describe('GET /api/tomato/diagnosis/:diagnosisId', () => {
    it('should return diagnosis details', async () => {
      if (!testDiagnosisId) {
        console.warn('Skipping test: No diagnosis ID available');
        return;
      }

      const res = await request(app)
        .get(`/api/tomato/diagnosis/${testDiagnosisId}`)
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('diagnosis');
      expect(res.body.diagnosis).toHaveProperty('_id', testDiagnosisId);
      expect(res.body.diagnosis).toHaveProperty('diseaseClass');
      expect(res.body.diagnosis).toHaveProperty('confidence');
    });

    it('should return 404 for invalid diagnosis ID', async () => {
      const res = await request(app)
        .get('/api/tomato/diagnosis/507f1f77bcf86cd799439011')
        .expect(404);

      expect(res.body).toHaveProperty('success', false);
    });

    it('should return 400 for malformed diagnosis ID', async () => {
      const res = await request(app)
        .get('/api/tomato/diagnosis/invalid_id')
        .expect(400);

      expect(res.body).toHaveProperty('success', false);
    });
  });

  describe('GET /api/tomato/statistics', () => {
    it('should return overall statistics', async () => {
      const res = await request(app)
        .get('/api/tomato/statistics')
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body).toHaveProperty('statistics');
      expect(res.body.statistics).toHaveProperty('totalDiagnoses');
      expect(res.body.statistics).toHaveProperty('diseaseDistribution');
      expect(Array.isArray(res.body.statistics.diseaseDistribution)).toBe(true);
    });

    it('should support user-specific statistics', async () => {
      const res = await request(app)
        .get('/api/tomato/statistics')
        .query({ userId: testUserId })
        .expect(200);

      expect(res.body).toHaveProperty('success', true);
      expect(res.body.statistics).toHaveProperty('totalDiagnoses');
    });
  });

  describe('GET /metrics', () => {
    it('should return Prometheus metrics', async () => {
      const res = await request(app)
        .get('/metrics')
        .expect(200);

      expect(res.text).toContain('# HELP');
      expect(res.text).toContain('# TYPE');
    });
  });
});

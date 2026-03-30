/**
 * Simplified Integration Tests for Backend API
 * Tests Task 12 implementations without requiring authentication
 */

// Set test environment
process.env.NODE_ENV = 'test';
process.env.MONGO_URI = process.env.MONGO_URI || 'mongodb://localhost:27017/health_prediction_test';
process.env.SESSION_SECRET = 'test-secret';
process.env.ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:5000';

const request = require('supertest');
const mongoose = require('mongoose');

// Import server
const app = require('../server');

describe('Backend API - Basic Tests', () => {
  
  afterAll(async () => {
    await mongoose.connection.close();
  });

  describe('Task 12.1: Advanced Prediction Endpoint', () => {
    
    test('POST /api/diagnose/advanced - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .send({
          clinicalData: { Age: 65, Gender: 'Male' }
        });
      
      expect(res.status).toBe(401);
    });

    test('POST /api/diagnose/advanced - endpoint exists and responds', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .send({});
      
      // Should return 401 (unauthenticated) not 404 (not found)
      expect(res.status).toBe(401);
      expect(res.status).not.toBe(404);
    });
  });

  describe('Task 12.2: Temporal Analysis Endpoints', () => {
    
    test('GET /api/temporal/compare/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/compare/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/compare/:patientId - endpoint exists', async () => {
      const res = await request(app)
        .get('/api/temporal/compare/507f1f77bcf86cd799439011');
      
      expect(res.status).not.toBe(404);
    });

    test('GET /api/temporal/trends/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/trends/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/trends/:patientId - endpoint exists', async () => {
      const res = await request(app)
        .get('/api/temporal/trends/507f1f77bcf86cd799439011');
      
      expect(res.status).not.toBe(404);
    });

    test('GET /api/temporal/trends/:patientId - accepts disease query parameter', async () => {
      const res = await request(app)
        .get('/api/temporal/trends/507f1f77bcf86cd799439011?disease=cardiomegaly');
      
      // Should be 401 (auth required) not 400 (bad request)
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/report/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/report/:patientId - endpoint exists', async () => {
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011');
      
      expect(res.status).not.toBe(404);
    });
  });

  describe('Task 12.3: Extended Doctor Review Workflow', () => {
    
    test('POST /api/doctor/review-prediction/:id - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .post('/api/doctor/review-prediction/507f1f77bcf86cd799439011')
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high'
        });
      
      expect(res.status).toBe(401);
    });

    test('POST /api/doctor/review-prediction/:id - endpoint exists', async () => {
      const res = await request(app)
        .post('/api/doctor/review-prediction/507f1f77bcf86cd799439011')
        .send({});
      
      expect(res.status).not.toBe(404);
    });
  });

  describe('Backward Compatibility', () => {
    
    test('Existing /diagnose endpoint still exists', async () => {
      const res = await request(app)
        .post('/diagnose')
        .send({});
      
      // Should be 401 (auth required), not 404 (not found)
      // Note: May also be 400 if validation fails before auth check
      expect([400, 401]).toContain(res.status);
      expect(res.status).not.toBe(404);
    });
  });

  describe('API Structure Validation', () => {
    
    test('Server exports app correctly', () => {
      expect(app).toBeDefined();
      expect(typeof app).toBe('function');
    });

    test('MongoDB connection is established', () => {
      expect(mongoose.connection.readyState).toBeGreaterThan(0);
    });
  });
});

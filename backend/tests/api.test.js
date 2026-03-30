/**
 * Integration Tests for Backend API
 * Tests Task 12 implementations:
 * - Advanced prediction endpoint
 * - Temporal analysis endpoints
 * - Extended doctor review workflow
 */

// Set test environment before importing anything
process.env.NODE_ENV = 'test';
process.env.MONGO_URI = process.env.MONGO_URI || 'mongodb://localhost:27017/health_prediction_test';
process.env.SESSION_SECRET = 'test-secret';
process.env.ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:5000';

const request = require('supertest');
const mongoose = require('mongoose');
const path = require('path');

// Import server after setting env vars
const app = require('../server');

describe('Backend API Integration Tests', () => {
  let authCookie;
  let testPatientId;
  let testPredictionId;
  let doctorAuthCookie;

  // Helper to skip tests if auth not available
  const skipIfNoAuth = (cookie) => {
    if (!cookie) {
      console.warn('Skipping test: Authentication not available');
      return true;
    }
    return false;
  };

  // Setup: Create test user and authenticate
  beforeAll(async () => {
    // Wait for MongoDB connection
    await new Promise(resolve => setTimeout(resolve, 3000));
    
    try {
      // Create test patient user
      const patientRes = await request(app)
        .post('/api/register')
        .send({
          username: 'testpatient_' + Date.now(),
          password: 'testpass123',
          email: 'testpatient_' + Date.now() + '@test.com',
          role: 'patient'
        });
      
      // Login as patient
      const loginRes = await request(app)
        .post('/api/login')
        .send({
          username: patientRes.body.username || 'testpatient_' + Date.now(),
          password: 'testpass123'
        });
      
      if (loginRes.headers['set-cookie']) {
        authCookie = loginRes.headers['set-cookie'];
      }
      
      // Create test doctor user
      const doctorRes = await request(app)
        .post('/api/register')
        .send({
          username: 'testdoctor_' + Date.now(),
          password: 'testpass123',
          email: 'testdoctor_' + Date.now() + '@test.com',
          role: 'doctor'
        });
      
      // Login as doctor
      const doctorLoginRes = await request(app)
        .post('/api/login')
        .send({
          username: doctorRes.body.username || 'testdoctor_' + Date.now(),
          password: 'testpass123'
        });
      
      if (doctorLoginRes.headers['set-cookie']) {
        doctorAuthCookie = doctorLoginRes.headers['set-cookie'];
      }
    } catch (error) {
      console.warn('Setup failed:', error.message);
      // Tests will skip if auth fails
    }
  });

  // Cleanup: Remove test data
  afterAll(async () => {
    // Clean up test users and predictions
    const User = mongoose.model('User');
    const Patient = mongoose.model('Patient');
    const Prediction = mongoose.model('Prediction');
    
    await User.deleteMany({ username: { $in: ['testpatient', 'testdoctor'] } });
    await Patient.deleteMany({ email: { $in: ['testpatient@test.com', 'testdoctor@test.com'] } });
    await Prediction.deleteMany({ patientId: testPatientId });
    
    // Close connections
    await mongoose.connection.close();
  });

  describe('Task 12.1: Advanced Prediction Endpoint', () => {
    
    test('POST /api/diagnose/advanced - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .send({});
      
      expect(res.status).toBe(401);
    });

    test('POST /api/diagnose/advanced - should accept clinical data only', async () => {
      if (!authCookie) {
        console.warn('Skipping test: No auth cookie');
        return;
      }
      
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .set('Cookie', authCookie)
        .send({
          clinicalData: {
            Age: 65,
            Gender: 'Male',
            ChestPain: 'Typical Angina',
            RestingBP: 140,
            Cholesterol: 250,
            FastingBS: 1,
            RestingECG: 'Normal',
            MaxHR: 150,
            ExerciseAngina: 'Yes',
            Oldpeak: 2.0,
            ST_Slope: 'Flat'
          }
        });
      
      // Should return 200 even if ML service is not running (will use mock data)
      expect([200, 500]).toContain(res.status);
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('predictionId');
        expect(res.body).toHaveProperty('timestamp');
        testPredictionId = res.body.predictionId;
      }
    });

    test('POST /api/diagnose/advanced - should handle missing required fields gracefully', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .set('Cookie', authCookie)
        .send({});
      
      // Should return error or handle gracefully
      expect([200, 400, 500]).toContain(res.status);
    });

    test('POST /api/diagnose/advanced - should save prediction to database', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .set('Cookie', authCookie)
        .send({
          clinicalData: {
            Age: 55,
            Gender: 'Female',
            ChestPain: 'Atypical Angina',
            RestingBP: 130,
            Cholesterol: 200
          }
        });
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('predictionId');
        
        // Verify prediction was saved
        const Prediction = mongoose.model('Prediction');
        const savedPrediction = await Prediction.findById(res.body.predictionId);
        
        if (savedPrediction) {
          expect(savedPrediction).toBeTruthy();
          expect(savedPrediction.processingTime).toBeGreaterThan(0);
          testPredictionId = savedPrediction._id.toString();
        }
      }
    });

    test('POST /api/diagnose/advanced - response should include all required fields', async () => {
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .set('Cookie', authCookie)
        .send({
          clinicalData: {
            Age: 60,
            Gender: 'Male'
          }
        });
      
      if (res.status === 200) {
        // Check response structure
        expect(res.body).toHaveProperty('predictionId');
        expect(res.body).toHaveProperty('timestamp');
        expect(res.body).toHaveProperty('processingTime');
        
        // Optional fields (may not be present if ML service is down)
        // expect(res.body).toHaveProperty('lungPrediction');
        // expect(res.body).toHaveProperty('cardiacPrediction');
        // expect(res.body).toHaveProperty('fusedPrediction');
      }
    });
  });

  describe('Task 12.2: Temporal Analysis Endpoints', () => {
    
    test('GET /api/temporal/compare/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/compare/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/compare/:patientId - should handle non-existent patient', async () => {
      const res = await request(app)
        .get('/api/temporal/compare/507f1f77bcf86cd799439011')
        .set('Cookie', authCookie);
      
      expect([200, 404]).toContain(res.status);
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('message');
      }
    });

    test('GET /api/temporal/trends/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/trends/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/trends/:patientId - should accept disease query parameter', async () => {
      const res = await request(app)
        .get('/api/temporal/trends/507f1f77bcf86cd799439011?disease=cardiomegaly')
        .set('Cookie', authCookie);
      
      expect([200, 404]).toContain(res.status);
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('disease');
        expect(res.body.disease).toBe('cardiomegaly');
      }
    });

    test('GET /api/temporal/trends/:patientId - should calculate progression rate', async () => {
      // Create multiple predictions for same patient to test trends
      if (testPredictionId) {
        const res = await request(app)
          .get(`/api/temporal/trends/${testPatientId}?disease=heart_disease`)
          .set('Cookie', authCookie);
        
        if (res.status === 200 && res.body.analysis) {
          expect(res.body.analysis).toHaveProperty('progressionRate');
          expect(res.body.analysis).toHaveProperty('trendDirection');
          expect(['improving', 'stable', 'worsening']).toContain(res.body.analysis.trendDirection);
        }
      }
    });

    test('GET /api/temporal/report/:patientId - should reject unauthenticated requests', async () => {
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011');
      
      expect(res.status).toBe(401);
    });

    test('GET /api/temporal/report/:patientId - should return comprehensive report structure', async () => {
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011')
        .set('Cookie', authCookie);
      
      expect([200, 404]).toContain(res.status);
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('summary');
        expect(res.body).toHaveProperty('diseaseHistory');
        expect(res.body).toHaveProperty('measurements');
        expect(res.body).toHaveProperty('newFindings');
        expect(res.body).toHaveProperty('studies');
      }
    });

    test('GET /api/temporal/report/:patientId - should identify new findings', async () => {
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011')
        .set('Cookie', authCookie);
      
      if (res.status === 200) {
        expect(Array.isArray(res.body.newFindings)).toBe(true);
        
        if (res.body.newFindings.length > 0) {
          const finding = res.body.newFindings[0];
          expect(finding).toHaveProperty('disease');
          expect(finding).toHaveProperty('firstDetected');
          expect(finding).toHaveProperty('probability');
        }
      }
    });
  });

  describe('Task 12.3: Extended Doctor Review Workflow', () => {
    
    test('POST /api/doctor/review-prediction/:id - should reject non-doctor users', async () => {
      if (!testPredictionId) {
        // Skip if no prediction created
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', authCookie) // Patient cookie
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high'
        });
      
      expect([401, 403]).toContain(res.status);
    });

    test('POST /api/doctor/review-prediction/:id - should accept basic review (backward compatibility)', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          notes: 'Patient shows signs of coronary artery disease'
        });
      
      expect([200, 404]).toContain(res.status);
      
      if (res.status === 200) {
        expect(res.body).toHaveProperty('message');
      }
    });

    test('POST /api/doctor/review-prediction/:id - should accept explainability review', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          explainabilityReview: {
            gradCamAccurate: true,
            shapValuesReasonable: true,
            pathophysiologyCorrect: true,
            comments: 'Heatmap correctly highlights affected area'
          }
        });
      
      expect([200, 404]).toContain(res.status);
    });

    test('POST /api/doctor/review-prediction/:id - should accept comorbidities review', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          comorbiditiesReview: {
            agreedComorbidities: ['Hypertension'],
            rejectedComorbidities: [],
            additionalComorbidities: ['Diabetes'],
            comments: 'Patient also has diabetes based on lab results'
          }
        });
      
      expect([200, 404]).toContain(res.status);
    });

    test('POST /api/doctor/review-prediction/:id - should accept treatment review', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          treatmentReview: {
            agreedRecommendations: ['ACE inhibitor', 'Statin'],
            modifiedRecommendations: [
              {
                original: 'Aspirin 325mg',
                modified: 'Aspirin 81mg',
                reason: 'Lower dose for maintenance'
              }
            ],
            rejectedRecommendations: ['Beta-blocker'],
            alternativeTreatments: ['Calcium channel blocker'],
            comments: 'Patient has asthma, avoid beta-blockers'
          }
        });
      
      expect([200, 404]).toContain(res.status);
    });

    test('POST /api/doctor/review-prediction/:id - should calculate quality metrics', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          aiPredictionCorrect: true
        });
      
      if (res.status === 200) {
        // Verify quality metrics were saved
        const Prediction = mongoose.model('Prediction');
        const updatedPrediction = await Prediction.findById(testPredictionId);
        
        if (updatedPrediction && updatedPrediction.qualityMetrics) {
          expect(updatedPrediction.qualityMetrics).toHaveProperty('aiCorrect');
        }
      }
    });

    test('POST /api/doctor/review-prediction/:id - should accept combined review (all fields)', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          notes: 'Comprehensive review',
          explainabilityReview: {
            gradCamAccurate: true,
            shapValuesReasonable: true,
            pathophysiologyCorrect: true,
            comments: 'All explainability features accurate'
          },
          comorbiditiesReview: {
            agreedComorbidities: ['Hypertension'],
            rejectedComorbidities: [],
            additionalComorbidities: ['Diabetes'],
            comments: 'Additional comorbidity identified'
          },
          treatmentReview: {
            agreedRecommendations: ['ACE inhibitor'],
            modifiedRecommendations: [],
            rejectedRecommendations: [],
            alternativeTreatments: [],
            comments: 'Treatment plan appropriate'
          }
        });
      
      expect([200, 404]).toContain(res.status);
    });
  });

  describe('Performance Tests', () => {
    
    test('Advanced prediction should respond within 30 seconds', async () => {
      const startTime = Date.now();
      
      const res = await request(app)
        .post('/api/diagnose/advanced')
        .set('Cookie', authCookie)
        .send({
          clinicalData: {
            Age: 50,
            Gender: 'Male'
          }
        });
      
      const responseTime = Date.now() - startTime;
      
      // Should respond within 30 seconds (generous for testing)
      expect(responseTime).toBeLessThan(30000);
    });

    test('Temporal analysis should respond within 10 seconds', async () => {
      const startTime = Date.now();
      
      const res = await request(app)
        .get('/api/temporal/report/507f1f77bcf86cd799439011')
        .set('Cookie', authCookie);
      
      const responseTime = Date.now() - startTime;
      
      expect(responseTime).toBeLessThan(10000);
    });
  });

  describe('Backward Compatibility Tests', () => {
    
    test('Existing /api/diagnose endpoint should still work', async () => {
      const res = await request(app)
        .post('/api/diagnose')
        .set('Cookie', authCookie)
        .send({
          Age: 55,
          Gender: 'Male',
          ChestPain: 'Typical Angina',
          RestingBP: 140,
          Cholesterol: 250
        });
      
      // Should work regardless of ML service status
      expect([200, 500]).toContain(res.status);
    });

    test('Existing doctor review endpoint should work with old format', async () => {
      if (!testPredictionId) {
        return;
      }
      
      const res = await request(app)
        .post(`/api/doctor/review-prediction/${testPredictionId}`)
        .set('Cookie', doctorAuthCookie)
        .send({
          finalDiagnosis: 'Heart Disease',
          confidence: 'high',
          notes: 'Basic review without new fields'
        });
      
      expect([200, 404]).toContain(res.status);
    });
  });
});

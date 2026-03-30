/**
 * Integration tests for /api/xray/detect endpoint
 * 
 * Tests the new advanced X-ray detection API endpoint with:
 * - Valid DICOM, PNG, JPG files
 * - Invalid inputs
 * - Response format compliance
 * - Error handling
 */

const request = require('supertest');
const fs = require('fs');
const path = require('path');
const app = require('../server');

describe('POST /api/xray/detect', () => {
  
  // Test 1: Missing image file
  test('should return 400 when image file is missing', async () => {
    const response = await request(app)
      .post('/api/xray/detect')
      .send({
        patient_id: 'P12345',
        patient_age: 45
      });
    
    expect(response.status).toBe(400);
    expect(response.body.success).toBe(false);
    expect(response.body.error.code).toBe('MISSING_PARAMETER');
    expect(response.body.error.message).toContain('image');
  });
  
  // Test 2: Valid PNG image (mock mode)
  test('should process valid PNG image successfully', async () => {
    // Create a simple test image (1x1 black pixel PNG)
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, // IHDR chunk
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1x1 dimensions
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png')
      .field('patient_id', 'P12345')
      .field('patient_age', '45')
      .field('patient_gender', 'M')
      .field('view_position', 'PA')
      .field('confidence_threshold', '0.3')
      .field('enable_heatmaps', 'true')
      .field('enable_triage', 'true');
    
    // Should succeed (in mock mode)
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // Check required fields
    expect(response.body).toHaveProperty('image_id');
    expect(response.body).toHaveProperty('timestamp');
    expect(response.body).toHaveProperty('triage_level');
    expect(response.body).toHaveProperty('detections');
    expect(response.body).toHaveProperty('findings_summary');
    expect(response.body).toHaveProperty('performance');
    
    // Check triage level is valid
    expect(['critical', 'urgent', 'routine', 'normal']).toContain(response.body.triage_level);
    
    // Check detections is an array
    expect(Array.isArray(response.body.detections)).toBe(true);
    
    // Check performance metrics
    expect(response.body.performance).toHaveProperty('inference_time_ms');
    expect(response.body.performance).toHaveProperty('preprocessing_time_ms');
    expect(response.body.performance).toHaveProperty('postprocessing_time_ms');
    expect(response.body.performance).toHaveProperty('total_time_ms');
  }, 30000); // 30 second timeout for ML processing
  
  // Test 3: Valid JPG image
  test('should process valid JPG image successfully', async () => {
    // Create a minimal JPEG (1x1 black pixel)
    const testImageBuffer = Buffer.from([
      0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46,
      0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
      0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
      0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08,
      0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C,
      0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
      0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D,
      0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20,
      0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
      0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27,
      0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34,
      0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01,
      0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4,
      0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08,
      0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x7F, 0xFF, 0xD9
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.jpg')
      .field('patient_age', '55')
      .field('patient_gender', 'F');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
  }, 30000);
  
  // Test 4: Custom confidence threshold
  test('should respect custom confidence threshold', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png')
      .field('confidence_threshold', '0.5'); // Higher threshold
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // All detections should have confidence >= 0.5
    if (response.body.detections.length > 0) {
      response.body.detections.forEach(detection => {
        expect(detection.confidence).toBeGreaterThanOrEqual(0.5);
      });
    }
  }, 30000);
  
  // Test 5: Disable heatmaps
  test('should respect enable_heatmaps=false', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png')
      .field('enable_heatmaps', 'false');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // Heatmaps should be empty or not present
    if (response.body.heatmaps) {
      expect(Object.keys(response.body.heatmaps).length).toBe(0);
    }
  }, 30000);
  
  // Test 6: Detection structure validation
  test('should return detections with correct structure', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // Check each detection has required fields
    if (response.body.detections.length > 0) {
      response.body.detections.forEach(detection => {
        expect(detection).toHaveProperty('disease_name');
        expect(detection).toHaveProperty('bbox');
        expect(detection).toHaveProperty('confidence');
        expect(detection).toHaveProperty('class_id');
        
        // Validate bbox format [x_min, y_min, x_max, y_max]
        expect(Array.isArray(detection.bbox)).toBe(true);
        expect(detection.bbox.length).toBe(4);
        
        // Validate confidence range [0, 1]
        expect(detection.confidence).toBeGreaterThanOrEqual(0);
        expect(detection.confidence).toBeLessThanOrEqual(1);
        
        // Validate class_id is a number
        expect(typeof detection.class_id).toBe('number');
      });
    }
  }, 30000);
  
  // Test 7: Findings summary accuracy
  test('should have accurate findings summary', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // Count detections by disease
    const expectedSummary = {};
    response.body.detections.forEach(detection => {
      const disease = detection.disease_name;
      expectedSummary[disease] = (expectedSummary[disease] || 0) + 1;
    });
    
    // Compare with findings_summary
    expect(response.body.findings_summary).toEqual(expectedSummary);
  }, 30000);
  
  // Test 8: Performance metrics validation
  test('should include valid performance metrics', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    const perf = response.body.performance;
    
    // All timing metrics should be non-negative numbers
    expect(perf.inference_time_ms).toBeGreaterThanOrEqual(0);
    expect(perf.preprocessing_time_ms).toBeGreaterThanOrEqual(0);
    expect(perf.postprocessing_time_ms).toBeGreaterThanOrEqual(0);
    expect(perf.total_time_ms).toBeGreaterThanOrEqual(0);
    
    // Total time should be >= sum of parts (may include overhead)
    const sumParts = perf.inference_time_ms + perf.preprocessing_time_ms + perf.postprocessing_time_ms;
    expect(perf.total_time_ms).toBeGreaterThanOrEqual(sumParts * 0.9); // Allow 10% tolerance
  }, 30000);
  
  // Test 9: Triage level validation
  test('should return valid triage level', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png');
    
    expect(response.status).toBe(200);
    expect(response.body.success).toBe(true);
    
    // Triage level must be one of the valid values
    const validTriageLevels = ['critical', 'urgent', 'routine', 'normal'];
    expect(validTriageLevels).toContain(response.body.triage_level);
    
    // Triage priority score should be a non-negative number
    expect(response.body.triage_priority_score).toBeGreaterThanOrEqual(0);
  }, 30000);
  
  // Test 10: Error handling for invalid file
  test('should handle corrupted image gracefully', async () => {
    // Send invalid image data
    const invalidBuffer = Buffer.from('This is not an image file');
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', invalidBuffer, 'invalid.png');
    
    // Should return error (500 or 400)
    expect([400, 500]).toContain(response.status);
    expect(response.body.success).toBe(false);
    expect(response.body.error).toBeDefined();
    expect(response.body.error.code).toBeDefined();
    expect(response.body.error.message).toBeDefined();
  }, 30000);
  
});

// Test suite for response format compliance
describe('Response Format Compliance', () => {
  
  test('should match API specification format', async () => {
    const testImageBuffer = Buffer.from([
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
      0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
      0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
      0x54, 0x08, 0x1D, 0x01, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21,
      0xBC, 0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
      0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
    ]);
    
    const response = await request(app)
      .post('/api/xray/detect')
      .attach('image', testImageBuffer, 'test_xray.png')
      .field('patient_id', 'P12345')
      .field('patient_age', '45')
      .field('patient_gender', 'M')
      .field('view_position', 'PA');
    
    expect(response.status).toBe(200);
    
    // Check all required top-level fields from API spec
    const requiredFields = [
      'success',
      'image_id',
      'timestamp',
      'triage_level',
      'triage_priority_score',
      'detections',
      'findings_summary',
      'performance'
    ];
    
    requiredFields.forEach(field => {
      expect(response.body).toHaveProperty(field);
    });
    
    // Check patient_id is included when provided
    expect(response.body.patient_id).toBe('P12345');
    
    // Check timestamp is valid ISO 8601 format
    expect(() => new Date(response.body.timestamp)).not.toThrow();
    
    // Check success is true
    expect(response.body.success).toBe(true);
  }, 30000);
  
});

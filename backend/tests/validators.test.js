/**
 * Validators Unit Tests
 * 
 * Tests for batch diagnosis file validation utilities
 */

const { validateBatchSize } = require('../utils/validators');

describe('validateBatchSize', () => {
  
  describe('File count validation', () => {
    
    test('should reject when no files provided', () => {
      const result = validateBatchSize([]);
      
      expect(result.valid).toBe(false);
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0].code).toBe('MISSING_IMAGES');
      expect(result.errors[0].message).toContain('ít nhất 1 ảnh');
    });
    
    test('should reject when null or undefined files', () => {
      const resultNull = validateBatchSize(null);
      const resultUndefined = validateBatchSize(undefined);
      
      expect(resultNull.valid).toBe(false);
      expect(resultNull.errors[0].code).toBe('MISSING_IMAGES');
      
      expect(resultUndefined.valid).toBe(false);
      expect(resultUndefined.errors[0].code).toBe('MISSING_IMAGES');
    });
    
    test('should reject when more than 10 files', () => {
      const files = Array(11).fill(null).map((_, i) => ({
        originalname: `test${i}.jpg`,
        size: 1024 * 1024 // 1MB
      }));
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0].code).toBe('TOO_MANY_IMAGES');
      expect(result.errors[0].message).toContain('Tối đa 10 ảnh');
    });
    
    test('should accept 1 file (minimum)', () => {
      const files = [{
        originalname: 'test.jpg',
        size: 1024 * 1024 // 1MB
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
    
    test('should accept 10 files (maximum)', () => {
      const files = Array(10).fill(null).map((_, i) => ({
        originalname: `test${i}.jpg`,
        size: 1024 * 1024 // 1MB each
      }));
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
  });
  
  describe('Individual file size validation', () => {
    
    test('should reject file larger than 10MB', () => {
      const files = [{
        originalname: 'large.jpg',
        size: 11 * 1024 * 1024 // 11MB
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      expect(result.errors).toHaveLength(1);
      expect(result.errors[0].code).toBe('FILE_TOO_LARGE');
      expect(result.errors[0].file).toBe('large.jpg');
      expect(result.errors[0].message).toContain('large.jpg');
      expect(result.errors[0].message).toContain('10MB');
    });
    
    test('should accept file exactly 10MB', () => {
      const files = [{
        originalname: 'exact.jpg',
        size: 10 * 1024 * 1024 // Exactly 10MB
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
    
    test('should reject multiple files exceeding 10MB each', () => {
      const files = [
        { originalname: 'file1.jpg', size: 11 * 1024 * 1024 },
        { originalname: 'file2.jpg', size: 12 * 1024 * 1024 },
        { originalname: 'file3.jpg', size: 5 * 1024 * 1024 } // Valid
      ];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      expect(result.errors.length).toBeGreaterThanOrEqual(2);
      
      const largeFileErrors = result.errors.filter(e => e.code === 'FILE_TOO_LARGE');
      expect(largeFileErrors).toHaveLength(2);
      expect(largeFileErrors[0].file).toBe('file1.jpg');
      expect(largeFileErrors[1].file).toBe('file2.jpg');
    });
  });
  
  describe('Total batch size validation', () => {
    
    test('should reject when total batch size exceeds 100MB', () => {
      const files = Array(10).fill(null).map((_, i) => ({
        originalname: `file${i}.jpg`,
        size: 11 * 1024 * 1024 // 11MB each = 110MB total
      }));
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      
      const batchSizeError = result.errors.find(e => e.code === 'BATCH_SIZE_EXCEEDED');
      expect(batchSizeError).toBeDefined();
      expect(batchSizeError.message).toContain('100MB');
    });
    
    test('should accept total batch size exactly 100MB', () => {
      const files = Array(10).fill(null).map((_, i) => ({
        originalname: `file${i}.jpg`,
        size: 10 * 1024 * 1024 // 10MB each = 100MB total
      }));
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
    
    test('should accept total batch size under 100MB', () => {
      const files = [
        { originalname: 'file1.jpg', size: 8 * 1024 * 1024 },
        { originalname: 'file2.jpg', size: 9 * 1024 * 1024 },
        { originalname: 'file3.jpg', size: 7 * 1024 * 1024 }
        // Total: 24MB, all files < 10MB each
      ];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
  });
  
  describe('Combined validation scenarios', () => {
    
    test('should report both individual file and batch size errors', () => {
      const files = [
        { originalname: 'file1.jpg', size: 15 * 1024 * 1024 }, // > 10MB
        { originalname: 'file2.jpg', size: 15 * 1024 * 1024 }, // > 10MB
        { originalname: 'file3.jpg', size: 20 * 1024 * 1024 }, // > 10MB
        { originalname: 'file4.jpg', size: 20 * 1024 * 1024 }, // > 10MB
        { originalname: 'file5.jpg', size: 20 * 1024 * 1024 }  // > 10MB
        // Total: 90MB but each file > 10MB
      ];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      
      const fileErrors = result.errors.filter(e => e.code === 'FILE_TOO_LARGE');
      expect(fileErrors.length).toBe(5);
    });
    
    test('should pass validation for typical valid batch', () => {
      const files = [
        { originalname: 'leaf1.jpg', size: 5 * 1024 * 1024 },
        { originalname: 'leaf2.jpg', size: 6 * 1024 * 1024 },
        { originalname: 'leaf3.jpg', size: 7 * 1024 * 1024 },
        { originalname: 'leaf4.jpg', size: 4 * 1024 * 1024 },
        { originalname: 'leaf5.jpg', size: 3 * 1024 * 1024 }
        // Total: 25MB, all files < 10MB
      ];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
  });
  
  describe('Edge cases', () => {
    
    test('should handle file without size property', () => {
      const files = [
        { originalname: 'file1.jpg' }, // Missing size
        { originalname: 'file2.jpg', size: 5 * 1024 * 1024 }
      ];
      
      const result = validateBatchSize(files);
      
      // Should treat missing size as 0
      expect(result.valid).toBe(true);
    });
    
    test('should handle file with zero size', () => {
      const files = [{
        originalname: 'empty.jpg',
        size: 0
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });
    
    test('should handle file without originalname', () => {
      const files = [{
        size: 15 * 1024 * 1024 // > 10MB but no name
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.valid).toBe(false);
      const error = result.errors.find(e => e.code === 'FILE_TOO_LARGE');
      expect(error).toBeDefined();
      expect(error.file).toBe('file_0'); // Fallback name
    });
  });
  
  describe('Return value structure', () => {
    
    test('should return correct structure for valid batch', () => {
      const files = [{
        originalname: 'test.jpg',
        size: 5 * 1024 * 1024
      }];
      
      const result = validateBatchSize(files);
      
      expect(result).toHaveProperty('valid');
      expect(result).toHaveProperty('errors');
      expect(typeof result.valid).toBe('boolean');
      expect(Array.isArray(result.errors)).toBe(true);
    });
    
    test('should return correct error structure', () => {
      const files = [{
        originalname: 'large.jpg',
        size: 15 * 1024 * 1024
      }];
      
      const result = validateBatchSize(files);
      
      expect(result.errors[0]).toHaveProperty('file');
      expect(result.errors[0]).toHaveProperty('code');
      expect(result.errors[0]).toHaveProperty('message');
      expect(typeof result.errors[0].code).toBe('string');
      expect(typeof result.errors[0].message).toBe('string');
    });
  });
});

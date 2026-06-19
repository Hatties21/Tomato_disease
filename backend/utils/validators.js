/**
 * Validators Utility
 * 
 * File validation functions for batch diagnosis feature
 */

/**
 * Validate batch size and file count
 * 
 * @param {Array<File>} files - Array of file objects from multer
 * @returns {Object} Validation result with errors if any
 * 
 * Validates:
 * - Min 1 file, max 10 files
 * - Each file max 10MB (10 * 1024 * 1024 bytes)
 * - Total batch max 100MB (100 * 1024 * 1024 bytes)
 * 
 * Requirements: 2.3, 2.4, 2.5
 */
function validateBatchSize(files) {
  const MAX_FILES = 10;
  const MIN_FILES = 1;
  const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB
  const MAX_BATCH_SIZE = 100 * 1024 * 1024; // 100MB
  
  const errors = [];
  
  // Check file count
  if (!files || files.length < MIN_FILES) {
    return {
      valid: false,
      errors: [{
        file: null,
        code: 'MISSING_IMAGES',
        message: `Vui lòng tải lên ít nhất ${MIN_FILES} ảnh`
      }]
    };
  }
  
  if (files.length > MAX_FILES) {
    return {
      valid: false,
      errors: [{
        file: null,
        code: 'TOO_MANY_IMAGES',
        message: `Tối đa ${MAX_FILES} ảnh mỗi lần`
      }]
    };
  }
  
  // Check individual file sizes
  files.forEach((file, index) => {
    if (file.size > MAX_FILE_SIZE) {
      errors.push({
        file: file.originalname || `file_${index}`,
        code: 'FILE_TOO_LARGE',
        message: `File "${file.originalname}" vượt quá 10MB`
      });
    }
  });
  
  // Check total batch size
  const totalSize = files.reduce((sum, file) => sum + (file.size || 0), 0);
  if (totalSize > MAX_BATCH_SIZE) {
    errors.push({
      file: null,
      code: 'BATCH_SIZE_EXCEEDED',
      message: `Tổng kích thước batch vượt quá 100MB (hiện tại: ${(totalSize / (1024 * 1024)).toFixed(2)}MB)`
    });
  }
  
  return {
    valid: errors.length === 0,
    errors: errors
  };
}

module.exports = {
  validateBatchSize
};

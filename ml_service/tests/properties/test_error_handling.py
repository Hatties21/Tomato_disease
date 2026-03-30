"""
Property-Based Tests for Error Handling

Properties tested:
- Property 48: Invalid Format Error Messages
- Property 49: Corrupted File Error Handling
- Property 50: Model Loading Error Handling
- Property 51: Inference Error Handling
- Property 52: Input Validation Error Messages
"""

import os
import sys
import pytest
import tempfile
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from components.error_handling import (
    ErrorCode,
    format_error_response,
    validate_file_path,
    validate_image_format,
    validate_confidence_threshold,
    validate_prediction_input,
    handle_file_error,
    handle_model_error
)


# ============================================================================
# Property 48: Invalid Format Error Messages
# **Validates: Requirements 16.1**
# ============================================================================

def test_property_48_invalid_format_error_messages():
    """
    Property 48: Invalid Format Error Messages
    
    For any invalid file format, the System should return a clear error message
    indicating supported formats.
    """
    # Test invalid formats
    invalid_files = ['test.txt', 'test.pdf', 'test.doc', 'test.mp4']
    
    for file in invalid_files:
        is_valid, error_msg = validate_image_format(file)
        
        # Property: Should be invalid
        assert not is_valid, f"{file} should be invalid"
        
        # Property: Error message should mention supported formats
        assert error_msg is not None
        assert 'Invalid file format' in error_msg or 'Supported' in error_msg
    
    print("✓ Property 48: Invalid format error messages PASSED")


# ============================================================================
# Property 49: Corrupted File Error Handling
# **Validates: Requirements 16.2**
# ============================================================================

def test_property_49_corrupted_file_error_handling():
    """
    Property 49: Corrupted File Error Handling
    
    For any corrupted or unreadable file, the System should return
    appropriate error response without crashing.
    """
    # Simulate file error
    error = IOError("Failed to read file")
    
    error_response = handle_file_error("test.png", error)
    
    # Property: Should return error response dict
    assert isinstance(error_response, dict)
    assert 'success' in error_response
    assert error_response['success'] == False
    assert 'error' in error_response
    
    # Property: Error should have code and message
    assert 'code' in error_response['error']
    assert 'message' in error_response['error']
    
    print("✓ Property 49: Corrupted file error handling PASSED")


# ============================================================================
# Property 50: Model Loading Error Handling
# **Validates: Requirements 16.3**
# ============================================================================

def test_property_50_model_loading_error_handling():
    """
    Property 50: Model Loading Error Handling
    
    For any model loading failure, the System should return appropriate
    error response with error code and message.
    """
    # Simulate model error
    error = RuntimeError("Model file not found")
    
    error_response = handle_model_error(error)
    
    # Property: Should return error response
    assert isinstance(error_response, dict)
    assert error_response['success'] == False
    
    # Property: Should have error code
    assert error_response['error']['code'] in [
        ErrorCode.MODEL_LOADING_FAILED,
        ErrorCode.INFERENCE_FAILED,
        ErrorCode.OUT_OF_MEMORY,
        ErrorCode.DEVICE_NOT_AVAILABLE
    ]
    
    print("✓ Property 50: Model loading error handling PASSED")


# ============================================================================
# Property 51: Inference Error Handling
# **Validates: Requirements 16.4**
# ============================================================================

def test_property_51_inference_error_handling():
    """
    Property 51: Inference Error Handling
    
    For any inference failure, the System should return error response
    without crashing the application.
    """
    # Test OOM error
    oom_error = RuntimeError("CUDA out of memory")
    response = handle_model_error(oom_error)
    
    assert response['error']['code'] == ErrorCode.OUT_OF_MEMORY
    assert 'memory' in response['error']['message'].lower()
    
    # Test GPU error
    gpu_error = RuntimeError("CUDA device not available")
    response = handle_model_error(gpu_error)
    
    assert response['error']['code'] == ErrorCode.DEVICE_NOT_AVAILABLE
    
    print("✓ Property 51: Inference error handling PASSED")


# ============================================================================
# Property 52: Input Validation Error Messages
# **Validates: Requirements 16.5**
# ============================================================================

def test_property_52_input_validation_error_messages():
    """
    Property 52: Input Validation Error Messages
    
    For any invalid input parameter, the System should return clear
    error message indicating what is wrong.
    """
    # Test invalid confidence threshold
    is_valid, error_msg = validate_confidence_threshold(1.5)
    assert not is_valid
    assert 'between 0.0 and 1.0' in error_msg
    
    # Test invalid confidence threshold (negative)
    is_valid, error_msg = validate_confidence_threshold(-0.1)
    assert not is_valid
    assert 'between 0.0 and 1.0' in error_msg
    
    # Test non-existent file
    is_valid, error_msg = validate_file_path("nonexistent_file.png")
    assert not is_valid
    assert 'not found' in error_msg.lower()
    
    print("✓ Property 52: Input validation error messages PASSED")


# ============================================================================
# Integration Tests
# ============================================================================

def test_error_code_definitions():
    """Test error code definitions"""
    # Verify error codes are defined
    assert hasattr(ErrorCode, 'INVALID_FILE_FORMAT')
    assert hasattr(ErrorCode, 'FILE_NOT_FOUND')
    assert hasattr(ErrorCode, 'MODEL_NOT_LOADED')
    assert hasattr(ErrorCode, 'INFERENCE_FAILED')
    
    # Verify error codes are integers
    assert isinstance(ErrorCode.INVALID_FILE_FORMAT, int)
    assert isinstance(ErrorCode.FILE_NOT_FOUND, int)
    
    print("✓ Error code definitions test passed")


def test_format_error_response():
    """Test error response formatting"""
    response = format_error_response(
        ErrorCode.INVALID_FILE_FORMAT,
        "Custom message",
        {'file': 'test.txt'}
    )
    
    # Verify structure
    assert 'success' in response
    assert response['success'] == False
    assert 'error' in response
    assert 'code' in response['error']
    assert 'message' in response['error']
    assert 'details' in response['error']
    
    # Verify values
    assert response['error']['code'] == ErrorCode.INVALID_FILE_FORMAT
    assert response['error']['message'] == "Custom message"
    assert response['error']['details']['file'] == 'test.txt'
    
    print("✓ Format error response test passed")


def test_validate_prediction_input():
    """Test complete prediction input validation"""
    # Create temp file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
    
    try:
        # Test valid input
        is_valid, error = validate_prediction_input(tmp_path, 0.5)
        assert is_valid
        assert error is None
        
        # Test invalid confidence
        is_valid, error = validate_prediction_input(tmp_path, 1.5)
        assert not is_valid
        assert error is not None
        assert error['error']['code'] == ErrorCode.INVALID_PARAMETERS
        
        print("✓ Validate prediction input test passed")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_validation_functions():
    """Test individual validation functions"""
    # Test confidence threshold validation
    assert validate_confidence_threshold(0.5)[0] == True
    assert validate_confidence_threshold(0.0)[0] == True
    assert validate_confidence_threshold(1.0)[0] == True
    assert validate_confidence_threshold(1.5)[0] == False
    assert validate_confidence_threshold(-0.1)[0] == False
    
    # Test image format validation
    assert validate_image_format('test.png')[0] == True
    assert validate_image_format('test.jpg')[0] == True
    assert validate_image_format('test.dcm')[0] == True
    assert validate_image_format('test.txt')[0] == False
    
    print("✓ Validation functions test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

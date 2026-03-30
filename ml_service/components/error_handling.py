"""
Error Handling and Validation Utilities

This module provides error handling, validation, and error response formatting
for the lung detection system.

Features:
- Error code definitions
- Input validation functions
- Error response formatting
- Validation decorators
"""

import os
import sys
from typing import Dict, Optional, Any, Callable
from pathlib import Path
from functools import wraps

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging


# ============================================================================
# Error Codes
# ============================================================================

class ErrorCode:
    """Error code definitions"""
    
    # Input validation errors (1000-1999)
    INVALID_FILE_FORMAT = 1001
    FILE_NOT_FOUND = 1002
    CORRUPTED_FILE = 1003
    INVALID_IMAGE_SIZE = 1004
    INVALID_PARAMETERS = 1005
    
    # Model errors (2000-2999)
    MODEL_NOT_LOADED = 2001
    MODEL_LOADING_FAILED = 2002
    INFERENCE_FAILED = 2003
    INVALID_MODEL_OUTPUT = 2004
    
    # Processing errors (3000-3999)
    PREPROCESSING_FAILED = 3001
    POSTPROCESSING_FAILED = 3002
    DETECTION_FAILED = 3003
    
    # System errors (4000-4999)
    OUT_OF_MEMORY = 4001
    DEVICE_NOT_AVAILABLE = 4002
    TIMEOUT = 4003
    UNKNOWN_ERROR = 4999


ERROR_MESSAGES = {
    ErrorCode.INVALID_FILE_FORMAT: "Invalid file format. Supported formats: DICOM, PNG, JPG",
    ErrorCode.FILE_NOT_FOUND: "File not found",
    ErrorCode.CORRUPTED_FILE: "File is corrupted or cannot be read",
    ErrorCode.INVALID_IMAGE_SIZE: "Invalid image size",
    ErrorCode.INVALID_PARAMETERS: "Invalid parameters provided",
    ErrorCode.MODEL_NOT_LOADED: "Model not loaded",
    ErrorCode.MODEL_LOADING_FAILED: "Failed to load model",
    ErrorCode.INFERENCE_FAILED: "Inference failed",
    ErrorCode.INVALID_MODEL_OUTPUT: "Invalid model output",
    ErrorCode.PREPROCESSING_FAILED: "Preprocessing failed",
    ErrorCode.POSTPROCESSING_FAILED: "Postprocessing failed",
    ErrorCode.DETECTION_FAILED: "Detection failed",
    ErrorCode.OUT_OF_MEMORY: "Out of memory",
    ErrorCode.DEVICE_NOT_AVAILABLE: "Device not available",
    ErrorCode.TIMEOUT: "Operation timed out",
    ErrorCode.UNKNOWN_ERROR: "Unknown error occurred"
}


# ============================================================================
# Error Response Formatting
# ============================================================================

def format_error_response(
    error_code: int,
    message: Optional[str] = None,
    details: Optional[Dict] = None
) -> Dict:
    """
    Format error response
    
    Args:
        error_code: Error code from ErrorCode class
        message: Custom error message (uses default if None)
        details: Additional error details
        
    Returns:
        Formatted error response dictionary
    """
    response = {
        'success': False,
        'error': {
            'code': error_code,
            'message': message or ERROR_MESSAGES.get(error_code, "Unknown error"),
        }
    }
    
    if details:
        response['error']['details'] = details
    
    return response


# ============================================================================
# Input Validation Functions
# ============================================================================

def validate_file_path(file_path: str) -> tuple[bool, Optional[str]]:
    """
    Validate file path
    
    Args:
        file_path: Path to file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not file_path:
        return False, "File path is empty"
    
    path = Path(file_path)
    
    if not path.exists():
        return False, f"File not found: {file_path}"
    
    if not path.is_file():
        return False, f"Path is not a file: {file_path}"
    
    return True, None


def validate_image_format(file_path: str) -> tuple[bool, Optional[str]]:
    """
    Validate image file format
    
    Args:
        file_path: Path to image file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    valid_extensions = {'.dcm', '.dicom', '.png', '.jpg', '.jpeg'}
    
    path = Path(file_path)
    extension = path.suffix.lower()
    
    if extension not in valid_extensions:
        return False, f"Invalid file format: {extension}. Supported: {', '.join(valid_extensions)}"
    
    return True, None


def validate_confidence_threshold(threshold: float) -> tuple[bool, Optional[str]]:
    """
    Validate confidence threshold
    
    Args:
        threshold: Confidence threshold value
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(threshold, (int, float)):
        return False, "Confidence threshold must be a number"
    
    if not 0.0 <= threshold <= 1.0:
        return False, "Confidence threshold must be between 0.0 and 1.0"
    
    return True, None


def validate_image_size(width: int, height: int, min_size: int = 32, max_size: int = 4096) -> tuple[bool, Optional[str]]:
    """
    Validate image dimensions
    
    Args:
        width: Image width
        height: Image height
        min_size: Minimum allowed dimension
        max_size: Maximum allowed dimension
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if width < min_size or height < min_size:
        return False, f"Image too small: {width}x{height}. Minimum: {min_size}x{min_size}"
    
    if width > max_size or height > max_size:
        return False, f"Image too large: {width}x{height}. Maximum: {max_size}x{max_size}"
    
    return True, None


def validate_batch_size(batch_size: int, max_batch: int = 32) -> tuple[bool, Optional[str]]:
    """
    Validate batch size
    
    Args:
        batch_size: Batch size
        max_batch: Maximum allowed batch size
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(batch_size, int):
        return False, "Batch size must be an integer"
    
    if batch_size < 1:
        return False, "Batch size must be at least 1"
    
    if batch_size > max_batch:
        return False, f"Batch size too large: {batch_size}. Maximum: {max_batch}"
    
    return True, None


# ============================================================================
# Validation Decorators
# ============================================================================

def validate_input(func: Callable) -> Callable:
    """
    Decorator to validate function inputs
    
    Usage:
        @validate_input
        def my_function(file_path: str):
            ...
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            # Call original function
            return func(*args, **kwargs)
        except FileNotFoundError as e:
            logging.error(f"File not found: {e}")
            return format_error_response(
                ErrorCode.FILE_NOT_FOUND,
                str(e)
            )
        except ValueError as e:
            logging.error(f"Invalid value: {e}")
            return format_error_response(
                ErrorCode.INVALID_PARAMETERS,
                str(e)
            )
        except Exception as e:
            logging.error(f"Unexpected error: {e}")
            return format_error_response(
                ErrorCode.UNKNOWN_ERROR,
                str(e)
            )
    
    return wrapper


# ============================================================================
# Error Handling Utilities
# ============================================================================

def handle_file_error(file_path: str, error: Exception) -> Dict:
    """
    Handle file-related errors
    
    Args:
        file_path: Path to file that caused error
        error: Exception that occurred
        
    Returns:
        Formatted error response
    """
    if isinstance(error, FileNotFoundError):
        return format_error_response(
            ErrorCode.FILE_NOT_FOUND,
            f"File not found: {file_path}"
        )
    elif isinstance(error, PermissionError):
        return format_error_response(
            ErrorCode.CORRUPTED_FILE,
            f"Permission denied: {file_path}"
        )
    else:
        return format_error_response(
            ErrorCode.CORRUPTED_FILE,
            f"Failed to read file: {file_path}",
            {'error': str(error)}
        )


def handle_model_error(error: Exception) -> Dict:
    """
    Handle model-related errors
    
    Args:
        error: Exception that occurred
        
    Returns:
        Formatted error response
    """
    error_str = str(error).lower()
    
    if 'out of memory' in error_str or 'oom' in error_str:
        return format_error_response(
            ErrorCode.OUT_OF_MEMORY,
            "Out of memory during inference"
        )
    elif 'cuda' in error_str or 'gpu' in error_str:
        return format_error_response(
            ErrorCode.DEVICE_NOT_AVAILABLE,
            "GPU device not available"
        )
    else:
        return format_error_response(
            ErrorCode.INFERENCE_FAILED,
            "Model inference failed",
            {'error': str(error)}
        )


def handle_preprocessing_error(error: Exception) -> Dict:
    """
    Handle preprocessing errors
    
    Args:
        error: Exception that occurred
        
    Returns:
        Formatted error response
    """
    return format_error_response(
        ErrorCode.PREPROCESSING_FAILED,
        "Image preprocessing failed",
        {'error': str(error)}
    )


# ============================================================================
# Validation Helper Functions
# ============================================================================

def validate_prediction_input(
    file_path: str,
    confidence_threshold: Optional[float] = None
) -> tuple[bool, Optional[Dict]]:
    """
    Validate prediction input parameters
    
    Args:
        file_path: Path to image file
        confidence_threshold: Optional confidence threshold
        
    Returns:
        Tuple of (is_valid, error_response)
    """
    # Validate file path
    is_valid, error_msg = validate_file_path(file_path)
    if not is_valid:
        return False, format_error_response(ErrorCode.FILE_NOT_FOUND, error_msg)
    
    # Validate file format
    is_valid, error_msg = validate_image_format(file_path)
    if not is_valid:
        return False, format_error_response(ErrorCode.INVALID_FILE_FORMAT, error_msg)
    
    # Validate confidence threshold if provided
    if confidence_threshold is not None:
        is_valid, error_msg = validate_confidence_threshold(confidence_threshold)
        if not is_valid:
            return False, format_error_response(ErrorCode.INVALID_PARAMETERS, error_msg)
    
    return True, None


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Test validation functions
    print("Testing validation functions...")
    
    # Test file path validation
    is_valid, error = validate_file_path("nonexistent.png")
    print(f"File path validation: {is_valid}, {error}")
    
    # Test image format validation
    is_valid, error = validate_image_format("test.txt")
    print(f"Image format validation: {is_valid}, {error}")
    
    # Test confidence threshold validation
    is_valid, error = validate_confidence_threshold(1.5)
    print(f"Confidence threshold validation: {is_valid}, {error}")
    
    # Test error response formatting
    error_response = format_error_response(
        ErrorCode.INVALID_FILE_FORMAT,
        details={'file': 'test.txt'}
    )
    print(f"Error response: {error_response}")

"""
Image Validator for Tomato Disease Detection

This module validates uploaded images before processing:
- Format validation (JPG, JPEG, PNG only)
- Size validation (max 10 MB)
- Dimension validation (224x224 to 4096x4096)
- Corruption detection

Requirements: 1.3, 1.4, 1.5, 1.6
"""

import os
from pathlib import Path
from PIL import Image

from config import (
    ALLOWED_FORMATS,
    MAX_FILE_SIZE,
    MIN_IMAGE_WIDTH,
    MIN_IMAGE_HEIGHT,
    MAX_IMAGE_WIDTH,
    MAX_IMAGE_HEIGHT
)


class ImageValidationError(Exception):
    """Custom exception for image validation errors"""
    pass


def validate_image(image_path):
    """
    Validate an image file for tomato disease detection
    
    Args:
        image_path: Path to image file (str or Path)
        
    Returns:
        dict: Validation result with structure:
            {
                "valid": bool,
                "error": str or None,
                "details": dict with image info
            }
    
    Raises:
        ImageValidationError: If validation fails critically
    """
    result = {
        "valid": False,
        "error": None,
        "details": {}
    }
    
    try:
        # Convert to Path object
        image_path = Path(image_path)
        
        # 1. Check if file exists
        if not image_path.exists():
            result["error"] = f"File không tồn tại: {image_path}"
            return result
        
        if not image_path.is_file():
            result["error"] = f"Đường dẫn không phải là file: {image_path}"
            return result
        
        # 2. Validate file format (extension)
        file_extension = image_path.suffix.lower()
        if file_extension not in ALLOWED_FORMATS:
            result["error"] = (
                f"Định dạng file không hợp lệ: {file_extension}. "
                f"Chỉ chấp nhận: {', '.join(ALLOWED_FORMATS)}"
            )
            return result
        
        # 3. Validate file size
        file_size = image_path.stat().st_size
        if file_size > MAX_FILE_SIZE:
            size_mb = file_size / (1024 * 1024)
            max_mb = MAX_FILE_SIZE / (1024 * 1024)
            result["error"] = (
                f"File quá lớn: {size_mb:.2f} MB. "
                f"Kích thước tối đa: {max_mb:.0f} MB"
            )
            return result
        
        # 4. Try to open and validate image
        try:
            with Image.open(image_path) as img:
                # Check if image is corrupted
                img.verify()
            
            # Reopen for getting dimensions (verify() closes the file)
            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode
                format_name = img.format
                
                # 5. Validate dimensions
                if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                    result["error"] = (
                        f"Ảnh quá nhỏ: {width}x{height}. "
                        f"Kích thước tối thiểu: {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}"
                    )
                    return result
                
                if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                    result["error"] = (
                        f"Ảnh quá lớn: {width}x{height}. "
                        f"Kích thước tối đa: {MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT}"
                    )
                    return result
                
                # 6. Check if image can be converted to RGB
                if mode not in ['RGB', 'RGBA', 'L', 'P']:
                    result["error"] = f"Chế độ màu không được hỗ trợ: {mode}"
                    return result
                
                # Store image details
                result["details"] = {
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": format_name,
                    "size_bytes": file_size,
                    "size_mb": round(file_size / (1024 * 1024), 2),
                    "path": str(image_path)
                }
        
        except (IOError, OSError) as e:
            result["error"] = f"Không thể đọc file ảnh: {str(e)}"
            return result
        
        except Exception as e:
            result["error"] = f"Ảnh bị lỗi hoặc không hợp lệ: {str(e)}"
            return result
        
        # All validations passed
        result["valid"] = True
        return result
    
    except Exception as e:
        result["error"] = f"Lỗi không xác định: {str(e)}"
        return result


def validate_image_strict(image_path):
    """
    Strict validation that raises exception on failure
    
    Args:
        image_path: Path to image file
        
    Returns:
        dict: Image details if valid
        
    Raises:
        ImageValidationError: If validation fails
    """
    result = validate_image(image_path)
    
    if not result["valid"]:
        raise ImageValidationError(result["error"])
    
    return result["details"]


def get_image_info(image_path):
    """
    Get image information without strict validation
    
    Args:
        image_path: Path to image file
        
    Returns:
        dict: Image information or None if failed
    """
    try:
        with Image.open(image_path) as img:
            return {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
                "size_bytes": Path(image_path).stat().st_size
            }
    except Exception:
        return None


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Image Validator - Test")
    print("=" * 80)
    
    # Test with a sample image (if exists)
    test_image = "test_image.jpg"
    
    if os.path.exists(test_image):
        print(f"\nTesting with: {test_image}")
        result = validate_image(test_image)
        
        if result["valid"]:
            print("✅ Validation PASSED")
            print("\nImage details:")
            for key, value in result["details"].items():
                print(f"  {key}: {value}")
        else:
            print("❌ Validation FAILED")
            print(f"Error: {result['error']}")
    else:
        print(f"\n⚠️  Test image not found: {test_image}")
        print("Create a test image to run validation test")
    
    print("\n" + "=" * 80)
    print("✅ Image Validator module loaded successfully!")
    print("=" * 80)

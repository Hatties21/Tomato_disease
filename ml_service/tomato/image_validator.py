"""
Image validator for tomato disease detection.

Validates format, file size, dimensions, and basic image readability before
the classifier receives an uploaded file.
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
    MAX_IMAGE_HEIGHT,
)


class ImageValidationError(Exception):
    """Raised when image validation fails."""


def validate_image(image_path):
    """
    Validate an image file for tomato disease detection.
    """
    result = {
        "valid": False,
        "error": None,
        "details": {},
    }

    try:
        image_path = Path(image_path)

        if not image_path.exists():
            result["error"] = f"File không tồn tại: {image_path}"
            return result

        if not image_path.is_file():
            result["error"] = f"Đường dẫn không phải là file: {image_path}"
            return result

        file_extension = image_path.suffix.lower()
        if file_extension not in ALLOWED_FORMATS:
            result["error"] = (
                f"Định dạng file không hợp lệ: {file_extension}. "
                f"Chỉ chấp nhận: {', '.join(ALLOWED_FORMATS)}"
            )
            return result

        file_size = image_path.stat().st_size
        if file_size > MAX_FILE_SIZE:
            size_mb = file_size / (1024 * 1024)
            max_mb = MAX_FILE_SIZE / (1024 * 1024)
            result["error"] = (
                f"File quá lớn: {size_mb:.2f} MB. "
                f"Kích thước tối đa: {max_mb:.0f} MB"
            )
            return result

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode
                format_name = img.format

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

                if mode not in ["RGB", "RGBA", "L", "P"]:
                    result["error"] = f"Chế độ màu không được hỗ trợ: {mode}"
                    return result

                result["details"] = {
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": format_name,
                    "size_bytes": file_size,
                    "size_mb": round(file_size / (1024 * 1024), 2),
                    "path": str(image_path),
                }

        except (IOError, OSError) as exc:
            result["error"] = f"Không thể đọc file ảnh: {exc}"
            return result
        except Exception as exc:
            result["error"] = f"Ảnh bị lỗi hoặc không hợp lệ: {exc}"
            return result

        result["valid"] = True
        return result

    except Exception as exc:
        result["error"] = f"Lỗi không xác định: {exc}"
        return result


def validate_image_strict(image_path):
    """
    Strict validation that raises ImageValidationError on failure.
    """
    result = validate_image(image_path)

    if not result["valid"]:
        raise ImageValidationError(result["error"])

    return result["details"]


def get_image_info(image_path):
    """
    Get image information without strict validation.
    """
    try:
        with Image.open(image_path) as img:
            return {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
                "size_bytes": Path(image_path).stat().st_size,
            }
    except Exception:
        return None


if __name__ == "__main__":
    print("=" * 80)
    print("Image Validator - Test")
    print("=" * 80)

    test_image = "test_image.jpg"

    if os.path.exists(test_image):
        print(f"\nTesting with: {test_image}")
        validation = validate_image(test_image)

        if validation["valid"]:
            print("Validation PASSED")
            print("\nImage details:")
            for key, value in validation["details"].items():
                print(f"  {key}: {value}")
        else:
            print("Validation FAILED")
            print(f"Error: {validation['error']}")
    else:
        print(f"\nTest image not found: {test_image}")
        print("Create a test image to run validation test")

    print("\n" + "=" * 80)
    print("Image Validator module loaded successfully.")
    print("=" * 80)

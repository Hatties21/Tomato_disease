"""
Unit tests for Image Validator

Tests validation logic for:
- File format validation
- File size validation
- Image dimension validation
- Corruption detection
"""

import pytest
import os
from pathlib import Path
from PIL import Image
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from image_validator import validate_image, validate_image_strict, ImageValidationError
from config import MAX_FILE_SIZE, MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT


class TestImageValidator:
    """Test suite for image validation"""
    
    @pytest.fixture
    def valid_image(self):
        """Create a valid test image"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img = Image.new('RGB', (512, 512), color='red')
            img.save(f.name, 'JPEG')
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def small_image(self):
        """Create an image that's too small"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img = Image.new('RGB', (100, 100), color='blue')
            img.save(f.name, 'JPEG')
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def large_image(self):
        """Create an image that's too large (dimensions)"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img = Image.new('RGB', (5000, 5000), color='green')
            img.save(f.name, 'JPEG')
            yield f.name
        os.unlink(f.name)
    
    def test_valid_image_jpg(self, valid_image):
        """Test validation of valid JPG image"""
        result = validate_image(valid_image)
        
        assert result["valid"] is True
        assert result["error"] is None
        assert result["details"]["width"] == 512
        assert result["details"]["height"] == 512
        assert result["details"]["format"] == "JPEG"
    
    def test_valid_image_png(self):
        """Test validation of valid PNG image"""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            fname = f.name
            img = Image.new('RGB', (512, 512), color='yellow')
            img.save(fname, 'PNG')
        
        try:
            result = validate_image(fname)
            
            assert result["valid"] is True
            assert result["details"]["format"] == "PNG"
        finally:
            try:
                os.unlink(fname)
            except:
                pass
    
    def test_invalid_format_gif(self):
        """Test rejection of GIF format"""
        with tempfile.NamedTemporaryFile(suffix='.gif', delete=False) as f:
            fname = f.name
            img = Image.new('RGB', (512, 512), color='purple')
            img.save(fname, 'GIF')
        
        try:
            result = validate_image(fname)
            
            assert result["valid"] is False
            assert "Định dạng file không hợp lệ" in result["error"]
            assert ".gif" in result["error"].lower()
        finally:
            try:
                os.unlink(fname)
            except:
                pass
    
    def test_invalid_format_bmp(self):
        """Test rejection of BMP format"""
        with tempfile.NamedTemporaryFile(suffix='.bmp', delete=False) as f:
            fname = f.name
            img = Image.new('RGB', (512, 512), color='orange')
            img.save(fname, 'BMP')
        
        try:
            result = validate_image(fname)
            
            assert result["valid"] is False
            assert "Định dạng file không hợp lệ" in result["error"]
        finally:
            try:
                os.unlink(fname)
            except:
                pass
    
    def test_image_too_small(self, small_image):
        """Test rejection of image with dimensions too small"""
        result = validate_image(small_image)
        
        assert result["valid"] is False
        assert "Ảnh quá nhỏ" in result["error"]
        assert "100x100" in result["error"]
    
    def test_image_too_large(self, large_image):
        """Test rejection of image with dimensions too large"""
        result = validate_image(large_image)
        
        assert result["valid"] is False
        assert "Ảnh quá lớn" in result["error"]
        assert "5000x5000" in result["error"]
    
    def test_file_not_found(self):
        """Test handling of non-existent file"""
        result = validate_image("nonexistent_file.jpg")
        
        assert result["valid"] is False
        assert "không tồn tại" in result["error"].lower()
    
    def test_corrupted_image(self):
        """Test detection of corrupted image"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            fname = f.name
            # Write invalid data
            f.write(b"This is not a valid image file")
            f.flush()
        
        try:
            result = validate_image(fname)
            
            assert result["valid"] is False
            assert result["error"] is not None
        finally:
            try:
                os.unlink(fname)
            except:
                pass
    
    def test_strict_validation_success(self, valid_image):
        """Test strict validation with valid image"""
        details = validate_image_strict(valid_image)
        
        assert details["width"] == 512
        assert details["height"] == 512
    
    def test_strict_validation_failure(self, small_image):
        """Test strict validation raises exception on failure"""
        with pytest.raises(ImageValidationError):
            validate_image_strict(small_image)
    
    def test_image_details_structure(self, valid_image):
        """Test that image details have correct structure"""
        result = validate_image(valid_image)
        
        assert "details" in result
        details = result["details"]
        
        # Check all required fields
        assert "width" in details
        assert "height" in details
        assert "mode" in details
        assert "format" in details
        assert "size_bytes" in details
        assert "size_mb" in details
        assert "path" in details
        
        # Check types
        assert isinstance(details["width"], int)
        assert isinstance(details["height"], int)
        assert isinstance(details["size_bytes"], int)
        assert isinstance(details["size_mb"], float)
    
    def test_grayscale_image(self):
        """Test validation of grayscale image"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            fname = f.name
            img = Image.new('L', (512, 512), color=128)
            img.save(fname, 'JPEG')
        
        try:
            result = validate_image(fname)
            
            # Grayscale should be valid (can be converted to RGB)
            assert result["valid"] is True
            assert result["details"]["mode"] == "L"
        finally:
            try:
                os.unlink(fname)
            except:
                pass
    
    def test_rgba_image(self):
        """Test validation of RGBA image (with transparency)"""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            fname = f.name
            img = Image.new('RGBA', (512, 512), color=(255, 0, 0, 128))
            img.save(fname, 'PNG')
        
        try:
            result = validate_image(fname)
            
            # RGBA should be valid
            assert result["valid"] is True
            assert result["details"]["mode"] == "RGBA"
        finally:
            try:
                os.unlink(fname)
            except:
                pass


# ============================================================================
# Property-Based Tests
# ============================================================================

@pytest.mark.property
class TestImageValidatorProperties:
    """Property-based tests for image validator"""
    
    def test_property_valid_formats_accepted(self):
        """Property: All allowed formats should be accepted"""
        allowed_formats = ['.jpg', '.jpeg', '.png']
        
        for fmt in allowed_formats:
            with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as f:
                fname = f.name
                img = Image.new('RGB', (512, 512), color='red')
                
                if fmt == '.png':
                    img.save(fname, 'PNG')
                else:
                    img.save(fname, 'JPEG')
            
            try:
                result = validate_image(fname)
                
                assert result["valid"] is True, f"Format {fmt} should be valid"
            finally:
                try:
                    os.unlink(fname)
                except:
                    pass
    
    def test_property_invalid_formats_rejected(self):
        """Property: All disallowed formats should be rejected"""
        invalid_formats = ['.gif', '.bmp', '.tiff', '.webp', '.svg']
        
        for fmt in invalid_formats:
            with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as f:
                fname = f.name
                # Just create a file with the extension
                f.write(b"dummy data")
                f.flush()
            
            try:
                result = validate_image(fname)
                
                assert result["valid"] is False, f"Format {fmt} should be rejected"
                assert "Định dạng file không hợp lệ" in result["error"]
            finally:
                try:
                    os.unlink(fname)
                except:
                    pass
    
    def test_property_dimensions_within_range(self):
        """Property: Images within dimension range should be valid"""
        valid_dimensions = [
            (224, 224),   # Minimum
            (512, 512),   # Medium
            (1024, 1024), # Large
            (2048, 2048), # Very large
            (4096, 4096), # Maximum
        ]
        
        for width, height in valid_dimensions:
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
                fname = f.name
                img = Image.new('RGB', (width, height), color='blue')
                img.save(fname, 'JPEG')
            
            try:
                result = validate_image(fname)
                
                assert result["valid"] is True, f"Dimensions {width}x{height} should be valid"
                assert result["details"]["width"] == width
                assert result["details"]["height"] == height
            finally:
                try:
                    os.unlink(fname)
                except:
                    pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

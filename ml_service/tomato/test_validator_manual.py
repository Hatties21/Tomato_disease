"""
Manual test script for Image Validator

This script demonstrates how to use the image validator with real images.
"""

from image_validator import validate_image, validate_image_strict, ImageValidationError
from PIL import Image
import os

def create_test_image():
    """Create a test image for demonstration"""
    test_image_path = "test_tomato_leaf.jpg"
    
    if not os.path.exists(test_image_path):
        # Create a simple test image
        img = Image.new('RGB', (800, 600), color=(34, 139, 34))  # Green color
        img.save(test_image_path, 'JPEG')
        print(f"✅ Created test image: {test_image_path}")
    
    return test_image_path


def test_valid_image():
    """Test with a valid image"""
    print("\n" + "="*80)
    print("TEST 1: Valid Image")
    print("="*80)
    
    image_path = create_test_image()
    result = validate_image(image_path)
    
    if result["valid"]:
        print("✅ Validation PASSED")
        print("\nImage Details:")
        for key, value in result["details"].items():
            print(f"  {key:20s}: {value}")
    else:
        print(f"❌ Validation FAILED: {result['error']}")


def test_invalid_format():
    """Test with invalid format"""
    print("\n" + "="*80)
    print("TEST 2: Invalid Format (GIF)")
    print("="*80)
    
    # Create a GIF file
    gif_path = "test_invalid.gif"
    img = Image.new('RGB', (800, 600), color='red')
    img.save(gif_path, 'GIF')
    
    result = validate_image(gif_path)
    
    if not result["valid"]:
        print("✅ Correctly rejected invalid format")
        print(f"Error message: {result['error']}")
    else:
        print("❌ Should have rejected GIF format")
    
    # Cleanup
    os.unlink(gif_path)


def test_image_too_small():
    """Test with image that's too small"""
    print("\n" + "="*80)
    print("TEST 3: Image Too Small")
    print("="*80)
    
    small_image = "test_small.jpg"
    img = Image.new('RGB', (100, 100), color='blue')
    img.save(small_image, 'JPEG')
    
    result = validate_image(small_image)
    
    if not result["valid"]:
        print("✅ Correctly rejected small image")
        print(f"Error message: {result['error']}")
    else:
        print("❌ Should have rejected small image")
    
    # Cleanup
    os.unlink(small_image)


def test_strict_validation():
    """Test strict validation mode"""
    print("\n" + "="*80)
    print("TEST 4: Strict Validation Mode")
    print("="*80)
    
    image_path = create_test_image()
    
    try:
        details = validate_image_strict(image_path)
        print("✅ Strict validation passed")
        print(f"Image size: {details['width']}x{details['height']}")
    except ImageValidationError as e:
        print(f"❌ Strict validation failed: {e}")


def test_nonexistent_file():
    """Test with non-existent file"""
    print("\n" + "="*80)
    print("TEST 5: Non-existent File")
    print("="*80)
    
    result = validate_image("nonexistent_image.jpg")
    
    if not result["valid"]:
        print("✅ Correctly handled non-existent file")
        print(f"Error message: {result['error']}")
    else:
        print("❌ Should have rejected non-existent file")


def main():
    """Run all tests"""
    print("="*80)
    print("IMAGE VALIDATOR - MANUAL TESTING")
    print("="*80)
    
    test_valid_image()
    test_invalid_format()
    test_image_too_small()
    test_strict_validation()
    test_nonexistent_file()
    
    print("\n" + "="*80)
    print("✅ ALL MANUAL TESTS COMPLETED!")
    print("="*80)
    
    # Cleanup test image
    if os.path.exists("test_tomato_leaf.jpg"):
        print("\nCleaning up test files...")
        os.unlink("test_tomato_leaf.jpg")
        print("✅ Cleanup complete")


if __name__ == "__main__":
    main()

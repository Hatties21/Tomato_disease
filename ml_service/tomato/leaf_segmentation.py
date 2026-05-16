"""
Leaf Segmentation - Crop leaf before classification

This module segments and crops the leaf from the image,
removing background to help model focus on the leaf itself.

This fixes Grad-CAM focusing on background instead of leaf.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path


def segment_leaf_simple(image_path, output_path=None):
    """
    Simple leaf segmentation using color thresholding
    
    Args:
        image_path: Path to input image
        output_path: Path to save cropped leaf (optional)
    
    Returns:
        cropped_leaf: PIL Image of cropped leaf
        mask: Binary mask of leaf
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define MULTIPLE ranges to capture full leaf (including diseased areas)
    # Range 1: Green (healthy leaf regions)
    lower_green = np.array([25, 30, 30])
    upper_green = np.array([95, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Range 2: Yellow-Brown (diseased spots - blight, mold, septoria)
    lower_yellow_brown = np.array([10, 20, 40])
    upper_yellow_brown = np.array([30, 255, 255])
    mask_yellow_brown = cv2.inRange(hsv, lower_yellow_brown, upper_yellow_brown)
    
    # Combine masks to capture full leaf including disease spots
    mask = cv2.bitwise_or(mask_green, mask_yellow_brown)
    
    # Morphological operations to clean up mask
    kernel = np.ones((5, 5), np.uint8)
    
    # Remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Fill holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Dilate to include edges
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        print("⚠️ No leaf detected, using original image")
        return Image.open(image_path), mask
    
    # Get largest contour (assume it's the leaf)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding (10% of width/height)
    padding_x = int(w * 0.1)
    padding_y = int(h * 0.1)
    
    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(img.shape[1], x + w + padding_x)
    y2 = min(img.shape[0], y + h + padding_y)
    
    # Crop leaf
    cropped = img[y1:y2, x1:x2]
    
    # Convert BGR to RGB
    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL Image
    cropped_pil = Image.fromarray(cropped_rgb)
    
    # Save if output path provided
    if output_path:
        cropped_pil.save(output_path)
        print(f"✅ Cropped leaf saved to: {output_path}")
    
    return cropped_pil, mask


def segment_leaf_grabcut(image_path, output_path=None):
    """
    Advanced leaf segmentation using GrabCut algorithm
    
    More accurate but slower than simple thresholding.
    
    Args:
        image_path: Path to input image
        output_path: Path to save cropped leaf (optional)
    
    Returns:
        cropped_leaf: PIL Image of cropped leaf
        mask: Binary mask of leaf
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    # Create initial mask
    mask = np.zeros(img.shape[:2], np.uint8)
    
    # Define rectangle around the leaf (assume leaf is in center 80%)
    h, w = img.shape[:2]
    margin_x = int(w * 0.1)
    margin_y = int(h * 0.1)
    rect = (margin_x, margin_y, w - 2*margin_x, h - 2*margin_y)
    
    # GrabCut
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    
    # Create binary mask
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    
    # Find contours
    contours, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        print("⚠️ No leaf detected, using original image")
        return Image.open(image_path), mask2
    
    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding
    padding_x = int(w * 0.1)
    padding_y = int(h * 0.1)
    
    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(img.shape[1], x + w + padding_x)
    y2 = min(img.shape[0], y + h + padding_y)
    
    # Crop
    cropped = img[y1:y2, x1:x2]
    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    cropped_pil = Image.fromarray(cropped_rgb)
    
    if output_path:
        cropped_pil.save(output_path)
        print(f"✅ Cropped leaf saved to: {output_path}")
    
    return cropped_pil, mask2


def preprocess_for_classification(image_path, method='simple'):
    """
    Preprocess image for classification by cropping leaf
    
    Args:
        image_path: Path to input image
        method: 'simple' or 'grabcut'
    
    Returns:
        cropped_leaf: PIL Image ready for classification
    """
    if method == 'simple':
        cropped_leaf, _ = segment_leaf_simple(image_path)
    elif method == 'grabcut':
        cropped_leaf, _ = segment_leaf_grabcut(image_path)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return cropped_leaf


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("Leaf Segmentation - Test")
    print("=" * 80)
    
    if len(sys.argv) < 2:
        print("\n💡 Usage: python leaf_segmentation.py <image_path>")
        print("Example: python leaf_segmentation.py test_image.jpg")
        sys.exit(0)
    
    image_path = sys.argv[1]
    
    print(f"\n📁 Input: {image_path}")
    
    # Test simple method
    print("\n🔍 Method 1: Simple thresholding")
    try:
        cropped, mask = segment_leaf_simple(image_path, "cropped_simple.jpg")
        print(f"✅ Cropped size: {cropped.size}")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    # Test GrabCut method
    print("\n🔍 Method 2: GrabCut")
    try:
        cropped, mask = segment_leaf_grabcut(image_path, "cropped_grabcut.jpg")
        print(f"✅ Cropped size: {cropped.size}")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    print("\n" + "=" * 80)
    print("✅ Test complete!")
    print("Check output files: cropped_simple.jpg, cropped_grabcut.jpg")
    print("=" * 80)

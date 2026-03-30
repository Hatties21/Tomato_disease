"""
Property-Based Tests for Data Augmentation

Tests Property 44: Data Augmentation Correctness
Validates: Requirements 14.4

Property: For any image and bounding boxes, after augmentation:
- Image dimensions match target size
- Bounding boxes remain valid
- Pixel values are normalized
- Augmentation is deterministic with same seed
"""

import sys
import os
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from hypothesis import given, strategies as st, assume, settings
import numpy as np
import torch

from components.data_augmentation import ChestXrayAugmentation


# Strategy for generating images
@st.composite
def image_strategy(draw):
    """Generate random grayscale images"""
    height = draw(st.integers(min_value=256, max_value=2048))
    width = draw(st.integers(min_value=256, max_value=2048))
    image = draw(st.integers(min_value=0, max_value=255)).astype(np.uint8)
    image = np.random.randint(0, 256, (height, width), dtype=np.uint8)
    return image


# Strategy for generating bounding boxes
@st.composite
def bbox_list_strategy(draw, image_shape):
    """Generate list of valid bounding boxes for an image"""
    height, width = image_shape
    n_boxes = draw(st.integers(min_value=0, max_value=5))
    
    bboxes = []
    for _ in range(n_boxes):
        x_min = draw(st.integers(min_value=0, max_value=max(1, width - 50)))
        y_min = draw(st.integers(min_value=0, max_value=max(1, height - 50)))
        x_max = draw(st.integers(min_value=x_min + 10, max_value=min(width, x_min + 200)))
        y_max = draw(st.integers(min_value=y_min + 10, max_value=min(height, y_min + 200)))
        bboxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
    
    return bboxes


class TestDataAugmentation:
    """Property-based tests for data augmentation"""
    
    @given(st.integers(min_value=256, max_value=1024),
           st.integers(min_value=256, max_value=1024))
    @settings(max_examples=50, deadline=None)
    def test_property_44_output_dimensions(self, target_h, target_w):
        """
        Property 44: Output Dimensions
        
        For any target size, augmented images should have exactly that size.
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(target_w, target_h),
            augment_train=True
        )
        
        # Create random image
        image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        bboxes = [[100, 100, 200, 200]]
        class_labels = [0]
        
        # Augment
        result = augmenter.augment(image, bboxes, class_labels, mode='train')
        
        # Property: Output dimensions should match target
        aug_image = result['image']
        assert aug_image.shape[1] == target_h, \
            f"Height should be {target_h}, got {aug_image.shape[1]}"
        assert aug_image.shape[2] == target_w, \
            f"Width should be {target_w}, got {aug_image.shape[2]}"
    
    @given(st.integers(min_value=1, max_value=5))
    @settings(max_examples=50, deadline=None)
    def test_property_44_bbox_validity_after_augmentation(self, n_boxes):
        """
        Property 44: Bounding Box Validity After Augmentation
        
        For any valid bounding boxes, after augmentation:
        - All boxes should remain valid (x_min < x_max, y_min < y_max)
        - All boxes should be within image bounds
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=True
        )
        
        # Create image and bounding boxes
        image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
        bboxes = []
        class_labels = []
        
        for i in range(n_boxes):
            x_min = np.random.randint(0, 800)
            y_min = np.random.randint(0, 800)
            x_max = x_min + np.random.randint(50, 200)
            y_max = y_min + np.random.randint(50, 200)
            bboxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
            class_labels.append(i % 3)
        
        # Augment
        result = augmenter.augment(image, bboxes, class_labels, mode='train')
        
        # Property: All bounding boxes should be valid
        for bbox in result['bboxes']:
            x_min, y_min, x_max, y_max = bbox
            
            # Check ordering
            assert x_min < x_max, f"x_min ({x_min}) should be < x_max ({x_max})"
            assert y_min < y_max, f"y_min ({y_min}) should be < y_max ({y_max})"
            
            # Check bounds
            assert x_min >= 0, f"x_min ({x_min}) should be >= 0"
            assert y_min >= 0, f"y_min ({y_min}) should be >= 0"
            assert x_max <= 512, f"x_max ({x_max}) should be <= 512"
            assert y_max <= 512, f"y_max ({y_max}) should be <= 512"
    
    @given(st.integers(min_value=0, max_value=255))
    @settings(max_examples=50, deadline=None)
    def test_property_44_normalization(self, pixel_value):
        """
        Property 44: Pixel Value Normalization
        
        For any image, after augmentation, pixel values should be normalized.
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=False  # No augmentation, only normalization
        )
        
        # Create uniform image
        image = np.full((512, 512), pixel_value, dtype=np.uint8)
        bboxes = []
        class_labels = []
        
        # Augment
        result = augmenter.augment(image, bboxes, class_labels, mode='test')
        
        # Property: Output should be a PyTorch tensor
        assert isinstance(result['image'], torch.Tensor), \
            "Output should be a PyTorch tensor"
        
        # Property: Pixel values should be normalized (approximately)
        # After normalization: (pixel/255 - 0.485) / 0.229
        aug_image = result['image']
        expected_value = (pixel_value / 255.0 - 0.485) / 0.229
        
        # Check if values are close to expected (within tolerance)
        mean_value = aug_image.mean().item()
        assert abs(mean_value - expected_value) < 0.1, \
            f"Normalized value should be close to {expected_value}, got {mean_value}"
    
    @given(st.integers(min_value=0, max_value=10000))
    @settings(max_examples=30, deadline=None)
    def test_property_44_deterministic_with_seed(self, seed):
        """
        Property 44: Deterministic Augmentation with Seed
        
        For any seed, augmentation should produce the same result when repeated.
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=True
        )
        
        # Create image and bounding boxes
        image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
        bboxes = [[100, 100, 300, 300], [400, 400, 600, 600]]
        class_labels = [0, 1]
        
        # Set seed and augment
        np.random.seed(seed)
        torch.manual_seed(seed)
        result1 = augmenter.augment(image, bboxes, class_labels, mode='train')
        
        # Reset seed and augment again
        np.random.seed(seed)
        torch.manual_seed(seed)
        result2 = augmenter.augment(image, bboxes, class_labels, mode='train')
        
        # Property: Results should be identical (within floating point tolerance)
        torch.testing.assert_close(result1['image'], result2['image'], 
                                  rtol=1e-5, atol=1e-5)
    
    @given(st.sampled_from(['train', 'val', 'test']))
    @settings(max_examples=30, deadline=None)
    def test_property_44_mode_consistency(self, mode):
        """
        Property 44: Mode Consistency
        
        For any mode, augmentation should apply appropriate transformations.
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=True,
            augment_val=False
        )
        
        # Create image
        image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
        bboxes = [[100, 100, 300, 300]]
        class_labels = [0]
        
        # Augment
        result = augmenter.augment(image, bboxes, class_labels, mode=mode)
        
        # Property: Should always return valid result
        assert 'image' in result, "Result should contain 'image' key"
        assert 'bboxes' in result, "Result should contain 'bboxes' key"
        assert 'class_labels' in result, "Result should contain 'class_labels' key"
        
        # Property: Image should be a tensor
        assert isinstance(result['image'], torch.Tensor), \
            "Image should be a PyTorch tensor"
        
        # Property: Image should have correct shape (C, H, W)
        assert result['image'].ndim == 3, "Image should be 3D tensor (C, H, W)"
        assert result['image'].shape[0] == 1, "Should have 1 channel (grayscale)"
    
    @given(st.integers(min_value=0, max_value=5))
    @settings(max_examples=50, deadline=None)
    def test_property_44_bbox_count_preservation(self, n_boxes):
        """
        Property 44: Bounding Box Count Preservation
        
        For any number of bounding boxes, augmentation should preserve
        boxes with sufficient visibility (>= 30%).
        """
        # Create augmenter
        augmenter = ChestXrayAugmentation(
            image_size=(512, 512),
            augment_train=False  # No geometric transforms to ensure preservation
        )
        
        # Create image and bounding boxes
        image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        bboxes = []
        class_labels = []
        
        for i in range(n_boxes):
            # Create boxes well within image bounds
            x_min = 50 + i * 80
            y_min = 50 + i * 80
            x_max = x_min + 60
            y_max = y_min + 60
            bboxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
            class_labels.append(i % 3)
        
        # Augment (test mode - no geometric transforms)
        result = augmenter.augment(image, bboxes, class_labels, mode='test')
        
        # Property: All boxes should be preserved (no geometric transforms)
        assert len(result['bboxes']) == n_boxes, \
            f"Expected {n_boxes} boxes, got {len(result['bboxes'])}"
        
        # Property: Class labels should be preserved
        assert len(result['class_labels']) == n_boxes, \
            f"Expected {n_boxes} labels, got {len(result['class_labels'])}"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

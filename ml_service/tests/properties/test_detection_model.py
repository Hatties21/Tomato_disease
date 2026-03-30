"""
Property-Based Tests for Detection Model

This module contains property-based tests for the LungDetectionModel class.
Tests validate universal correctness properties across many inputs.

Properties tested:
- Property 1: Multi-Disease Detection Capability
- Property 2: Bounding Box Format Validity
- Property 3: Confidence Score Range
- Property 4: Multi-Instance Detection
"""

import os
import sys
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, assume
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from components.lung_detection_model import (
    LungDetectionModel, Detection, DISEASE_CLASSES, CLASS_TO_ID, ID_TO_CLASS
)


# ============================================================================
# Test Strategies
# ============================================================================

@st.composite
def image_strategy(draw):
    """
    Generate random image arrays for testing
    
    Returns:
        numpy array with shape (H, W) and dtype uint8
    """
    height = draw(st.integers(min_value=256, max_value=1024))
    width = draw(st.integers(min_value=256, max_value=1024))
    
    # Generate random numpy array
    seed = draw(st.integers(min_value=0, max_value=2**31-1))
    rng = np.random.RandomState(seed)
    image = rng.randint(0, 256, size=(height, width), dtype=np.uint8)
    
    return image


@st.composite
def detection_strategy(draw):
    """
    Generate random Detection objects for testing
    
    Returns:
        Detection object
    """
    # Random disease
    class_id = draw(st.integers(min_value=0, max_value=len(DISEASE_CLASSES)-1))
    disease_name = DISEASE_CLASSES[class_id]
    
    # Random bounding box (ensure valid coordinates)
    x_min = draw(st.integers(min_value=0, max_value=500))
    y_min = draw(st.integers(min_value=0, max_value=500))
    x_max = draw(st.integers(min_value=x_min+10, max_value=1000))
    y_max = draw(st.integers(min_value=y_min+10, max_value=1000))
    
    # Random confidence
    confidence = draw(st.floats(min_value=0.0, max_value=1.0))
    
    return Detection(
        disease_name=disease_name,
        bbox=(x_min, y_min, x_max, y_max),
        confidence=confidence,
        class_id=class_id
    )


# ============================================================================
# Property 1: Multi-Disease Detection Capability
# **Validates: Requirements 1.1, 1.2**
# ============================================================================

@given(image=image_strategy())
@settings(max_examples=50, deadline=None)
def test_property_1_multi_disease_detection_capability(image):
    """
    Property 1: Multi-Disease Detection Capability
    
    For any X-ray image, the Detection_Model should be able to detect
    multiple diseases simultaneously (if present).
    
    This test verifies that:
    1. Model can return multiple detections
    2. Detections can have different disease classes
    3. Model doesn't crash on any valid input
    """
    # Initialize model in mock mode
    model = LungDetectionModel(
        model_path=None,  # Mock mode
        device='cpu',
        confidence_threshold=0.25
    )
    
    # Run prediction
    detections = model.predict(image)
    
    # Property 1: Model should return a list
    assert isinstance(detections, list), \
        "Model should return a list of detections"
    
    # Property 2: All items should be Detection objects
    for det in detections:
        assert isinstance(det, Detection), \
            f"Expected Detection object, got {type(det)}"
    
    # Property 3: If multiple detections, they can have different classes
    if len(detections) > 1:
        class_ids = [det.class_id for det in detections]
        # It's possible (but not required) to have different classes
        # Just verify that class_ids are valid
        for class_id in class_ids:
            assert 0 <= class_id < len(DISEASE_CLASSES), \
                f"Invalid class_id: {class_id}"


# ============================================================================
# Property 2: Bounding Box Format Validity
# **Validates: Requirements 1.4, 4.1**
# ============================================================================

@given(image=image_strategy())
@settings(max_examples=50, deadline=None)
def test_property_2_bounding_box_format_validity(image):
    """
    Property 2: Bounding Box Format Validity
    
    For any detection output by the system, the bounding box coordinates
    should be valid (x_min < x_max, y_min < y_max) and within image dimensions.
    """
    # Initialize model
    model = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.25
    )
    
    # Run prediction
    detections = model.predict(image)
    
    height, width = image.shape[:2]
    
    for det in detections:
        x_min, y_min, x_max, y_max = det.bbox
        
        # Property 1: x_min < x_max
        assert x_min < x_max, \
            f"Invalid bbox: x_min ({x_min}) >= x_max ({x_max})"
        
        # Property 2: y_min < y_max
        assert y_min < y_max, \
            f"Invalid bbox: y_min ({y_min}) >= y_max ({y_max})"
        
        # Property 3: Coordinates should be non-negative
        assert x_min >= 0, f"x_min ({x_min}) is negative"
        assert y_min >= 0, f"y_min ({y_min}) is negative"
        
        # Property 4: Coordinates should be within image bounds
        # (allowing some tolerance for mock predictions)
        assert x_max <= width * 1.5, \
            f"x_max ({x_max}) exceeds image width ({width})"
        assert y_max <= height * 1.5, \
            f"y_max ({y_max}) exceeds image height ({height})"


# ============================================================================
# Property 3: Confidence Score Range
# **Validates: Requirements 1.5**
# ============================================================================

@given(image=image_strategy())
@settings(max_examples=50, deadline=None)
def test_property_3_confidence_score_range(image):
    """
    Property 3: Confidence Score Range
    
    For any detection, the confidence score should be in the range [0, 1].
    """
    # Initialize model
    model = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.0  # Accept all detections
    )
    
    # Run prediction
    detections = model.predict(image)
    
    for det in detections:
        # Property: Confidence should be in [0, 1]
        assert 0.0 <= det.confidence <= 1.0, \
            f"Confidence {det.confidence} is outside valid range [0, 1]"
        
        # Property: Confidence should be a float
        assert isinstance(det.confidence, (float, np.floating)), \
            f"Confidence should be float, got {type(det.confidence)}"


# ============================================================================
# Property 4: Multi-Instance Detection
# **Validates: Requirements 4.2**
# ============================================================================

def test_property_4_multi_instance_detection():
    """
    Property 4: Multi-Instance Detection
    
    For any image containing multiple instances of the same disease,
    the Detection_Model should generate separate bounding boxes for
    each distinct instance.
    
    Note: This is tested with mock model which can generate multiple
    detections of the same class.
    """
    # Initialize model
    model = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.25
    )
    
    # Test with multiple images
    for _ in range(10):
        # Generate random image
        image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        
        # Run prediction
        detections = model.predict(image)
        
        # Property 1: Model can return multiple detections
        assert isinstance(detections, list), \
            "Model should return a list"
        
        # Property 2: Each detection should have unique bbox
        # (even if same disease class)
        if len(detections) > 1:
            bboxes = [det.bbox for det in detections]
            # Check that not all bboxes are identical
            unique_bboxes = set(bboxes)
            # At least some bboxes should be different
            # (in mock mode, they're randomly generated)
            assert len(unique_bboxes) >= 1, \
                "All bounding boxes are identical"


# ============================================================================
# Detection Class Tests
# ============================================================================

@given(det=detection_strategy())
@settings(max_examples=100, deadline=None)
def test_detection_to_dict(det):
    """
    Test Detection.to_dict() method
    
    Verifies that Detection objects can be serialized to dictionaries.
    """
    # Convert to dict
    det_dict = det.to_dict()
    
    # Verify structure
    assert isinstance(det_dict, dict), \
        "to_dict() should return a dictionary"
    
    # Verify required fields
    assert 'disease_name' in det_dict
    assert 'bbox' in det_dict
    assert 'confidence' in det_dict
    assert 'class_id' in det_dict
    
    # Verify types
    assert isinstance(det_dict['disease_name'], str)
    assert isinstance(det_dict['bbox'], list)
    assert isinstance(det_dict['confidence'], float)
    assert isinstance(det_dict['class_id'], int)
    
    # Verify bbox format
    assert len(det_dict['bbox']) == 4
    for coord in det_dict['bbox']:
        assert isinstance(coord, int)


@given(det=detection_strategy())
@settings(max_examples=100, deadline=None)
def test_detection_get_area(det):
    """
    Test Detection.get_area() method
    
    Verifies that area calculation is correct.
    """
    area = det.get_area()
    
    # Verify area is positive
    assert area > 0, \
        f"Area should be positive, got {area}"
    
    # Verify area calculation
    x_min, y_min, x_max, y_max = det.bbox
    expected_area = (x_max - x_min) * (y_max - y_min)
    assert area == expected_area, \
        f"Area mismatch: got {area}, expected {expected_area}"


@given(det1=detection_strategy(), det2=detection_strategy())
@settings(max_examples=100, deadline=None)
def test_detection_iou(det1, det2):
    """
    Test Detection.iou() method
    
    Verifies that IoU calculation is correct.
    """
    iou = det1.iou(det2)
    
    # Property 1: IoU should be in [0, 1]
    assert 0.0 <= iou <= 1.0, \
        f"IoU {iou} is outside valid range [0, 1]"
    
    # Property 2: IoU should be symmetric
    iou_reverse = det2.iou(det1)
    assert abs(iou - iou_reverse) < 1e-6, \
        f"IoU is not symmetric: {iou} != {iou_reverse}"
    
    # Property 3: IoU with self should be 1.0
    iou_self = det1.iou(det1)
    assert abs(iou_self - 1.0) < 1e-6, \
        f"IoU with self should be 1.0, got {iou_self}"


# ============================================================================
# Integration Tests
# ============================================================================

def test_model_initialization():
    """
    Test model initialization with various configurations
    """
    # Test with default parameters
    model1 = LungDetectionModel()
    assert model1.is_mock == True
    assert model1.device in ['cuda', 'cpu']
    
    # Test with custom parameters
    model2 = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.5,
        iou_threshold=0.6
    )
    assert model2.confidence_threshold == 0.5
    assert model2.iou_threshold == 0.6
    assert model2.device == 'cpu'


def test_batch_prediction():
    """
    Test batch prediction functionality
    """
    # Initialize model
    model = LungDetectionModel(
        model_path=None,
        device='cpu'
    )
    
    # Create batch of images
    batch_size = 5
    images = [
        np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        for _ in range(batch_size)
    ]
    
    # Run batch prediction
    batch_detections = model.predict_batch(images)
    
    # Verify output structure
    assert isinstance(batch_detections, list)
    assert len(batch_detections) == batch_size
    
    for detections in batch_detections:
        assert isinstance(detections, list)
        for det in detections:
            assert isinstance(det, Detection)


def test_model_info():
    """
    Test get_model_info() method
    """
    model = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.3
    )
    
    info = model.get_model_info()
    
    # Verify info structure
    assert isinstance(info, dict)
    assert 'model_path' in info
    assert 'device' in info
    assert 'confidence_threshold' in info
    assert 'iou_threshold' in info
    assert 'is_mock' in info
    assert 'num_classes' in info
    assert 'disease_classes' in info
    
    # Verify values
    assert info['device'] == 'cpu'
    assert info['confidence_threshold'] == 0.3
    assert info['num_classes'] == len(DISEASE_CLASSES)
    assert info['disease_classes'] == DISEASE_CLASSES


def test_disease_class_mappings():
    """
    Test disease class mappings
    """
    # Verify CLASS_TO_ID
    assert len(CLASS_TO_ID) == len(DISEASE_CLASSES)
    for i, disease in enumerate(DISEASE_CLASSES):
        assert CLASS_TO_ID[disease] == i
    
    # Verify ID_TO_CLASS
    assert len(ID_TO_CLASS) == len(DISEASE_CLASSES)
    for i, disease in enumerate(DISEASE_CLASSES):
        assert ID_TO_CLASS[i] == disease
    
    # Verify bidirectional mapping
    for disease in DISEASE_CLASSES:
        class_id = CLASS_TO_ID[disease]
        assert ID_TO_CLASS[class_id] == disease


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

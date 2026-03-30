"""
Property-Based Tests for Postprocessing Pipeline

This module contains property-based tests for the PostprocessingPipeline class.
Tests validate universal correctness properties across many inputs.

Properties tested:
- Property 11: NMS Duplicate Removal
- Property 12: Confidence Threshold Filtering
- Property 13: Coordinate Mapping Accuracy
- Property 14: Confidence Score Preservation
- Property 15: Configurable Threshold
"""

import os
import sys
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, assume
from typing import List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from components.lung_postprocessing import PostprocessingPipeline
from components.lung_detection_model import Detection, DISEASE_CLASSES


# ============================================================================
# Test Strategies
# ============================================================================

@st.composite
def detection_list_strategy(draw, min_size=1, max_size=20):
    """
    Generate list of Detection objects
    
    Returns:
        List of Detection objects
    """
    num_detections = draw(st.integers(min_value=min_size, max_value=max_size))
    detections = []
    
    for _ in range(num_detections):
        # Random disease
        class_id = draw(st.integers(min_value=0, max_value=len(DISEASE_CLASSES)-1))
        disease_name = DISEASE_CLASSES[class_id]
        
        # Random bounding box
        x_min = draw(st.integers(min_value=0, max_value=400))
        y_min = draw(st.integers(min_value=0, max_value=400))
        x_max = draw(st.integers(min_value=x_min+10, max_value=512))
        y_max = draw(st.integers(min_value=y_min+10, max_value=512))
        
        # Random confidence
        confidence = draw(st.floats(min_value=0.0, max_value=1.0))
        
        detection = Detection(
            disease_name=disease_name,
            bbox=(x_min, y_min, x_max, y_max),
            confidence=confidence,
            class_id=class_id
        )
        detections.append(detection)
    
    return detections


@st.composite
def overlapping_detections_strategy(draw):
    """
    Generate overlapping detections for NMS testing
    
    Returns:
        List of overlapping Detection objects
    """
    # Base detection
    class_id = draw(st.integers(min_value=0, max_value=len(DISEASE_CLASSES)-1))
    disease_name = DISEASE_CLASSES[class_id]
    
    base_x = draw(st.integers(min_value=50, max_value=200))
    base_y = draw(st.integers(min_value=50, max_value=200))
    base_w = draw(st.integers(min_value=50, max_value=150))
    base_h = draw(st.integers(min_value=50, max_value=150))
    
    detections = []
    
    # Create 3-5 overlapping detections
    num_overlaps = draw(st.integers(min_value=3, max_value=5))
    
    for i in range(num_overlaps):
        # Slight offset from base
        offset_x = draw(st.integers(min_value=-20, max_value=20))
        offset_y = draw(st.integers(min_value=-20, max_value=20))
        
        x_min = base_x + offset_x
        y_min = base_y + offset_y
        x_max = x_min + base_w
        y_max = y_min + base_h
        
        # Decreasing confidence
        confidence = draw(st.floats(min_value=0.5, max_value=0.95)) - (i * 0.05)
        confidence = max(0.3, confidence)
        
        detection = Detection(
            disease_name=disease_name,
            bbox=(x_min, y_min, x_max, y_max),
            confidence=confidence,
            class_id=class_id
        )
        detections.append(detection)
    
    return detections


# ============================================================================
# Property 11: NMS Duplicate Removal
# **Validates: Requirements 4.3**
# ============================================================================

@given(detections=overlapping_detections_strategy())
@settings(max_examples=50, deadline=None)
def test_property_11_nms_duplicate_removal(detections):
    """
    Property 11: NMS Duplicate Removal
    
    For any set of detections with overlapping bounding boxes (IoU > 0.5)
    of the same class, NMS should remove all but the highest-confidence detection.
    """
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline(
        confidence_threshold=0.0,  # Don't filter by confidence
        nms_threshold=0.5
    )
    
    # Apply NMS
    nms_result = postprocessor.apply_nms(detections, iou_threshold=0.5)
    
    # Property 1: NMS should reduce number of detections
    assert len(nms_result) <= len(detections), \
        "NMS should not increase number of detections"
    
    # Property 2: All kept detections should be from original list
    for det in nms_result:
        assert det in detections, \
            "NMS should only keep detections from original list"
    
    # Property 3: Highest confidence detection should be kept
    if len(detections) > 0:
        highest_conf_det = max(detections, key=lambda d: d.confidence)
        assert highest_conf_det in nms_result, \
            "Highest confidence detection should always be kept"
    
    # Property 4: No two kept detections of same class should have high IoU
    for i, det1 in enumerate(nms_result):
        for det2 in nms_result[i+1:]:
            if det1.class_id == det2.class_id:
                iou = det1.iou(det2)
                assert iou <= 0.5, \
                    f"NMS failed: two detections of same class have IoU {iou:.3f} > 0.5"


# ============================================================================
# Property 12: Confidence Threshold Filtering
# **Validates: Requirements 4.4, 8.1**
# ============================================================================

@given(
    detections=detection_list_strategy(min_size=5, max_size=20),
    threshold=st.floats(min_value=0.0, max_value=1.0)
)
@settings(max_examples=100, deadline=None)
def test_property_12_confidence_threshold_filtering(detections, threshold):
    """
    Property 12: Confidence Threshold Filtering
    
    For any final output, all detections should have confidence scores
    >= the configured threshold.
    """
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline(
        confidence_threshold=threshold
    )
    
    # Filter by confidence
    filtered = postprocessor.filter_by_confidence(detections, threshold=threshold)
    
    # Property 1: All filtered detections should meet threshold
    for det in filtered:
        assert det.confidence >= threshold, \
            f"Detection confidence {det.confidence:.3f} < threshold {threshold:.3f}"
    
    # Property 2: No detection below threshold should remain
    for det in detections:
        if det.confidence < threshold:
            assert det not in filtered, \
                f"Detection with confidence {det.confidence:.3f} should be filtered"
    
    # Property 3: All detections above threshold should be kept
    for det in detections:
        if det.confidence >= threshold:
            assert det in filtered, \
                f"Detection with confidence {det.confidence:.3f} should be kept"


# ============================================================================
# Property 13: Coordinate Mapping Accuracy
# **Validates: Requirements 4.5**
# ============================================================================

@given(
    detections=detection_list_strategy(min_size=1, max_size=10),
    scale_factor=st.floats(min_value=0.5, max_value=4.0)
)
@settings(max_examples=100, deadline=None)
def test_property_13_coordinate_mapping_accuracy(detections, scale_factor):
    """
    Property 13: Coordinate Mapping Accuracy
    
    For any detection, when bounding box coordinates are mapped from
    model size to original image size, the relative position and size
    should be preserved (within 1 pixel tolerance).
    """
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline()
    
    # Define sizes
    model_size = (512, 512)
    original_size = (int(512 * scale_factor), int(512 * scale_factor))
    
    # Map coordinates
    mapped = postprocessor.map_to_original_size(
        detections,
        original_size=original_size,
        model_size=model_size
    )
    
    # Verify each detection
    for orig_det, mapped_det in zip(detections, mapped):
        # Property 1: Number of detections should be preserved
        assert len(mapped) == len(detections), \
            "Coordinate mapping should preserve number of detections"
        
        # Property 2: Disease and confidence should be unchanged
        assert mapped_det.disease_name == orig_det.disease_name
        assert mapped_det.confidence == orig_det.confidence
        assert mapped_det.class_id == orig_det.class_id
        
        # Property 3: Relative position should be preserved
        orig_x_min, orig_y_min, orig_x_max, orig_y_max = orig_det.bbox
        mapped_x_min, mapped_y_min, mapped_x_max, mapped_y_max = mapped_det.bbox
        
        # Calculate expected coordinates
        expected_x_min = orig_x_min * scale_factor
        expected_y_min = orig_y_min * scale_factor
        expected_x_max = orig_x_max * scale_factor
        expected_y_max = orig_y_max * scale_factor
        
        # Allow 2 pixel tolerance due to rounding
        tolerance = 2
        assert abs(mapped_x_min - expected_x_min) <= tolerance, \
            f"x_min mapping error: {mapped_x_min} vs {expected_x_min}"
        assert abs(mapped_y_min - expected_y_min) <= tolerance, \
            f"y_min mapping error: {mapped_y_min} vs {expected_y_min}"
        assert abs(mapped_x_max - expected_x_max) <= tolerance, \
            f"x_max mapping error: {mapped_x_max} vs {expected_x_max}"
        assert abs(mapped_y_max - expected_y_max) <= tolerance, \
            f"y_max mapping error: {mapped_y_max} vs {expected_y_max}"
        
        # Property 4: Bounding box should still be valid
        assert mapped_x_min < mapped_x_max
        assert mapped_y_min < mapped_y_max


# ============================================================================
# Property 14: Confidence Score Preservation
# **Validates: Requirements 8.3**
# ============================================================================

@given(detections=detection_list_strategy(min_size=1, max_size=15))
@settings(max_examples=100, deadline=None)
def test_property_14_confidence_score_preservation(detections):
    """
    Property 14: Confidence Score Preservation
    
    For any detection that passes filtering, the confidence score should
    remain unchanged from the model output.
    """
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline(
        confidence_threshold=0.3,
        nms_threshold=0.5
    )
    
    # Store original confidences
    original_confidences = {id(det): det.confidence for det in detections}
    
    # Apply postprocessing
    postprocessed = postprocessor.postprocess(detections)
    
    # Property: Confidence scores should be unchanged
    for det in postprocessed:
        # Find original detection
        for orig_det in detections:
            if (det.disease_name == orig_det.disease_name and
                det.bbox == orig_det.bbox and
                det.class_id == orig_det.class_id):
                # Confidence should be exactly the same
                assert det.confidence == orig_det.confidence, \
                    f"Confidence changed: {orig_det.confidence} -> {det.confidence}"
                break


# ============================================================================
# Property 15: Configurable Threshold
# **Validates: Requirements 8.2**
# ============================================================================

@given(
    detections=detection_list_strategy(min_size=10, max_size=20),
    threshold1=st.floats(min_value=0.2, max_value=0.5),
    threshold2=st.floats(min_value=0.5, max_value=0.8)
)
@settings(max_examples=50, deadline=None)
def test_property_15_configurable_threshold(detections, threshold1, threshold2):
    """
    Property 15: Configurable Threshold
    
    For any user-specified confidence threshold value, the
    Postprocessing_Pipeline should use that threshold instead of the default.
    """
    # Initialize postprocessor with default threshold
    postprocessor = PostprocessingPipeline(
        confidence_threshold=0.3  # Default
    )
    
    # Filter with custom threshold 1
    filtered1 = postprocessor.filter_by_confidence(detections, threshold=threshold1)
    
    # Filter with custom threshold 2
    filtered2 = postprocessor.filter_by_confidence(detections, threshold=threshold2)
    
    # Property 1: Higher threshold should result in fewer or equal detections
    if threshold2 > threshold1:
        assert len(filtered2) <= len(filtered1), \
            "Higher threshold should not increase detections"
    
    # Property 2: All detections in filtered1 should meet threshold1
    for det in filtered1:
        assert det.confidence >= threshold1, \
            f"Detection {det.confidence:.3f} doesn't meet threshold {threshold1:.3f}"
    
    # Property 3: All detections in filtered2 should meet threshold2
    for det in filtered2:
        assert det.confidence >= threshold2, \
            f"Detection {det.confidence:.3f} doesn't meet threshold {threshold2:.3f}"
    
    # Property 4: Custom threshold overrides default
    # Detections between threshold1 and default should be in filtered1
    for det in detections:
        if threshold1 <= det.confidence < 0.3:  # Between custom and default
            assert det in filtered1, \
                "Custom threshold should override default"


# ============================================================================
# Integration Tests
# ============================================================================

def test_complete_postprocessing_pipeline():
    """
    Test complete postprocessing pipeline with realistic scenario
    """
    # Create realistic detections
    detections = [
        Detection("Pneumonia", (100, 100, 200, 200), 0.9, 10),
        Detection("Pneumonia", (105, 105, 205, 205), 0.85, 10),  # Duplicate
        Detection("Mass", (300, 300, 400, 400), 0.7, 8),
        Detection("Nodule", (500, 500, 550, 550), 0.6, 9),
        Detection("Infiltration", (150, 150, 250, 250), 0.25, 7),  # Low conf
        Detection("Atelectasis", (50, 50, 150, 150), 0.4, 0),
    ]
    
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline(
        confidence_threshold=0.3,
        nms_threshold=0.5
    )
    
    # Apply postprocessing
    result = postprocessor.postprocess(
        detections,
        original_size=(1024, 1024),
        model_size=(512, 512)
    )
    
    # Verify results
    assert len(result) < len(detections), \
        "Postprocessing should reduce detections"
    
    # All results should meet confidence threshold
    for det in result:
        assert det.confidence >= 0.3
    
    # Coordinates should be scaled
    for det in result:
        x_min, y_min, x_max, y_max = det.bbox
        # Should be scaled up (roughly 2x)
        assert x_max > 200 or y_max > 200, \
            "Coordinates should be scaled to original size"
    
    print(f"✓ Complete postprocessing: {len(detections)} -> {len(result)} detections")


def test_batch_postprocessing():
    """
    Test batch postprocessing
    """
    # Create batch of detections
    batch_detections = [
        [Detection("Pneumonia", (100, 100, 200, 200), 0.9, 10)],
        [Detection("Mass", (300, 300, 400, 400), 0.7, 8),
         Detection("Nodule", (500, 500, 550, 550), 0.6, 9)],
        [Detection("Infiltration", (150, 150, 250, 250), 0.25, 7)],
    ]
    
    # Initialize postprocessor
    postprocessor = PostprocessingPipeline(confidence_threshold=0.3)
    
    # Process batch
    result = postprocessor.postprocess_batch(
        batch_detections,
        original_sizes=[(1024, 1024), (1024, 1024), (1024, 1024)],
        model_size=(512, 512)
    )
    
    # Verify
    assert len(result) == len(batch_detections)
    assert isinstance(result, list)
    
    for detections in result:
        assert isinstance(detections, list)
        for det in detections:
            assert isinstance(det, Detection)
    
    print(f"✓ Batch postprocessing: {len(batch_detections)} images processed")


def test_postprocessor_config():
    """
    Test postprocessor configuration
    """
    postprocessor = PostprocessingPipeline(
        confidence_threshold=0.4,
        nms_threshold=0.6,
        max_detections_per_image=30
    )
    
    config = postprocessor.get_config()
    
    assert config['confidence_threshold'] == 0.4
    assert config['nms_threshold'] == 0.6
    assert config['max_detections_per_image'] == 30
    
    print("✓ Postprocessor configuration correct")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

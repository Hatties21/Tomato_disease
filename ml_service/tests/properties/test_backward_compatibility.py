"""
Property-Based Tests for Backward Compatibility

This module tests that the upgraded lung prediction pipeline maintains
backward compatibility with the existing /diagnose endpoint.

Properties tested:
- Property 34: Legacy Endpoint Format Preservation
- Property 35: Lung Probability Field
- Property 36: Additive Field Changes
- Property 37: Error Response Compatibility
"""

import os
import sys
import json
import pytest
import numpy as np
from pathlib import Path
from hypothesis import given, strategies as st, settings, assume, HealthCheck
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Import only what we need to avoid TensorFlow loading issues
from pipelines.lung_prediction_pipeline import PredictionResult, Detection


# ============================================================================
# Test Fixtures and Helpers
# ============================================================================

@pytest.fixture
def sample_xray_image(tmp_path):
    """Create a sample X-ray image for testing"""
    from PIL import Image
    
    # Create a simple grayscale image
    img = Image.new('L', (512, 512), color=128)
    img_path = tmp_path / "test_xray.png"
    img.save(img_path)
    
    return str(img_path)


@pytest.fixture
def mock_prediction_result():
    """Create a mock PredictionResult for testing"""
    detections = [
        Detection(
            disease_name="Pneumonia",
            bbox=(100, 100, 200, 200),
            confidence=0.85,
            class_id=10
        ),
        Detection(
            disease_name="Infiltration",
            bbox=(150, 150, 250, 250),
            confidence=0.65,
            class_id=7
        ),
        Detection(
            disease_name="Atelectasis",
            bbox=(50, 50, 150, 150),
            confidence=0.45,
            class_id=0
        )
    ]
    
    result = PredictionResult(
        image_id="test_001",
        patient_id="P12345",
        patient_age=45,
        patient_gender="M",
        view_position="PA",
        detections=detections,
        triage_level="urgent",
        triage_priority_score=70,
        heatmaps={
            "Pneumonia": "/uploads/heatmaps/test_001_Pneumonia.json",
            "Infiltration": "/uploads/heatmaps/test_001_Infiltration.json"
        },
        inference_time_ms=2340.5,
        preprocessing_time_ms=120.3,
        postprocessing_time_ms=85.2,
        total_time_ms=2546.0,
        max_confidence=0.85,
        primary_disease="Pneumonia"
    )
    
    return result


# ============================================================================
# Property 34: Legacy Endpoint Format Preservation
# ============================================================================

# Feature: xray-lung-detection-upgrade, Property 34: Legacy Endpoint Format Preservation
def test_property_34_legacy_endpoint_format_preservation(sample_xray_image, mock_prediction_result):
    """
    Property 34: For any request to the /diagnose endpoint with an X-ray image,
    the response should contain all existing fields (lung probability, explanations)
    in the original format.
    
    Validates: Requirements 10.1
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Mock the LungPredictionPipeline to return our mock result
    with patch('pipelines.lung_prediction_pipeline.LungPredictionPipeline') as MockPipeline:
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.predict_complete.return_value = mock_prediction_result
        MockPipeline.return_value = mock_pipeline_instance
        
        # Mock MODELS to include lung model
        with patch('predict.MODELS', {'lung': {'model': Mock(), 'type': 'cnn'}}):
            # Create payload with X-ray image
            payload = {
                'Age': 45,
                'Gender': 1,
                'xray_path': sample_xray_image,
                'patient_id': 'P12345'
            }
            
            # Call predict function
            result = predict(payload)
            
            # Verify response structure
            assert 'probabilities' in result, "Response must contain 'probabilities' field"
            assert 'explanations' in result, "Response must contain 'explanations' field"
            
            # Verify lung probability field exists
            assert 'lung' in result['probabilities'], "probabilities must contain 'lung' field"
            
            # Verify lung probability is a number
            assert isinstance(result['probabilities']['lung'], (int, float)), \
                "lung probability must be a number"
            
            # Verify lung explanations exist
            assert 'lung' in result['explanations'], "explanations must contain 'lung' field"
            
            # Verify explanations structure
            lung_exp = result['explanations']['lung']
            assert isinstance(lung_exp, dict), "lung explanations must be a dictionary"


# ============================================================================
# Property 35: Lung Probability Field
# ============================================================================

# Feature: xray-lung-detection-upgrade, Property 35: Lung Probability Field
@given(
    confidence1=st.floats(min_value=0.3, max_value=1.0),
    confidence2=st.floats(min_value=0.3, max_value=1.0),
    confidence3=st.floats(min_value=0.3, max_value=1.0)
)
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_35_lung_probability_field(confidence1, confidence2, confidence3, tmp_path):
    """
    Property 35: For any response from the /diagnose endpoint, the lung probability
    field should equal the highest disease confidence score from the upgraded pipeline.
    
    Validates: Requirements 10.2
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Create sample image inside the test
    from PIL import Image
    img = Image.new('L', (512, 512), color=128)
    img_path = tmp_path / "test_xray.png"
    img.save(img_path)
    sample_xray_image = str(img_path)
    
    # Create detections with given confidences
    detections = [
        Detection(
            disease_name="Pneumonia",
            bbox=(100, 100, 200, 200),
            confidence=confidence1,
            class_id=10
        ),
        Detection(
            disease_name="Infiltration",
            bbox=(150, 150, 250, 250),
            confidence=confidence2,
            class_id=7
        ),
        Detection(
            disease_name="Atelectasis",
            bbox=(50, 50, 150, 150),
            confidence=confidence3,
            class_id=0
        )
    ]
    
    # Calculate expected max confidence
    expected_max = max(confidence1, confidence2, confidence3)
    
    # Create mock result
    mock_result = PredictionResult(
        image_id="test_001",
        detections=detections,
        triage_level="routine",
        max_confidence=expected_max,
        primary_disease="Pneumonia"
    )
    
    # Mock the pipeline
    with patch('pipelines.lung_prediction_pipeline.LungPredictionPipeline') as MockPipeline:
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.predict_complete.return_value = mock_result
        MockPipeline.return_value = mock_pipeline_instance
        
        # Mock MODELS to include lung model
        with patch('predict.MODELS', {'lung': {'model': Mock(), 'type': 'cnn'}}):
            # Create payload
            payload = {
                'Age': 45,
                'Gender': 1,
                'xray_path': sample_xray_image
            }
            
            # Call predict
            result = predict(payload)
            
            # Verify lung probability equals max confidence
            lung_prob = result['probabilities']['lung']
            expected_prob = round(expected_max * 100, 2)
            
            assert abs(lung_prob - expected_prob) < 0.01, \
                f"lung probability {lung_prob} should equal max confidence {expected_prob}"
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.predict_complete.return_value = mock_result
        MockPipeline.return_value = mock_pipeline_instance
        
        # Create payload
        payload = {
            'Age': 45,
            'Gender': 1,
            'xray_path': sample_xray_image
        }
        
        # Call predict
        result = predict(payload)
        
        # Verify lung probability equals max confidence
        lung_prob = result['probabilities']['lung']
        expected_prob = round(expected_max * 100, 2)
        
        assert abs(lung_prob - expected_prob) < 0.01, \
            f"lung probability {lung_prob} should equal max confidence {expected_prob}"


# ============================================================================
# Property 36: Additive Field Changes
# ============================================================================

# Feature: xray-lung-detection-upgrade, Property 36: Additive Field Changes
def test_property_36_additive_field_changes(sample_xray_image, mock_prediction_result):
    """
    Property 36: For any response from the upgraded system, all original fields
    should be present, and new fields (lung_detailed, bounding_boxes, triage_level)
    should be added without removing any existing fields.
    
    Validates: Requirements 10.3
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Mock the pipeline
    with patch('pipelines.lung_prediction_pipeline.LungPredictionPipeline') as MockPipeline:
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.predict_complete.return_value = mock_prediction_result
        MockPipeline.return_value = mock_pipeline_instance
        
        # Mock MODELS to include lung model
        with patch('predict.MODELS', {'lung': {'model': Mock(), 'type': 'cnn'}}):
            # Create payload
            payload = {
                'Age': 45,
                'Gender': 1,
                'xray_path': sample_xray_image
            }
            
            # Call predict
            result = predict(payload)
            
            # Verify original fields exist
            assert 'probabilities' in result, "Original 'probabilities' field must exist"
            assert 'explanations' in result, "Original 'explanations' field must exist"
            assert 'lung' in result['probabilities'], "Original 'lung' probability must exist"
            
            # Verify new fields are added to explanations
            lung_exp = result['explanations']['lung']
            
            # New fields that should be added
            assert 'predictions' in lung_exp, "New 'predictions' field should be added"
            assert 'top_5' in lung_exp, "New 'top_5' field should be added"
            assert 'bounding_boxes' in lung_exp, "New 'bounding_boxes' field should be added"
            assert 'triage_level' in lung_exp, "New 'triage_level' field should be added"
            assert 'triage_priority_score' in lung_exp, "New 'triage_priority_score' field should be added"
            assert 'heatmaps' in lung_exp, "New 'heatmaps' field should be added"
            assert 'performance' in lung_exp, "New 'performance' field should be added"
            
            # Verify bounding boxes structure
            assert isinstance(lung_exp['bounding_boxes'], list), \
                "bounding_boxes should be a list"
            
            if len(lung_exp['bounding_boxes']) > 0:
                bbox = lung_exp['bounding_boxes'][0]
                assert 'disease' in bbox, "bbox should have 'disease' field"
                assert 'bbox' in bbox, "bbox should have 'bbox' field"
                assert 'confidence' in bbox, "bbox should have 'confidence' field"
            
            # Verify triage level is valid
            assert lung_exp['triage_level'] in ['critical', 'urgent', 'routine', 'normal'], \
                "triage_level should be one of the valid levels"
            
            # Verify performance metrics
            perf = lung_exp['performance']
            assert 'inference_time_ms' in perf, "performance should have inference_time_ms"
            assert 'preprocessing_time_ms' in perf, "performance should have preprocessing_time_ms"
            assert 'postprocessing_time_ms' in perf, "performance should have postprocessing_time_ms"
            assert 'total_time_ms' in perf, "performance should have total_time_ms"


# ============================================================================
# Property 37: Error Response Compatibility
# ============================================================================

# Feature: xray-lung-detection-upgrade, Property 37: Error Response Compatibility
@given(
    age=st.one_of(
        st.floats(min_value=-100, max_value=-1),  # Negative age
        st.floats(min_value=151, max_value=200)   # Age > 150
    )
)
@settings(max_examples=50, deadline=None)
def test_property_37_error_response_compatibility_invalid_age(age):
    """
    Property 37: For any error condition, the System should return the same
    HTTP status codes and error message format as the current implementation.
    
    Validates: Requirements 10.5
    
    Test case: Invalid age values
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Create payload with invalid age
    payload = {
        'Age': age,
        'Gender': 1
    }
    
    # Call predict
    result = predict(payload)
    
    # Verify error response format
    assert 'error' in result, "Error response must contain 'error' field"
    assert 'details' in result, "Error response must contain 'details' field"
    
    # Verify error message mentions age
    error_msg = result['error'].lower()
    assert 'age' in error_msg, "Error message should mention 'age'"


# Feature: xray-lung-detection-upgrade, Property 37: Error Response Compatibility
@given(
    gender=st.integers(min_value=2, max_value=10)
)
@settings(max_examples=50, deadline=None)
def test_property_37_error_response_compatibility_invalid_gender(gender):
    """
    Property 37: For any error condition, the System should return the same
    HTTP status codes and error message format as the current implementation.
    
    Validates: Requirements 10.5
    
    Test case: Invalid gender values
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Create payload with invalid gender
    payload = {
        'Age': 45,
        'Gender': gender
    }
    
    # Call predict
    result = predict(payload)
    
    # Verify error response format
    assert 'error' in result, "Error response must contain 'error' field"
    assert 'details' in result, "Error response must contain 'details' field"
    
    # Verify error message mentions gender
    error_msg = result['error'].lower()
    assert 'gender' in error_msg, "Error message should mention 'gender'"


# Feature: xray-lung-detection-upgrade, Property 37: Error Response Compatibility
def test_property_37_error_response_compatibility_missing_age():
    """
    Property 37: For any error condition, the System should return the same
    HTTP status codes and error message format as the current implementation.
    
    Validates: Requirements 10.5
    
    Test case: Missing required field (Age)
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Create payload without Age
    payload = {
        'Gender': 1
    }
    
    # Call predict
    result = predict(payload)
    
    # Verify error response format
    assert 'error' in result, "Error response must contain 'error' field"
    assert 'details' in result, "Error response must contain 'details' field"
    
    # Verify error message mentions missing field
    error_msg = result['error'].lower()
    assert 'age' in error_msg or 'missing' in error_msg, \
        "Error message should mention missing 'age' field"


# Feature: xray-lung-detection-upgrade, Property 37: Error Response Compatibility
def test_property_37_error_response_compatibility_missing_gender():
    """
    Property 37: For any error condition, the System should return the same
    HTTP status codes and error message format as the current implementation.
    
    Validates: Requirements 10.5
    
    Test case: Missing required field (Gender)
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Create payload without Gender
    payload = {
        'Age': 45
    }
    
    # Call predict
    result = predict(payload)
    
    # Verify error response format
    assert 'error' in result, "Error response must contain 'error' field"
    assert 'details' in result, "Error response must contain 'details' field"
    
    # Verify error message mentions missing field
    error_msg = result['error'].lower()
    assert 'gender' in error_msg or 'missing' in error_msg, \
        "Error message should mention missing 'gender' field"


# ============================================================================
# Integration Tests
# ============================================================================

def test_backward_compatibility_integration(sample_xray_image, mock_prediction_result):
    """
    Integration test: Verify complete backward compatibility workflow
    """
    # Import predict here to avoid TensorFlow loading at module level
    from predict import predict
    
    # Mock the pipeline
    with patch('pipelines.lung_prediction_pipeline.LungPredictionPipeline') as MockPipeline:
        mock_pipeline_instance = Mock()
        mock_pipeline_instance.predict_complete.return_value = mock_prediction_result
        MockPipeline.return_value = mock_pipeline_instance
        
        # Mock MODELS to include lung model
        with patch('predict.MODELS', {'lung': {'model': Mock(), 'type': 'cnn'}}):
            # Create payload with all fields
            payload = {
                'Age': 45,
                'Gender': 1,
                'xray_path': sample_xray_image,
                'patient_id': 'P12345',
                'view_position': 'PA'
            }
            
            # Call predict
            result = predict(payload)
            
            # Verify no errors
            assert 'error' not in result, "Should not have errors for valid input"
            
            # Verify all required fields
            assert 'probabilities' in result
            assert 'explanations' in result
            assert 'lung' in result['probabilities']
            assert 'lung' in result['explanations']
            
            # Verify lung probability is correct
            lung_prob = result['probabilities']['lung']
            assert 0 <= lung_prob <= 100, "lung probability should be in [0, 100]"
            
            # Verify new fields are present
            lung_exp = result['explanations']['lung']
            assert 'bounding_boxes' in lung_exp
            assert 'triage_level' in lung_exp
            assert 'predictions' in lung_exp
            assert 'top_5' in lung_exp
            
            # Verify method is advanced_pipeline
            assert lung_exp['method'] == 'advanced_pipeline'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

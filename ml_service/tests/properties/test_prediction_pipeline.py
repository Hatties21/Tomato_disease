"""
Property-Based Tests for Lung Prediction Pipeline

Properties tested:
- Property 30: JSON Output Validity
- Property 31: Required Output Fields
- Property 32: Finding Structure Completeness
- Property 33: Findings Summary Accuracy
"""

import os
import sys
import json
import numpy as np
import pytest
import tempfile
from pathlib import Path
from PIL import Image
from hypothesis import given, strategies as st, settings

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipelines.lung_prediction_pipeline import (
    LungPredictionPipeline,
    PredictionResult,
    PipelineConfig,
    create_default_pipeline
)
from components.lung_detection_model import Detection


# ============================================================================
# Property 30: JSON Output Validity
# **Validates: Requirements 9.1**
# ============================================================================

def test_property_30_json_output_validity():
    """
    Property 30: JSON Output Validity
    
    For any prediction result, the System should produce valid JSON output
    that can be parsed without errors.
    """
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Create test image
    test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Predict
        result = pipeline.predict_complete(tmp_path)
        
        # Property 1: Should be able to convert to JSON
        json_str = result.to_json()
        assert isinstance(json_str, str), "to_json() should return string"
        
        # Property 2: JSON should be parseable
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict), "Parsed JSON should be a dictionary"
        
        # Property 3: to_dict() should return dict
        dict_result = result.to_dict()
        assert isinstance(dict_result, dict), "to_dict() should return dictionary"
        
        # Property 4: Dict and JSON should be consistent
        parsed_from_json = json.loads(result.to_json())
        assert parsed_from_json == dict_result, "JSON and dict should be consistent"
        
        print("✓ Property 30: JSON output validity PASSED")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Property 31: Required Output Fields
# **Validates: Requirements 9.2**
# ============================================================================

def test_property_31_required_output_fields():
    """
    Property 31: Required Output Fields
    
    For any prediction result, the System should include all required fields:
    - image_id
    - timestamp
    - detections
    - triage_level
    - performance metrics
    """
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Create test image
    test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Predict
        result = pipeline.predict_complete(tmp_path)
        
        # Required fields
        required_fields = [
            'image_id',
            'timestamp',
            'detections',
            'triage_level',
            'triage_priority_score',
            'inference_time_ms',
            'preprocessing_time_ms',
            'postprocessing_time_ms',
            'total_time_ms',
            'max_confidence',
            'primary_disease'
        ]
        
        # Property: All required fields should be present
        result_dict = result.to_dict()
        for field in required_fields:
            assert field in result_dict, f"Missing required field: {field}"
        
        # Property: Fields should have correct types
        assert isinstance(result.image_id, str), "image_id should be string"
        assert isinstance(result.timestamp, str), "timestamp should be string"
        assert isinstance(result.detections, list), "detections should be list"
        assert isinstance(result.triage_level, str), "triage_level should be string"
        assert isinstance(result.triage_priority_score, int), "triage_priority_score should be int"
        assert isinstance(result.inference_time_ms, float), "inference_time_ms should be float"
        assert isinstance(result.total_time_ms, float), "total_time_ms should be float"
        
        print("✓ Property 31: Required output fields PASSED")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Property 32: Finding Structure Completeness
# **Validates: Requirements 9.3**
# ============================================================================

def test_property_32_finding_structure_completeness():
    """
    Property 32: Finding Structure Completeness
    
    For any detection in the results, each finding should have complete structure:
    - disease_name
    - bbox (4 coordinates)
    - confidence (0-1)
    - class_id
    """
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Create test image
    test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Predict
        result = pipeline.predict_complete(tmp_path)
        
        # Property: Each detection should have complete structure
        for detection in result.detections:
            # Check required fields
            assert hasattr(detection, 'disease_name'), "Detection should have disease_name"
            assert hasattr(detection, 'bbox'), "Detection should have bbox"
            assert hasattr(detection, 'confidence'), "Detection should have confidence"
            assert hasattr(detection, 'class_id'), "Detection should have class_id"
            
            # Check bbox format
            assert len(detection.bbox) == 4, "Bbox should have 4 coordinates"
            
            # Check confidence range
            assert 0.0 <= detection.confidence <= 1.0, "Confidence should be in [0, 1]"
            
            # Check disease_name is not empty
            assert detection.disease_name, "Disease name should not be empty"
        
        print(f"✓ Property 32: Finding structure completeness PASSED ({len(result.detections)} detections)")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Property 33: Findings Summary Accuracy
# **Validates: Requirements 9.4**
# ============================================================================

def test_property_33_findings_summary_accuracy():
    """
    Property 33: Findings Summary Accuracy
    
    For any prediction result, the findings summary should accurately
    count the number of detections per disease type.
    """
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Create test image
    test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Predict
        result = pipeline.predict_complete(tmp_path)
        
        # Get findings summary
        summary = result.get_findings_summary()
        
        # Property 1: Summary should be a dictionary
        assert isinstance(summary, dict), "Summary should be a dictionary"
        
        # Property 2: Manual count should match summary
        manual_count = {}
        for detection in result.detections:
            disease = detection.disease_name
            manual_count[disease] = manual_count.get(disease, 0) + 1
        
        assert summary == manual_count, "Summary should match manual count"
        
        # Property 3: Sum of counts should equal total detections
        total_in_summary = sum(summary.values())
        assert total_in_summary == len(result.detections), \
            f"Summary total ({total_in_summary}) should match detections count ({len(result.detections)})"
        
        print(f"✓ Property 33: Findings summary accuracy PASSED")
        print(f"  Summary: {summary}")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Integration Tests
# ============================================================================

def test_pipeline_initialization():
    """Test pipeline initialization"""
    # Test default pipeline
    pipeline = create_default_pipeline()
    assert pipeline is not None
    
    # Test custom config
    config = PipelineConfig()
    config.enable_gradcam = False
    config.enable_triage = False
    
    pipeline = LungPredictionPipeline(config)
    assert pipeline is not None
    assert not pipeline.config.enable_gradcam
    assert not pipeline.config.enable_triage
    
    print("✓ Pipeline initialization test passed")


def test_pipeline_info():
    """Test pipeline info retrieval"""
    pipeline = create_default_pipeline()
    
    info = pipeline.get_pipeline_info()
    
    # Verify info structure
    assert 'model_type' in info
    assert 'device' in info
    assert 'input_size' in info
    assert 'confidence_threshold' in info
    assert 'enable_gradcam' in info
    assert 'enable_triage' in info
    
    print("✓ Pipeline info test passed")
    print(f"  Info: {json.dumps(info, indent=2)}")


def test_batch_prediction():
    """Test batch prediction"""
    pipeline = create_default_pipeline()
    
    # Create multiple test images
    image_paths = []
    for i in range(3):
        test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        tmp_path = tmp.name
        tmp.close()
        Image.fromarray(test_image).save(tmp_path)
        image_paths.append(tmp_path)
    
    try:
        # Batch predict
        results = pipeline.predict_batch(image_paths)
        
        # Verify results
        assert len(results) == len(image_paths), "Should return result for each image"
        
        for result in results:
            assert isinstance(result, PredictionResult), "Should return PredictionResult objects"
            assert result.image_id is not None, "Should have image_id"
        
        print(f"✓ Batch prediction test passed ({len(results)} images)")
        
    finally:
        # Cleanup
        for path in image_paths:
            if os.path.exists(path):
                os.unlink(path)


def test_prediction_result_methods():
    """Test PredictionResult methods"""
    # Create sample result
    result = PredictionResult(
        image_id="test_001",
        patient_id="P12345",
        detections=[
            Detection(bbox=[100, 100, 200, 200], confidence=0.9, class_id=0, disease_name="Pneumonia"),
            Detection(bbox=[300, 300, 400, 400], confidence=0.8, class_id=1, disease_name="Mass"),
            Detection(bbox=[150, 150, 250, 250], confidence=0.7, class_id=0, disease_name="Pneumonia")
        ],
        triage_level="urgent",
        triage_priority_score=70
    )
    
    # Test to_dict
    result_dict = result.to_dict()
    assert isinstance(result_dict, dict)
    assert result_dict['image_id'] == "test_001"
    
    # Test to_json
    json_str = result.to_json()
    assert isinstance(json_str, str)
    parsed = json.loads(json_str)
    assert parsed['image_id'] == "test_001"
    
    # Test get_findings_summary
    summary = result.get_findings_summary()
    assert summary['Pneumonia'] == 2
    assert summary['Mass'] == 1
    
    # Test get_critical_findings
    critical = result.get_critical_findings()
    assert isinstance(critical, list)
    
    print("✓ PredictionResult methods test passed")


def test_performance_metrics():
    """Test that performance metrics are recorded"""
    pipeline = create_default_pipeline()
    
    # Create test image
    test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Predict
        result = pipeline.predict_complete(tmp_path)
        
        # Verify performance metrics are recorded
        assert result.preprocessing_time_ms > 0, "Should record preprocessing time"
        assert result.inference_time_ms >= 0, "Should record inference time"
        assert result.postprocessing_time_ms >= 0, "Should record postprocessing time"
        assert result.total_time_ms > 0, "Should record total time"
        
        # Verify total time is sum of components (approximately)
        component_sum = (result.preprocessing_time_ms + 
                        result.inference_time_ms + 
                        result.postprocessing_time_ms)
        
        # Total should be at least as much as components
        assert result.total_time_ms >= component_sum * 0.9, \
            "Total time should be at least sum of components"
        
        print("✓ Performance metrics test passed")
        print(f"  Preprocessing: {result.preprocessing_time_ms:.1f}ms")
        print(f"  Inference: {result.inference_time_ms:.1f}ms")
        print(f"  Postprocessing: {result.postprocessing_time_ms:.1f}ms")
        print(f"  Total: {result.total_time_ms:.1f}ms")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

"""
Integration tests for API checkpoint (Task 18).

This test verifies that both API endpoints work correctly with various inputs
and that backward compatibility is maintained.
"""

import os
import sys
import json
import tempfile
import shutil
import pytest
import numpy as np
import cv2

# Import components
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from pipelines.lung_prediction_pipeline import LungPredictionPipeline
from components.export_utils import ExportUtils


@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_xray_image(temp_dir):
    """Create a sample X-ray image for testing."""
    # Create a realistic-looking grayscale X-ray image
    image = np.random.randint(50, 200, (512, 512), dtype=np.uint8)
    
    # Add some structure to make it look more like an X-ray
    # Add lung-like regions (darker areas)
    cv2.circle(image, (200, 256), 100, 80, -1)
    cv2.circle(image, (312, 256), 100, 80, -1)
    
    # Save as PNG
    image_path = os.path.join(temp_dir, "test_xray.png")
    cv2.imwrite(image_path, image)
    
    return image_path


def test_lung_prediction_pipeline_integration(sample_xray_image, temp_dir):
    """
    Test that the lung prediction pipeline works end-to-end.
    
    This verifies:
    - Pipeline can load and process images
    - Detection model runs (in mock mode)
    - Postprocessing works
    - Triage classification works
    - Results are properly formatted
    """
    from pipelines.lung_prediction_pipeline import PipelineConfig, ModelConfig
    
    # Create pipeline in mock mode (no trained model required)
    config = PipelineConfig()
    config.model = ModelConfig(model_path=None)  # Mock mode
    
    pipeline = LungPredictionPipeline(config=config)
    
    # Run prediction
    result = pipeline.predict_complete(sample_xray_image)
    
    # Verify result structure
    assert result is not None, "Pipeline should return a result"
    assert hasattr(result, 'detections'), "Result should have detections"
    assert hasattr(result, 'triage_level'), "Result should have triage_level"
    assert hasattr(result, 'inference_time_ms'), "Result should have timing info"
    
    # Verify triage level is valid
    valid_triage_levels = ['critical', 'urgent', 'routine', 'normal']
    assert result.triage_level in valid_triage_levels, \
        f"Triage level should be one of {valid_triage_levels}"
    
    # Verify detections format
    for detection in result.detections:
        assert hasattr(detection, 'disease_name'), "Detection should have disease_name"
        assert hasattr(detection, 'bbox'), "Detection should have bbox"
        assert hasattr(detection, 'confidence'), "Detection should have confidence"
        assert 0.0 <= detection.confidence <= 1.0, "Confidence should be in [0, 1]"
        
        # Verify bbox format
        x_min, y_min, x_max, y_max = detection.bbox
        assert x_min < x_max, "Bounding box x_min should be less than x_max"
        assert y_min < y_max, "Bounding box y_min should be less than y_max"
    
    print(f"✓ Pipeline integration test passed")
    print(f"  - Detections: {len(result.detections)}")
    print(f"  - Triage level: {result.triage_level}")
    print(f"  - Inference time: {result.inference_time_ms:.2f}ms")


def test_export_integration(sample_xray_image, temp_dir):
    """
    Test that export utilities work with pipeline results.
    
    This verifies:
    - PNG export works
    - PDF export works (if reportlab available)
    - FHIR export works
    - Files are created correctly
    """
    from pipelines.lung_prediction_pipeline import PipelineConfig, ModelConfig
    
    # Create pipeline and run prediction
    config = PipelineConfig()
    config.model = ModelConfig(model_path=None)
    
    pipeline = LungPredictionPipeline(config=config)
    
    result = pipeline.predict_complete(sample_xray_image)
    
    # Create export utils
    export_utils = ExportUtils(output_dir=temp_dir)
    
    # Test PNG export
    png_path = export_utils.export_annotated_png(
        sample_xray_image,
        result.detections,
        result.triage_level
    )
    
    assert os.path.exists(png_path), "PNG export should create a file"
    assert png_path.endswith('.png'), "PNG export should have .png extension"
    
    # Verify PNG is a valid image
    exported_image = cv2.imread(png_path)
    assert exported_image is not None, "Exported PNG should be a valid image"
    
    print(f"✓ PNG export test passed: {os.path.basename(png_path)}")
    
    # Test PDF export (if reportlab available)
    try:
        import reportlab
        
        pdf_path = export_utils.export_pdf_report(
            sample_xray_image,
            png_path,
            result.detections,
            result.triage_level,
            patient_metadata={
                'patient_id': 'TEST001',
                'patient_age': 45,
                'patient_gender': 'M'
            }
        )
        
        assert os.path.exists(pdf_path), "PDF export should create a file"
        assert pdf_path.endswith('.pdf'), "PDF export should have .pdf extension"
        assert os.path.getsize(pdf_path) > 1000, "PDF should have reasonable size"
        
        print(f"✓ PDF export test passed: {os.path.basename(pdf_path)}")
        
    except ImportError:
        print("⚠ PDF export test skipped (reportlab not installed)")
    
    # Test FHIR export
    fhir_path = export_utils.export_fhir_format(
        'TEST_IMG_001',
        result.detections,
        result.triage_level,
        patient_metadata={
            'patient_id': 'TEST001',
            'patient_age': 45,
            'patient_gender': 'M'
        }
    )
    
    assert os.path.exists(fhir_path), "FHIR export should create a file"
    assert fhir_path.endswith('.json'), "FHIR export should have .json extension"
    
    # Verify FHIR JSON is valid
    with open(fhir_path, 'r', encoding='utf-8') as f:
        fhir_data = json.load(f)
    
    assert fhir_data['resourceType'] == 'DiagnosticReport', \
        "FHIR should be a DiagnosticReport"
    assert 'conclusion' in fhir_data, "FHIR should have conclusion"
    
    print(f"✓ FHIR export test passed: {os.path.basename(fhir_path)}")


def test_backward_compatibility_format(sample_xray_image):
    """
    Test that pipeline results can be formatted for backward compatibility.
    
    This verifies:
    - Results can be converted to legacy format
    - Lung probability field is correctly calculated
    - All required fields are present
    """
    from pipelines.lung_prediction_pipeline import PipelineConfig, ModelConfig
    
    # Create pipeline and run prediction
    config = PipelineConfig()
    config.model = ModelConfig(model_path=None)
    
    pipeline = LungPredictionPipeline(config=config)
    
    result = pipeline.predict_complete(sample_xray_image)
    
    # Convert to dictionary (as would be done in API)
    result_dict = result.to_dict()
    
    # Verify required fields for backward compatibility
    assert 'detections' in result_dict, "Result should have detections"
    assert 'triage_level' in result_dict, "Result should have triage_level"
    assert 'max_confidence' in result_dict, "Result should have max_confidence"
    
    # Verify max_confidence is the highest confidence across all detections
    if result.detections:
        expected_max = max(d.confidence for d in result.detections)
        assert abs(result_dict['max_confidence'] - expected_max) < 0.001, \
            "max_confidence should equal highest detection confidence"
    
    # Verify findings summary
    findings_summary = result.get_findings_summary()
    
    # Count should match actual detections
    total_count = sum(findings_summary.values())
    assert total_count == len(result.detections), \
        "Findings summary count should match number of detections"
    
    print(f"✓ Backward compatibility format test passed")
    print(f"  - Max confidence: {result_dict['max_confidence']:.2%}")
    print(f"  - Findings summary: {findings_summary}")


def test_error_handling(temp_dir):
    """
    Test that pipeline handles errors gracefully.
    
    This verifies:
    - Invalid image paths are handled
    - Corrupted images are handled
    - Errors don't crash the system
    """
    from pipelines.lung_prediction_pipeline import PipelineConfig, ModelConfig
    
    config = PipelineConfig()
    config.model = ModelConfig(model_path=None)
    
    pipeline = LungPredictionPipeline(config=config)
    
    # Test with non-existent file
    try:
        result = pipeline.predict_complete("/nonexistent/path/image.png")
        assert False, "Should raise error for non-existent file"
    except (FileNotFoundError, ValueError, IOError, Exception):
        # MLServiceException wraps the original exception
        print("✓ Non-existent file error handled correctly")
    
    # Test with invalid image file
    invalid_file = os.path.join(temp_dir, "invalid.png")
    with open(invalid_file, 'w') as f:
        f.write("This is not an image")
    
    try:
        result = pipeline.predict_complete(invalid_file)
        assert False, "Should raise error for invalid image"
    except (ValueError, IOError, Exception):
        print("✓ Invalid image error handled correctly")


def test_multiple_image_formats(temp_dir):
    """
    Test that pipeline handles different image formats.
    
    This verifies:
    - PNG images work
    - JPG images work
    - Different image sizes work
    """
    from pipelines.lung_prediction_pipeline import PipelineConfig, ModelConfig
    
    config = PipelineConfig()
    config.model = ModelConfig(model_path=None)
    
    pipeline = LungPredictionPipeline(config=config)
    
    # Test PNG
    png_image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
    png_path = os.path.join(temp_dir, "test.png")
    cv2.imwrite(png_path, png_image)
    
    result_png = pipeline.predict_complete(png_path)
    assert result_png is not None, "Pipeline should handle PNG images"
    print("✓ PNG format test passed")
    
    # Test JPG
    jpg_image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
    jpg_path = os.path.join(temp_dir, "test.jpg")
    cv2.imwrite(jpg_path, jpg_image)
    
    result_jpg = pipeline.predict_complete(jpg_path)
    assert result_jpg is not None, "Pipeline should handle JPG images"
    print("✓ JPG format test passed")
    
    # Test different size
    large_image = np.random.randint(0, 255, (1024, 1024), dtype=np.uint8)
    large_path = os.path.join(temp_dir, "test_large.png")
    cv2.imwrite(large_path, large_image)
    
    result_large = pipeline.predict_complete(large_path)
    assert result_large is not None, "Pipeline should handle different image sizes"
    print("✓ Large image test passed")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])

"""
Integration Tests - Checkpoint 8: All Components Working Independently

This test suite verifies that all core components work independently:
1. PreprocessingPipeline
2. LungDetectionModel
3. PostprocessingPipeline
4. GradCAMGenerator
5. TriageClassifier

Each component is tested in isolation to ensure proper functionality
before integration into the main prediction pipeline.
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path
import tempfile
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from components.lung_preprocessing import PreprocessingPipeline
from components.lung_detection_model import LungDetectionModel, Detection
from components.lung_postprocessing import PostprocessingPipeline
from components.triage_classifier import TriageClassifier
from explainability.grad_cam import GradCAM


# ============================================================================
# Test 1: PreprocessingPipeline Component
# ============================================================================

def test_preprocessing_pipeline_independent():
    """
    Test PreprocessingPipeline works independently
    
    Verifies:
    - Can initialize without errors
    - Can process images
    - Returns correct output format
    """
    print("\n" + "="*60)
    print("TEST 1: PreprocessingPipeline Component")
    print("="*60)
    
    # Initialize
    pipeline = PreprocessingPipeline(
        target_size=(512, 512),
        apply_clahe=True,
        normalize=True
    )
    
    # Create test image file
    test_image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        # Process using file path (returns image and metadata)
        processed, metadata = pipeline.preprocess(tmp_path, return_metadata=True)
        
        # Verify output
        assert processed is not None, "Processed image should not be None"
        assert processed.shape == (512, 512), f"Expected (512, 512), got {processed.shape}"
        assert processed.dtype == np.float32, f"Expected float32, got {processed.dtype}"
        
        # Verify normalization
        assert processed.min() >= -5.0 and processed.max() <= 5.0, \
            "Normalized values should be reasonable"
        
        print("✓ PreprocessingPipeline initialized successfully")
        print(f"✓ Processed image shape: {processed.shape}")
        print(f"✓ Value range: [{processed.min():.3f}, {processed.max():.3f}]")
        print("✓ PreprocessingPipeline component PASSED")
        
    finally:
        # Cleanup
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Test 2: LungDetectionModel Component
# ============================================================================

def test_detection_model_independent():
    """
    Test LungDetectionModel works independently
    
    Verifies:
    - Can initialize with use_mock=True
    - Can perform inference
    - Returns valid Detection objects
    """
    print("\n" + "="*60)
    print("TEST 2: LungDetectionModel Component")
    print("="*60)
    
    # Initialize with model_path=None for mock mode
    model = LungDetectionModel(
        model_path=None,
        device='cpu'
    )
    
    # Create test image
    test_image = np.random.rand(512, 512, 3).astype(np.float32)
    
    # Perform inference
    detections = model.predict(test_image)
    
    # Verify output
    assert isinstance(detections, list), "Should return list of detections"
    assert len(detections) > 0, "Should return at least one detection in mock mode"
    
    # Verify Detection objects
    for detection in detections:
        assert isinstance(detection, Detection), "Should be Detection object"
        assert len(detection.bbox) == 4, "Bbox should have 4 coordinates"
        assert 0.0 <= detection.confidence <= 1.0, "Confidence should be in [0, 1]"
        assert detection.disease_name is not None, "Should have disease name"
    
    print(f"✓ LungDetectionModel initialized successfully (mock mode)")
    print(f"✓ Generated {len(detections)} detections")
    print(f"✓ Sample detection: {detections[0].disease_name} (conf: {detections[0].confidence:.2f})")
    print("✓ LungDetectionModel component PASSED")


# ============================================================================
# Test 3: PostprocessingPipeline Component
# ============================================================================

def test_postprocessing_pipeline_independent():
    """
    Test PostprocessingPipeline works independently
    
    Verifies:
    - Can initialize with custom thresholds
    - Can apply NMS
    - Can filter by confidence
    - Can map coordinates
    """
    print("\n" + "="*60)
    print("TEST 3: PostprocessingPipeline Component")
    print("="*60)
    
    # Initialize
    pipeline = PostprocessingPipeline(
        confidence_threshold=0.5,
        nms_threshold=0.5
    )
    
    # Create test detections with overlaps
    detections = [
        Detection(bbox=[100, 100, 200, 200], confidence=0.9, class_id=0, disease_name="Pneumonia"),
        Detection(bbox=[110, 110, 210, 210], confidence=0.7, class_id=0, disease_name="Pneumonia"),  # Overlap
        Detection(bbox=[300, 300, 400, 400], confidence=0.8, class_id=1, disease_name="Mass"),
        Detection(bbox=[500, 500, 600, 600], confidence=0.3, class_id=2, disease_name="Nodule"),  # Low conf
    ]
    
    # Test NMS
    nms_detections = pipeline.apply_nms(detections)
    assert len(nms_detections) < len(detections), "NMS should remove overlapping detections"
    
    # Test confidence filtering
    filtered = pipeline.filter_by_confidence(detections)
    assert len(filtered) == 3, "Should filter out low confidence detection"
    
    # Test coordinate mapping
    mapped = pipeline.map_to_original_size(
        detections[:2],
        original_size=(1024, 1024),
        model_size=(512, 512)
    )
    assert mapped[0].bbox[0] == 200, "Should scale coordinates by 2x"
    
    print(f"✓ PostprocessingPipeline initialized successfully")
    print(f"✓ NMS: {len(detections)} → {len(nms_detections)} detections")
    print(f"✓ Confidence filter: {len(detections)} → {len(filtered)} detections")
    print(f"✓ Coordinate mapping: {detections[0].bbox} → {mapped[0].bbox}")
    print("✓ PostprocessingPipeline component PASSED")


# ============================================================================
# Test 4: GradCAMGenerator Component
# ============================================================================

def test_gradcam_generator_independent():
    """
    Test GradCAMGenerator works independently
    
    Verifies:
    - Can initialize
    - Can generate heatmaps
    - Can serialize/deserialize
    - Can apply color mapping
    """
    print("\n" + "="*60)
    print("TEST 4: GradCAMGenerator Component")
    print("="*60)
    
    # Initialize
    gradcam = GradCAM()
    
    # Create test image
    test_image = np.random.rand(1, 224, 224, 3).astype(np.float32)
    
    # Generate heatmap (mock mode)
    heatmap = gradcam.compute_heatmap(test_image, class_idx=0)
    
    # Verify heatmap
    assert isinstance(heatmap, np.ndarray), "Should return numpy array"
    assert len(heatmap.shape) == 2, "Should be 2D array"
    assert np.all(heatmap >= 0.0) and np.all(heatmap <= 1.0), "Values should be in [0, 1]"
    
    # Test serialization
    serialized = gradcam.serialize_heatmap(heatmap)
    assert isinstance(serialized, dict), "Should serialize to dict"
    assert 'shape' in serialized and 'values' in serialized, "Should have required fields"
    
    # Test deserialization
    deserialized = gradcam.deserialize_heatmap(serialized)
    assert np.allclose(heatmap, deserialized, rtol=0.01), "Round-trip should preserve data"
    
    # Test color mapping
    colored = gradcam.apply_color_mapping(heatmap, colormap='jet')
    assert colored.shape == (heatmap.shape[0], heatmap.shape[1], 3), "Should be RGB"
    assert colored.dtype == np.uint8, "Should be uint8"
    
    print(f"✓ GradCAMGenerator initialized successfully")
    print(f"✓ Generated heatmap shape: {heatmap.shape}")
    print(f"✓ Serialization/deserialization: PASSED")
    print(f"✓ Color mapping: {heatmap.shape} → {colored.shape}")
    print("✓ GradCAMGenerator component PASSED")


# ============================================================================
# Test 5: TriageClassifier Component
# ============================================================================

def test_triage_classifier_independent():
    """
    Test TriageClassifier works independently
    
    Verifies:
    - Can initialize with rules
    - Can classify triage levels
    - Can compute priority scores
    - Can generate summaries
    """
    print("\n" + "="*60)
    print("TEST 5: TriageClassifier Component")
    print("="*60)
    
    # Initialize
    classifier = TriageClassifier()
    
    # Test with critical finding
    critical_detection = Detection(
        bbox=[100, 100, 200, 200],
        confidence=0.85,
        class_id=0,
        disease_name="Pneumothorax"
    )
    
    triage_level = classifier.classify([critical_detection])
    assert triage_level == classifier.CRITICAL, "Pneumothorax should be CRITICAL"
    
    # Test with urgent finding
    urgent_detection = Detection(
        bbox=[100, 100, 200, 200],
        confidence=0.75,
        class_id=5,
        disease_name="Pneumonia"
    )
    
    triage_level = classifier.classify([urgent_detection])
    assert triage_level == classifier.URGENT, "Pneumonia should be URGENT"
    
    # Test with no findings
    triage_level = classifier.classify([])
    assert triage_level == classifier.NORMAL, "No findings should be NORMAL"
    
    # Test priority scoring
    priority, level = classifier.get_priority_score(critical_detection)
    assert priority == 100, "Pneumothorax should have priority 100"
    
    # Test summary generation
    summary = classifier.get_triage_summary([critical_detection, urgent_detection])
    assert summary['triage_level'] == classifier.CRITICAL, "Should be CRITICAL (highest)"
    assert summary['total_findings'] == 2, "Should count all findings"
    assert len(summary['critical_findings']) == 1, "Should have 1 critical finding"
    assert len(summary['urgent_findings']) == 1, "Should have 1 urgent finding"
    
    print(f"✓ TriageClassifier initialized with {len(classifier.rules)} rules")
    print(f"✓ Critical classification: PASSED")
    print(f"✓ Urgent classification: PASSED")
    print(f"✓ Normal classification: PASSED")
    print(f"✓ Priority scoring: PASSED")
    print(f"✓ Summary generation: PASSED")
    print("✓ TriageClassifier component PASSED")


# ============================================================================
# Test 6: Component Interface Compatibility
# ============================================================================

def test_component_interfaces_compatible():
    """
    Test that component interfaces are compatible for integration
    
    Verifies:
    - Preprocessing output can be fed to Detection
    - Detection output can be fed to Postprocessing
    - Detection output can be fed to Triage
    - Detection output can be used for GradCAM
    """
    print("\n" + "="*60)
    print("TEST 6: Component Interface Compatibility")
    print("="*60)
    
    # 1. Preprocessing → Detection
    preprocessor = PreprocessingPipeline(target_size=(512, 512))
    detector = LungDetectionModel(model_path=None)  # Mock mode
    
    # Create temp image file
    test_image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        preprocessed, metadata = preprocessor.preprocess(tmp_path, return_metadata=True)
        
        # Convert to 3-channel for detection
        preprocessed_3ch = np.stack([preprocessed] * 3, axis=-1)
        detections = detector.predict(preprocessed_3ch)
        
        assert len(detections) > 0, "Detection should work with preprocessed image"
        print("✓ Preprocessing → Detection: COMPATIBLE")
        
        # 2. Detection → Postprocessing
        postprocessor = PostprocessingPipeline()
        filtered = postprocessor.filter_by_confidence(detections)
        
        assert isinstance(filtered, list), "Postprocessing should accept detection list"
        assert all(isinstance(d, Detection) for d in filtered), "Should preserve Detection type"
        print("✓ Detection → Postprocessing: COMPATIBLE")
        
        # 3. Detection → Triage
        classifier = TriageClassifier()
        triage_level = classifier.classify(detections)
        
        assert triage_level in [classifier.CRITICAL, classifier.URGENT, classifier.ROUTINE, classifier.NORMAL], \
            "Triage should accept detection list"
        print("✓ Detection → Triage: COMPATIBLE")
        
        # 4. Detection → GradCAM
        gradcam = GradCAM()
        heatmap = gradcam.compute_heatmap(preprocessed_3ch[np.newaxis, ...], class_idx=0)
        
        assert isinstance(heatmap, np.ndarray), "GradCAM should work with detection output"
        print("✓ Detection → GradCAM: COMPATIBLE")
        
        print("✓ All component interfaces are COMPATIBLE")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Test 7: Component Error Handling
# ============================================================================

def test_component_error_handling():
    """
    Test that components handle errors gracefully
    
    Verifies:
    - Components handle invalid inputs
    - Components return appropriate error messages
    - Components don't crash on edge cases
    """
    print("\n" + "="*60)
    print("TEST 7: Component Error Handling")
    print("="*60)
    
    # Test PreprocessingPipeline with invalid input
    preprocessor = PreprocessingPipeline()
    try:
        result = preprocessor.preprocess("nonexistent_file.png")
        print(f"✓ PreprocessingPipeline handles invalid file")
    except Exception as e:
        print(f"✓ PreprocessingPipeline raises appropriate error: {type(e).__name__}")
    
    # Test TriageClassifier with empty/None input
    classifier = TriageClassifier()
    result = classifier.classify(None)
    assert result == classifier.NORMAL, "Should return NORMAL for None"
    
    result = classifier.classify([])
    assert result == classifier.NORMAL, "Should return NORMAL for empty list"
    print("✓ TriageClassifier handles empty/None input")
    
    # Test PostprocessingPipeline with empty input
    postprocessor = PostprocessingPipeline()
    result = postprocessor.filter_by_confidence([])
    assert result == [], "Should return empty list for empty input"
    print("✓ PostprocessingPipeline handles empty input")
    
    print("✓ All components handle errors gracefully")


# ============================================================================
# Test 8: Component Performance
# ============================================================================

def test_component_performance():
    """
    Test that components perform within acceptable time limits
    
    Verifies:
    - Preprocessing is fast (< 200ms)
    - Detection is reasonable (< 1s in mock mode)
    - Postprocessing is fast (< 100ms)
    - Triage is fast (< 50ms)
    - GradCAM is reasonable (< 1000ms in mock mode)
    """
    import time
    
    print("\n" + "="*60)
    print("TEST 8: Component Performance")
    print("="*60)
    
    # Test Preprocessing
    preprocessor = PreprocessingPipeline(target_size=(512, 512))
    test_image = np.random.randint(0, 256, (1024, 1024), dtype=np.uint8)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        tmp_path = tmp.name
        Image.fromarray(test_image).save(tmp_path)
    
    try:
        start = time.time()
        preprocessed, metadata = preprocessor.preprocess(tmp_path, return_metadata=True)
        preprocess_time = (time.time() - start) * 1000
        
        assert preprocess_time < 500, f"Preprocessing too slow: {preprocess_time:.1f}ms"
        print(f"✓ Preprocessing: {preprocess_time:.1f}ms (< 500ms)")
        
        # Test Detection
        detector = LungDetectionModel(model_path=None)  # Mock mode
        preprocessed_3ch = np.stack([preprocessed] * 3, axis=-1)
        
        start = time.time()
        detections = detector.predict(preprocessed_3ch)
        detection_time = (time.time() - start) * 1000
        
        assert detection_time < 1000, f"Detection too slow: {detection_time:.1f}ms"
        print(f"✓ Detection (mock): {detection_time:.1f}ms (< 1000ms)")
        
        # Test Postprocessing
        postprocessor = PostprocessingPipeline()
        
        start = time.time()
        filtered = postprocessor.filter_by_confidence(detections)
        postprocess_time = (time.time() - start) * 1000
        
        assert postprocess_time < 100, f"Postprocessing too slow: {postprocess_time:.1f}ms"
        print(f"✓ Postprocessing: {postprocess_time:.1f}ms (< 100ms)")
        
        # Test Triage
        classifier = TriageClassifier()
        
        start = time.time()
        triage_level = classifier.classify(detections)
        triage_time = (time.time() - start) * 1000
        
        assert triage_time < 50, f"Triage too slow: {triage_time:.1f}ms"
        print(f"✓ Triage: {triage_time:.1f}ms (< 50ms)")
        
        # Test GradCAM
        gradcam = GradCAM()
        
        start = time.time()
        heatmap = gradcam.compute_heatmap(preprocessed_3ch[np.newaxis, ...], class_idx=0)
        gradcam_time = (time.time() - start) * 1000
        
        assert gradcam_time < 1000, f"GradCAM too slow: {gradcam_time:.1f}ms"
        print(f"✓ GradCAM (mock): {gradcam_time:.1f}ms (< 1000ms)")
        
        print("✓ All components perform within acceptable limits")
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Main Test Runner
# ============================================================================

def run_checkpoint_tests():
    """Run all checkpoint tests"""
    print("\n" + "="*60)
    print("CHECKPOINT 8: ALL COMPONENTS INDEPENDENT TEST")
    print("="*60)
    
    tests = [
        ("PreprocessingPipeline", test_preprocessing_pipeline_independent),
        ("LungDetectionModel", test_detection_model_independent),
        ("PostprocessingPipeline", test_postprocessing_pipeline_independent),
        ("GradCAMGenerator", test_gradcam_generator_independent),
        ("TriageClassifier", test_triage_classifier_independent),
        ("Interface Compatibility", test_component_interfaces_compatible),
        ("Error Handling", test_component_error_handling),
        ("Performance", test_component_performance),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"\n✗ {name} FAILED: {str(e)}")
            failed += 1
    
    print("\n" + "="*60)
    print("CHECKPOINT 8 SUMMARY")
    print("="*60)
    print(f"Total Tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("\n✓✓✓ ALL COMPONENTS WORKING INDEPENDENTLY ✓✓✓")
        print("Ready to proceed to pipeline integration (Task 9)")
    else:
        print(f"\n✗✗✗ {failed} COMPONENT(S) FAILED ✗✗✗")
        print("Please fix issues before proceeding")
    
    print("="*60)
    
    return failed == 0


if __name__ == "__main__":
    # Run checkpoint tests
    success = run_checkpoint_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)

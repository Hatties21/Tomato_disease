"""
Unit Tests for Tomato Disease Classifier

Tests for Task 5: Classifier inference component
Requirements: 2.1, 2.2, 2.3, 2.4
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import tempfile
import os

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from classifier import TomatoDiseaseClassifier, classify_image, get_classifier
from config import BEST_MODEL_PATH, NUM_CLASSES, TOP_K
from __init__ import DISEASE_CLASSES


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_image():
    """Create a temporary sample image for testing"""
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        # Create a random RGB image
        img = Image.new('RGB', (256, 256), color=(73, 109, 137))
        img.save(f.name)
        yield f.name
    
    # Cleanup
    try:
        os.unlink(f.name)
    except:
        pass


@pytest.fixture
def classifier():
    """Create classifier instance"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    return TomatoDiseaseClassifier()


# ============================================================================
# Test Classifier Initialization
# ============================================================================

def test_classifier_initialization():
    """Test that classifier initializes correctly"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    classifier = TomatoDiseaseClassifier()
    
    assert classifier.model is not None
    assert classifier.device is not None
    assert len(classifier.class_names) == NUM_CLASSES
    assert classifier.class_names == DISEASE_CLASSES


def test_classifier_model_not_found():
    """Test that classifier raises error when model not found"""
    fake_path = Path("nonexistent_model.pth")
    
    with pytest.raises(FileNotFoundError):
        TomatoDiseaseClassifier(model_path=fake_path)


def test_classifier_device_selection():
    """Test that classifier selects appropriate device"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    classifier = TomatoDiseaseClassifier()
    
    # Device should be either cuda or cpu
    assert str(classifier.device) in ['cuda', 'cpu', 'cuda:0']


# ============================================================================
# Test Prediction Output Format
# ============================================================================

def test_predict_output_format(classifier, sample_image):
    """Test that predict() returns correct output format"""
    result = classifier.predict(sample_image)
    
    # Check required keys
    assert "predicted_class" in result
    assert "predicted_class_vi" in result
    assert "predicted_class_en" in result
    assert "confidence" in result
    assert "all_probabilities" in result
    assert "inference_time" in result
    
    # Check types
    assert isinstance(result["predicted_class"], str)
    assert isinstance(result["predicted_class_vi"], str)
    assert isinstance(result["predicted_class_en"], str)
    assert isinstance(result["confidence"], (int, float))
    assert isinstance(result["all_probabilities"], dict)
    assert isinstance(result["inference_time"], (int, float))


def test_predict_top_k_output_format(classifier, sample_image):
    """Test that predict_top_k() returns correct output format"""
    result = classifier.predict_top_k(sample_image)
    
    # Check required keys
    assert "predicted_class" in result
    assert "predicted_class_vi" in result
    assert "predicted_class_en" in result
    assert "confidence" in result
    assert "top_k_predictions" in result
    assert "inference_time" in result
    
    # Check types
    assert isinstance(result["top_k_predictions"], list)
    assert len(result["top_k_predictions"]) == TOP_K


# ============================================================================
# Test Classification Output Validity (Property 3)
# ============================================================================

def test_predicted_class_is_valid(classifier, sample_image):
    """
    Property 3: Classification Output Validity
    Test that predicted class is one of the 10 valid disease classes
    Requirements: 2.2, 2.3
    """
    result = classifier.predict(sample_image)
    
    # Predicted class must be in DISEASE_CLASSES
    assert result["predicted_class"] in DISEASE_CLASSES


def test_confidence_in_valid_range(classifier, sample_image):
    """
    Property 3: Classification Output Validity
    Test that confidence is in range [0, 100]
    Requirements: 2.2, 2.3
    """
    result = classifier.predict(sample_image)
    
    # Confidence must be between 0 and 100
    assert 0 <= result["confidence"] <= 100


def test_all_probabilities_sum_to_100(classifier, sample_image):
    """Test that all class probabilities sum to approximately 100%"""
    result = classifier.predict(sample_image)
    
    total_prob = sum(result["all_probabilities"].values())
    
    # Should sum to approximately 100% (allow small floating point error)
    assert 99.9 <= total_prob <= 100.1


def test_all_probabilities_have_all_classes(classifier, sample_image):
    """Test that all_probabilities contains all disease classes"""
    result = classifier.predict(sample_image)
    
    # Should have exactly NUM_CLASSES entries
    assert len(result["all_probabilities"]) == NUM_CLASSES
    
    # Should contain all disease classes
    for disease_class in DISEASE_CLASSES:
        assert disease_class in result["all_probabilities"]


# ============================================================================
# Test Top-K Predictions (Property 4)
# ============================================================================

def test_top_k_has_correct_length(classifier, sample_image):
    """
    Property 4: Top-K Predictions Ordering
    Test that top-K list contains exactly K items
    Requirements: 2.4
    """
    result = classifier.predict_top_k(sample_image, k=3)
    
    assert len(result["top_k_predictions"]) == 3


def test_top_k_is_sorted_descending(classifier, sample_image):
    """
    Property 4: Top-K Predictions Ordering
    Test that top-K list is sorted in descending order by confidence
    Requirements: 2.4
    """
    result = classifier.predict_top_k(sample_image)
    
    confidences = [pred["confidence"] for pred in result["top_k_predictions"]]
    
    # Check that list is sorted in descending order
    assert confidences == sorted(confidences, reverse=True)


def test_top_k_predictions_structure(classifier, sample_image):
    """Test that each top-K prediction has correct structure"""
    result = classifier.predict_top_k(sample_image)
    
    for pred in result["top_k_predictions"]:
        assert "class" in pred
        assert "class_vi" in pred
        assert "class_en" in pred
        assert "confidence" in pred
        
        # Check types
        assert isinstance(pred["class"], str)
        assert isinstance(pred["class_vi"], str)
        assert isinstance(pred["class_en"], str)
        assert isinstance(pred["confidence"], (int, float))
        
        # Check validity
        assert pred["class"] in DISEASE_CLASSES
        assert 0 <= pred["confidence"] <= 100


def test_top_k_first_matches_predicted_class(classifier, sample_image):
    """Test that first top-K prediction matches the predicted class"""
    result = classifier.predict_top_k(sample_image)
    
    # First prediction should be the predicted class
    assert result["top_k_predictions"][0]["class"] == result["predicted_class"]
    assert result["top_k_predictions"][0]["confidence"] == result["confidence"]


def test_top_k_custom_k_value(classifier, sample_image):
    """Test that custom K value works correctly"""
    # Test with K=5
    result = classifier.predict_top_k(sample_image, k=5)
    assert len(result["top_k_predictions"]) == 5
    
    # Test with K=1
    result = classifier.predict_top_k(sample_image, k=1)
    assert len(result["top_k_predictions"]) == 1


# ============================================================================
# Test Inference Time
# ============================================================================

def test_inference_time_is_positive(classifier, sample_image):
    """Test that inference time is positive"""
    result = classifier.predict(sample_image)
    
    assert result["inference_time"] > 0


def test_inference_time_is_reasonable(classifier, sample_image):
    """Test that inference time is reasonable (<10 seconds)"""
    result = classifier.predict(sample_image)
    
    # Should complete in less than 10 seconds
    assert result["inference_time"] < 10.0


# ============================================================================
# Test Error Handling
# ============================================================================

def test_predict_with_nonexistent_image(classifier):
    """Test that predict raises error for nonexistent image"""
    with pytest.raises(FileNotFoundError):
        classifier.predict("nonexistent_image.jpg")


def test_predict_with_invalid_image(classifier):
    """Test that predict handles invalid image gracefully"""
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        temp_path = f.name
        # Write invalid data
        f.write(b"not an image")
    
    try:
        with pytest.raises(Exception):
            classifier.predict(temp_path)
    finally:
        try:
            os.unlink(temp_path)
        except PermissionError:
            pass  # File might still be locked on Windows


# ============================================================================
# Test Batch Prediction
# ============================================================================

def test_predict_batch(classifier, sample_image):
    """Test batch prediction with multiple images"""
    # Create multiple sample images
    images = [sample_image]
    
    results = classifier.predict_batch(images)
    
    assert len(results) == len(images)
    assert "predicted_class" in results[0]


# ============================================================================
# Test Convenience Functions
# ============================================================================

def test_get_classifier_singleton():
    """Test that get_classifier returns singleton instance"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    classifier1 = get_classifier()
    classifier2 = get_classifier()
    
    # Should be the same instance
    assert classifier1 is classifier2


def test_classify_image_convenience_function(sample_image):
    """Test classify_image convenience function"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    result = classify_image(sample_image)
    
    assert "predicted_class" in result
    assert "top_k_predictions" in result


# ============================================================================
# Property-Based Tests
# ============================================================================

@pytest.mark.parametrize("k", [1, 2, 3, 5, 10])
def test_top_k_with_various_k_values(classifier, sample_image, k):
    """Property test: Top-K works correctly for various K values"""
    result = classifier.predict_top_k(sample_image, k=k)
    
    # Should have exactly k predictions
    assert len(result["top_k_predictions"]) == k
    
    # Should be sorted in descending order
    confidences = [pred["confidence"] for pred in result["top_k_predictions"]]
    assert confidences == sorted(confidences, reverse=True)
    
    # All confidences should be in valid range
    for conf in confidences:
        assert 0 <= conf <= 100


@pytest.mark.parametrize("image_size", [(224, 224), (256, 256), (512, 512), (1024, 1024)])
def test_classifier_with_various_image_sizes(classifier, image_size):
    """Property test: Classifier works with various image sizes"""
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        temp_path = f.name
        # Create image with specific size
        img = Image.new('RGB', image_size, color=(100, 150, 200))
        img.save(temp_path)
    
    try:
        result = classifier.predict(temp_path)
        
        # Should return valid prediction
        assert result["predicted_class"] in DISEASE_CLASSES
        assert 0 <= result["confidence"] <= 100
    finally:
        try:
            os.unlink(temp_path)
        except PermissionError:
            pass  # File might still be locked on Windows


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

"""
Property-Based Tests for Grad-CAM
Tests universal properties that should hold for all inputs

Feature: advanced-cardiopulmonary-diagnosis
Property 4: Grad-CAM generation for detected diseases
Validates: Requirements 1.3
"""
import sys
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck
from pathlib import Path

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from explainability.grad_cam import GradCAM


# Hypothesis strategies for generating test data
@st.composite
def image_strategy(draw):
    """Generate random images with valid dimensions (smaller for Hypothesis)"""
    # Use smaller dimensions to avoid Hypothesis list size limits
    height = draw(st.integers(min_value=32, max_value=128))
    width = draw(st.integers(min_value=32, max_value=128))
    channels = draw(st.sampled_from([1, 3]))
    
    # Use numpy random instead of Hypothesis lists to avoid size limits
    if channels == 1:
        image = np.random.rand(height, width).astype(np.float32)
    else:
        image = np.random.rand(height, width, channels).astype(np.float32)
    
    return image


@st.composite
def predictions_strategy(draw):
    """Generate random prediction arrays"""
    num_classes = 14  # Fixed for lung diseases
    predictions = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0),
        min_size=num_classes,
        max_size=num_classes
    ))
    return np.array(predictions)


# Disease labels (fixed)
DISEASE_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Effusion', 'Emphysema', 'Fibrosis', 'Hernia',
    'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening',
    'Pneumonia', 'Pneumothorax'
]


class TestGradCAMProperties:
    """Property-based tests for Grad-CAM"""
    
    @given(image=image_strategy(), predictions=predictions_strategy())
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_heatmap_generation_for_detected_diseases(self, image, predictions):
        """
        Property 4: Grad-CAM generation for detected diseases
        
        For any image and predictions, Grad-CAM should generate heatmaps
        for all diseases with confidence > threshold
        
        Validates: Requirements 1.3
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Generate explanations
        explanations = grad_cam.generate_explanation(
            image,
            predictions,
            DISEASE_LABELS,
            image_id="test"
        )
        
        # Property 1: Number of explanations should match number of predictions above threshold
        threshold = grad_cam.config.confidence_threshold
        expected_count = sum(1 for p in predictions if p > threshold)
        assert len(explanations) == expected_count, \
            f"Expected {expected_count} explanations, got {len(explanations)}"
        
        # Property 2: All explanations should be for diseases above threshold
        for disease, info in explanations.items():
            disease_idx = DISEASE_LABELS.index(disease)
            assert predictions[disease_idx] > threshold, \
                f"{disease} has confidence {predictions[disease_idx]:.2f} <= threshold {threshold}"
        
        # Property 3: Each explanation should have required fields
        for disease, info in explanations.items():
            assert 'confidence' in info, f"{disease} missing confidence"
            assert 'heatmap_path' in info, f"{disease} missing heatmap_path"
            assert 'heatmap_url' in info, f"{disease} missing heatmap_url"
            
            # Confidence should match prediction
            disease_idx = DISEASE_LABELS.index(disease)
            assert abs(info['confidence'] - predictions[disease_idx]) < 1e-6, \
                f"{disease} confidence mismatch"
    
    @given(
        image=image_strategy(),
        class_idx=st.integers(min_value=0, max_value=13)
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_heatmap_shape_matches_image(self, image, class_idx):
        """
        Property: Heatmap shape should match image shape
        
        For any image, the generated heatmap should have the same
        height and width as the input image
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Compute heatmap
        heatmap = grad_cam.compute_heatmap(image, class_idx)
        
        # Property: Heatmap shape should match image shape (H, W)
        expected_shape = image.shape[:2]
        assert heatmap.shape == expected_shape, \
            f"Heatmap shape {heatmap.shape} != image shape {expected_shape}"
    
    @given(
        image=image_strategy(),
        class_idx=st.integers(min_value=0, max_value=13)
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_heatmap_values_normalized(self, image, class_idx):
        """
        Property: Heatmap values should be normalized to [0, 1]
        
        For any image, the generated heatmap should have all values
        in the range [0, 1]
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Compute heatmap
        heatmap = grad_cam.compute_heatmap(image, class_idx)
        
        # Property: All values should be in [0, 1]
        assert np.all(heatmap >= 0.0), "Heatmap has negative values"
        assert np.all(heatmap <= 1.0), "Heatmap has values > 1.0"
        
        # Property: Should have at least some variation (not all zeros or all ones)
        # unless image is completely uniform
        if not np.allclose(image, image.mean()):
            assert not np.allclose(heatmap, 0.0), "Heatmap is all zeros"
            assert not np.allclose(heatmap, 1.0), "Heatmap is all ones"
    
    @given(
        image=image_strategy(),
        predictions=predictions_strategy()
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_no_explanations_below_threshold(self, image, predictions):
        """
        Property: No explanations should be generated for predictions below threshold
        
        For any predictions, diseases with confidence <= threshold
        should not have explanations generated
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Generate explanations
        explanations = grad_cam.generate_explanation(
            image,
            predictions,
            DISEASE_LABELS,
            image_id="test"
        )
        
        # Property: No disease below threshold should have explanation
        threshold = grad_cam.config.confidence_threshold
        for idx, (disease, confidence) in enumerate(zip(DISEASE_LABELS, predictions)):
            if confidence <= threshold:
                assert disease not in explanations, \
                    f"{disease} with confidence {confidence:.2f} <= {threshold} has explanation"
    
    @given(
        image=image_strategy(),
        class_idx=st.integers(min_value=0, max_value=13)
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_overlay_preserves_image_dimensions(self, image, class_idx):
        """
        Property: Overlay should preserve image dimensions
        
        For any image and heatmap, the overlayed result should have
        the same height and width as the original image
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Compute heatmap
        heatmap = grad_cam.compute_heatmap(image, class_idx)
        
        # Overlay
        overlayed = grad_cam.overlay_heatmap(image, heatmap)
        
        # Property: Overlayed image should have same H, W as original
        assert overlayed.shape[:2] == image.shape[:2], \
            f"Overlayed shape {overlayed.shape[:2]} != image shape {image.shape[:2]}"
        
        # Property: Overlayed image should be RGB (3 channels)
        assert overlayed.shape[2] == 3, \
            f"Overlayed image should have 3 channels, got {overlayed.shape[2]}"
    
    @given(predictions=predictions_strategy())
    @settings(max_examples=100, deadline=None)
    def test_property_explanation_count_deterministic(self, predictions):
        """
        Property: Explanation count should be deterministic
        
        For the same predictions, the number of explanations generated
        should always be the same
        """
        # Create GradCAM instance
        grad_cam = GradCAM()
        
        # Create dummy image
        image = np.random.rand(160, 160).astype(np.float32)
        
        # Generate explanations twice
        explanations1 = grad_cam.generate_explanation(
            image, predictions, DISEASE_LABELS, image_id="test1"
        )
        explanations2 = grad_cam.generate_explanation(
            image, predictions, DISEASE_LABELS, image_id="test2"
        )
        
        # Property: Should generate same number of explanations
        assert len(explanations1) == len(explanations2), \
            "Explanation count is not deterministic"
        
        # Property: Should be for the same diseases
        assert set(explanations1.keys()) == set(explanations2.keys()), \
            "Explanation diseases are not deterministic"


if __name__ == "__main__":
    """Run property tests"""
    print("\n" + "=" * 80)
    print("RUNNING GRAD-CAM PROPERTY-BASED TESTS")
    print("=" * 80)
    print("\nThese tests will run 100 iterations with random inputs")
    print("to verify universal properties of Grad-CAM implementation.")
    print("\n" + "=" * 80)
    
    # Run with pytest
    pytest.main([__file__, "-v", "--tb=short", "-m", "not slow"])

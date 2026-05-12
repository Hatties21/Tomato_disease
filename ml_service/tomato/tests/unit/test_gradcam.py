"""
Unit Tests for Grad-CAM Generator

Tests for Task 6: GradCAM_Generator component
Requirements: 4.1, 4.2, 4.5
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import tempfile
import os
import cv2

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gradcam_generator import GradCAM, GradCAMVisualizer, generate_gradcam
from classifier import TomatoDiseaseClassifier
from config import BEST_MODEL_PATH, IMAGE_SIZE, HEATMAP_ALPHA


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_image():
    """Create a temporary sample image for testing"""
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        temp_path = f.name
        # Create a random RGB image
        img = Image.new('RGB', (256, 256), color=(100, 150, 200))
        img.save(temp_path)
    
    yield temp_path
    
    # Cleanup
    try:
        os.unlink(temp_path)
    except:
        pass


@pytest.fixture
def classifier():
    """Create classifier instance"""
    if not BEST_MODEL_PATH.exists():
        pytest.skip(f"Model checkpoint not found: {BEST_MODEL_PATH}")
    
    return TomatoDiseaseClassifier()


@pytest.fixture
def gradcam(classifier):
    """Create GradCAM instance"""
    return GradCAM(classifier.model)


@pytest.fixture
def visualizer():
    """Create GradCAMVisualizer instance"""
    return GradCAMVisualizer()


# ============================================================================
# Test GradCAM Initialization
# ============================================================================

def test_gradcam_initialization(classifier):
    """Test that GradCAM initializes correctly"""
    gradcam = GradCAM(classifier.model)
    
    assert gradcam.model is not None
    assert gradcam.target_layer is not None
    assert gradcam.target_layer_name is not None


def test_gradcam_hooks_registered(gradcam):
    """Test that forward and backward hooks are registered"""
    # After initialization, hooks should be registered
    # We can't directly test hooks, but we can test that they work
    # by running a forward and backward pass
    
    dummy_input = torch.randn(1, 3, 224, 224)
    output = gradcam.model(dummy_input)
    
    # Backward pass
    target_class = 0
    one_hot = torch.zeros_like(output)
    one_hot[0][target_class] = 1
    output.backward(gradient=one_hot)
    
    # Check that activations and gradients were captured
    assert gradcam.activations is not None
    assert gradcam.gradients is not None


# ============================================================================
# Test Heatmap Generation
# ============================================================================

def test_generate_heatmap_shape(gradcam, sample_image):
    """
    Property 5: Heatmap Dimension Consistency
    Test that heatmap dimensions match resized input (224x224)
    Requirements: 4.1, 4.5
    """
    from preprocessing import load_and_preprocess_image
    
    # Load image
    image_tensor = load_and_preprocess_image(sample_image)
    
    # Generate heatmap
    heatmap = gradcam.generate_heatmap(image_tensor)
    
    # Check shape
    assert heatmap.shape == (IMAGE_SIZE, IMAGE_SIZE)


def test_generate_heatmap_range(gradcam, sample_image):
    """
    Property 6: Heatmap Colormap Range
    Test that all pixel values fall within valid range [0, 1]
    Requirements: 4.2
    """
    from preprocessing import load_and_preprocess_image
    
    # Load image
    image_tensor = load_and_preprocess_image(sample_image)
    
    # Generate heatmap
    heatmap = gradcam.generate_heatmap(image_tensor)
    
    # Check range
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


def test_generate_heatmap_with_target_class(gradcam, sample_image):
    """Test heatmap generation with specific target class"""
    from preprocessing import load_and_preprocess_image
    
    # Load image
    image_tensor = load_and_preprocess_image(sample_image)
    
    # Generate heatmap for class 0
    heatmap = gradcam.generate_heatmap(image_tensor, target_class=0)
    
    assert heatmap.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


def test_generate_heatmap_different_sizes(gradcam, sample_image):
    """Test heatmap generation with different resize sizes"""
    from preprocessing import load_and_preprocess_image
    
    # Load image
    image_tensor = load_and_preprocess_image(sample_image)
    
    # Test different sizes
    sizes = [(224, 224), (256, 256), (512, 512)]
    
    for size in sizes:
        heatmap = gradcam.generate_heatmap(image_tensor, resize_to=size)
        assert heatmap.shape == size


# ============================================================================
# Test Visualizer
# ============================================================================

def test_visualizer_initialization():
    """Test that visualizer initializes correctly"""
    visualizer = GradCAMVisualizer()
    
    assert visualizer.colormap is not None
    assert visualizer.alpha == HEATMAP_ALPHA


def test_visualizer_custom_colormap():
    """Test visualizer with custom colormap"""
    visualizer = GradCAMVisualizer(colormap='viridis', alpha=0.5)
    
    assert visualizer.colormap == cv2.COLORMAP_VIRIDIS
    assert visualizer.alpha == 0.5


def test_apply_colormap(visualizer):
    """Test colormap application"""
    # Create dummy heatmap
    heatmap = np.random.rand(224, 224)
    
    # Apply colormap
    colored = visualizer.apply_colormap(heatmap)
    
    # Check shape and type
    assert colored.shape == (224, 224, 3)
    assert colored.dtype == np.uint8
    assert colored.min() >= 0
    assert colored.max() <= 255


def test_overlay_heatmap(visualizer):
    """Test heatmap overlay on image"""
    # Create dummy image and heatmap
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    heatmap = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Create overlay
    overlay = visualizer.overlay_heatmap(image, heatmap)
    
    # Check shape and type
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


def test_overlay_heatmap_different_sizes(visualizer):
    """Test overlay with different image and heatmap sizes"""
    # Create dummy image and heatmap with different sizes
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    heatmap = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Create overlay (should resize heatmap automatically)
    overlay = visualizer.overlay_heatmap(image, heatmap)
    
    # Check that overlay matches image size
    assert overlay.shape == image.shape


def test_save_visualization(visualizer, sample_image):
    """Test saving heatmap and overlay"""
    # Create dummy heatmap
    heatmap = np.random.rand(224, 224)
    
    # Save visualization
    with tempfile.TemporaryDirectory() as tmpdir:
        result = visualizer.save_visualization(
            sample_image,
            heatmap,
            output_dir=tmpdir,
            prefix="test"
        )
        
        # Check result structure
        assert "heatmap_path" in result
        assert "overlay_path" in result
        assert "original_size" in result
        
        # Check files exist
        assert Path(result["heatmap_path"]).exists()
        assert Path(result["overlay_path"]).exists()
        
        # Check file extensions
        assert result["heatmap_path"].endswith('.png')
        assert result["overlay_path"].endswith('.png')


# ============================================================================
# Test Convenience Function
# ============================================================================

def test_generate_gradcam_function(classifier, sample_image):
    """Test generate_gradcam convenience function"""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_gradcam(
            classifier.model,
            sample_image,
            save=True,
            output_dir=tmpdir
        )
        
        # Check result structure
        assert "heatmap" in result
        assert "target_class" in result
        assert "generation_time" in result
        assert "heatmap_path" in result
        assert "overlay_path" in result
        
        # Check heatmap
        assert isinstance(result["heatmap"], np.ndarray)
        assert result["heatmap"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert result["heatmap"].min() >= 0.0
        assert result["heatmap"].max() <= 1.0
        
        # Check target class
        assert isinstance(result["target_class"], int)
        assert 0 <= result["target_class"] < 10
        
        # Check generation time
        assert result["generation_time"] > 0
        
        # Check files
        assert Path(result["heatmap_path"]).exists()
        assert Path(result["overlay_path"]).exists()


def test_generate_gradcam_without_save(classifier, sample_image):
    """Test generate_gradcam without saving"""
    result = generate_gradcam(
        classifier.model,
        sample_image,
        save=False
    )
    
    # Check result structure
    assert "heatmap" in result
    assert "target_class" in result
    assert "generation_time" in result
    
    # Should not have paths
    assert "heatmap_path" not in result
    assert "overlay_path" not in result


def test_generate_gradcam_with_target_class(classifier, sample_image):
    """Test generate_gradcam with specific target class"""
    target_class = 5
    
    result = generate_gradcam(
        classifier.model,
        sample_image,
        target_class=target_class,
        save=False
    )
    
    # Check target class
    assert result["target_class"] == target_class


# ============================================================================
# Property-Based Tests
# ============================================================================

@pytest.mark.parametrize("target_class", [0, 1, 2, 5, 9])
def test_heatmap_for_different_classes(gradcam, sample_image, target_class):
    """Property test: Heatmap generation works for all classes"""
    from preprocessing import load_and_preprocess_image
    
    # Load image
    image_tensor = load_and_preprocess_image(sample_image)
    
    # Generate heatmap
    heatmap = gradcam.generate_heatmap(image_tensor, target_class=target_class)
    
    # Check validity
    assert heatmap.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


@pytest.mark.parametrize("colormap", ['jet', 'viridis', 'hot', 'cool'])
def test_different_colormaps(sample_image, colormap):
    """Property test: Different colormaps work correctly"""
    visualizer = GradCAMVisualizer(colormap=colormap)
    
    # Create dummy heatmap
    heatmap = np.random.rand(224, 224)
    
    # Apply colormap
    colored = visualizer.apply_colormap(heatmap)
    
    # Check validity
    assert colored.shape == (224, 224, 3)
    assert colored.dtype == np.uint8


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
def test_different_alpha_values(sample_image, alpha):
    """Property test: Different alpha values work correctly"""
    visualizer = GradCAMVisualizer(alpha=alpha)
    
    # Create dummy image and heatmap
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    heatmap = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Create overlay
    overlay = visualizer.overlay_heatmap(image, heatmap)
    
    # Check validity
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

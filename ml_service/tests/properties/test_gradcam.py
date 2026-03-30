"""
Property-Based Tests for Grad-CAM Generator

Properties tested:
- Property 20: Heatmap Round-Trip Consistency
- Property 21: Heatmap Serialization Format
- Property 22: Heatmap Deserialization
- Property 23: Heatmap File Uniqueness
"""

import os
import sys
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings
from pathlib import Path
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from explainability.grad_cam import GradCAM


# ============================================================================
# Test Strategies
# ============================================================================

@st.composite
def heatmap_strategy(draw):
    """Generate random heatmap arrays"""
    height = draw(st.integers(min_value=32, max_value=256))
    width = draw(st.integers(min_value=32, max_value=256))
    
    seed = draw(st.integers(min_value=0, max_value=2**31-1))
    rng = np.random.RandomState(seed)
    heatmap = rng.rand(height, width).astype(np.float32)
    
    return heatmap


# ============================================================================
# Property 20: Heatmap Round-Trip Consistency
# **Validates: Requirements 6.4**
# ============================================================================

@given(heatmap=heatmap_strategy())
@settings(max_examples=50, deadline=None)
def test_property_20_heatmap_roundtrip_consistency(heatmap):
    """
    Property 20: Heatmap Round-Trip Consistency
    
    For any valid heatmap object, serializing then deserializing
    should produce a visually equivalent heatmap (pixel values within 1% tolerance).
    """
    grad_cam = GradCAM()
    
    # Serialize
    serialized = grad_cam.serialize_heatmap(heatmap)
    
    # Deserialize
    deserialized = grad_cam.deserialize_heatmap(serialized)
    
    # Property 1: Shape should be preserved
    assert deserialized.shape == heatmap.shape, \
        f"Shape mismatch: {heatmap.shape} != {deserialized.shape}"
    
    # Property 2: Values should be within 1% tolerance
    assert np.allclose(heatmap, deserialized, rtol=0.01), \
        "Round-trip values differ by more than 1%"
    
    # Property 3: Min/max should be preserved
    assert abs(heatmap.min() - deserialized.min()) < 0.01
    assert abs(heatmap.max() - deserialized.max()) < 0.01


# ============================================================================
# Property 21: Heatmap Serialization Format
# **Validates: Requirements 6.1**
# ============================================================================

@given(heatmap=heatmap_strategy())
@settings(max_examples=50, deadline=None)
def test_property_21_heatmap_serialization_format(heatmap):
    """
    Property 21: Heatmap Serialization Format
    
    For any heatmap, the serialized format should be valid JSON
    containing shape, dtype, values, and metadata fields.
    """
    grad_cam = GradCAM()
    
    # Serialize
    serialized = grad_cam.serialize_heatmap(heatmap)
    
    # Property 1: Should be a dictionary
    assert isinstance(serialized, dict), \
        "Serialized heatmap should be a dictionary"
    
    # Property 2: Should contain required fields
    required_fields = ['shape', 'dtype', 'values', 'colormap', 
                      'min_value', 'max_value', 'mean_value', 'timestamp']
    for field in required_fields:
        assert field in serialized, \
            f"Missing required field: {field}"
    
    # Property 3: Shape should match
    assert serialized['shape'] == list(heatmap.shape)
    
    # Property 4: Values should be base64 string
    assert isinstance(serialized['values'], str)
    
    # Property 5: Min/max/mean should be floats
    assert isinstance(serialized['min_value'], float)
    assert isinstance(serialized['max_value'], float)
    assert isinstance(serialized['mean_value'], float)


# ============================================================================
# Property 22: Heatmap Deserialization
# **Validates: Requirements 6.2**
# ============================================================================

@given(heatmap=heatmap_strategy())
@settings(max_examples=50, deadline=None)
def test_property_22_heatmap_deserialization(heatmap):
    """
    Property 22: Heatmap Deserialization
    
    For any valid serialized heatmap data, the System should
    successfully reconstruct the heatmap array.
    """
    grad_cam = GradCAM()
    
    # Serialize
    serialized = grad_cam.serialize_heatmap(heatmap)
    
    # Deserialize
    deserialized = grad_cam.deserialize_heatmap(serialized)
    
    # Property 1: Should return numpy array
    assert isinstance(deserialized, np.ndarray), \
        "Deserialized heatmap should be numpy array"
    
    # Property 2: Should be 2D
    assert len(deserialized.shape) == 2, \
        "Deserialized heatmap should be 2D"
    
    # Property 3: Should be float32
    assert deserialized.dtype == np.float32, \
        f"Expected float32, got {deserialized.dtype}"
    
    # Property 4: Values should be in valid range
    assert np.all(deserialized >= 0.0) and np.all(deserialized <= 1.0), \
        "Deserialized values should be in [0, 1]"


# ============================================================================
# Property 23: Heatmap File Uniqueness
# **Validates: Requirements 13.5**
# ============================================================================

def test_property_23_heatmap_file_uniqueness():
    """
    Property 23: Heatmap File Uniqueness
    
    For any exported file, the filename should be unique and include
    timestamp and patient_id to prevent collisions.
    """
    grad_cam = GradCAM()
    
    # Generate multiple filenames
    filenames = []
    for i in range(10):
        filename = grad_cam.generate_unique_filename(
            image_id=f"patient_{i}",
            disease_name="Pneumonia"
        )
        filenames.append(filename)
    
    # Property 1: All filenames should be unique
    assert len(filenames) == len(set(filenames)), \
        "Generated filenames are not unique"
    
    # Property 2: Filenames should contain image_id
    for i, filename in enumerate(filenames):
        assert f"patient_{i}" in filename, \
            f"Filename should contain image_id"
    
    # Property 3: Filenames should contain disease_name
    for filename in filenames:
        assert "Pneumonia" in filename, \
            "Filename should contain disease_name"
    
    # Property 4: Filenames should have timestamp
    for filename in filenames:
        # Should have format: imageId_disease_timestamp.ext
        parts = filename.split('_')
        assert len(parts) >= 3, \
            "Filename should have timestamp component"


# ============================================================================
# Integration Tests
# ============================================================================

def test_heatmap_json_save_load():
    """Test saving and loading heatmap as JSON"""
    grad_cam = GradCAM()
    
    # Create test heatmap
    heatmap = np.random.rand(64, 64).astype(np.float32)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
        tmp_path = tmp.name
    
    try:
        # Save
        grad_cam.save_heatmap_json(heatmap, tmp_path)
        
        # Load
        loaded = grad_cam.load_heatmap_json(tmp_path)
        
        # Verify
        assert loaded.shape == heatmap.shape
        assert np.allclose(heatmap, loaded, rtol=0.01)
        
        print(f"✓ JSON save/load test passed")
        
    finally:
        # Cleanup
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_color_mapping():
    """Test color mapping functionality"""
    grad_cam = GradCAM()
    
    # Create test heatmap
    heatmap = np.random.rand(64, 64).astype(np.float32)
    
    # Apply different colormaps
    colormaps = ['jet', 'hot', 'rainbow', 'cool']
    
    for colormap in colormaps:
        colored = grad_cam.apply_color_mapping(heatmap, colormap=colormap)
        
        # Verify output
        assert colored.shape == (64, 64, 3), \
            f"Colored heatmap should be (H, W, 3), got {colored.shape}"
        assert colored.dtype == np.uint8, \
            f"Colored heatmap should be uint8, got {colored.dtype}"
    
    print(f"✓ Color mapping test passed for {len(colormaps)} colormaps")


def test_heatmap_overlay():
    """Test heatmap overlay functionality"""
    grad_cam = GradCAM()
    
    # Create test image and heatmap
    image = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    heatmap = np.random.rand(128, 128).astype(np.float32)
    
    # Test with different alpha values
    for alpha in [0.2, 0.4, 0.6, 0.8]:
        overlayed = grad_cam.overlay_heatmap(image, heatmap, alpha=alpha)
        
        # Verify output
        assert overlayed.shape == (128, 128, 3), \
            f"Overlayed image should be (H, W, 3)"
        assert overlayed.dtype == np.uint8, \
            "Overlayed image should be uint8"
    
    print(f"✓ Heatmap overlay test passed")


def test_compute_heatmap():
    """Test heatmap computation (mock mode)"""
    grad_cam = GradCAM()
    
    # Create test image
    image = np.random.rand(1, 224, 224, 3).astype(np.float32)
    
    # Compute heatmap for different classes
    for class_idx in range(5):
        heatmap = grad_cam.compute_heatmap(image, class_idx)
        
        # Verify output
        assert isinstance(heatmap, np.ndarray)
        assert len(heatmap.shape) == 2
        assert np.all(heatmap >= 0.0) and np.all(heatmap <= 1.0)
    
    print(f"✓ Compute heatmap test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

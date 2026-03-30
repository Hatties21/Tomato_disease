"""
Property-Based Tests for Annotation Validation

Tests Property 43: Annotation Bounding Box Validity
Validates: Requirements 14.5

Property: For any annotation with bounding box coordinates,
the coordinates should be valid (x_min < x_max, y_min < y_max)
and within reasonable image dimensions.
"""

import sys
import os
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from hypothesis import given, strategies as st, assume, settings
import pandas as pd
import numpy as np

from components.vindrcxr_dataset_loader import VinDrCXRDatasetLoader


# Strategy for generating bounding boxes
@st.composite
def bounding_box_strategy(draw):
    """Generate random bounding box coordinates"""
    # Generate coordinates
    x_min = draw(st.integers(min_value=0, max_value=2000))
    y_min = draw(st.integers(min_value=0, max_value=2000))
    x_max = draw(st.integers(min_value=x_min + 1, max_value=3000))
    y_max = draw(st.integers(min_value=y_min + 1, max_value=3000))
    
    return {
        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max
    }


@st.composite
def annotation_dataframe_strategy(draw, n_annotations=None):
    """Generate a DataFrame with annotation data"""
    if n_annotations is None:
        n_annotations = draw(st.integers(min_value=1, max_value=100))
    
    annotations = []
    for i in range(n_annotations):
        bbox = draw(bounding_box_strategy())
        annotation = {
            'image_id': f'img_{i:06d}',
            'class_name': draw(st.sampled_from([
                'Pneumothorax', 'Pleural Effusion', 'Consolidation',
                'Atelectasis', 'Cardiomegaly', 'Mass', 'Nodule'
            ])),
            'x_min': bbox['x_min'],
            'y_min': bbox['y_min'],
            'x_max': bbox['x_max'],
            'y_max': bbox['y_max'],
            'rad_id': draw(st.integers(min_value=1, max_value=5))
        }
        annotations.append(annotation)
    
    return pd.DataFrame(annotations)


class TestAnnotationValidation:
    """Property-based tests for annotation validation"""
    
    @given(annotation_dataframe_strategy())
    @settings(max_examples=100, deadline=None)
    def test_property_43_valid_bounding_boxes(self, df):
        """
        Property 43: Annotation Bounding Box Validity
        
        For any annotation DataFrame, after validation:
        - All x_min < x_max
        - All y_min < y_max
        - All coordinates >= 0
        - All coordinates within reasonable bounds (< 3000)
        """
        # Initialize loader
        loader = VinDrCXRDatasetLoader()
        
        # Validate bounding boxes
        df_valid = loader.validate_bounding_boxes(df)
        
        # Property 1: x_min < x_max for all valid boxes
        assert all(df_valid['x_min'] < df_valid['x_max']), \
            "All valid bounding boxes should have x_min < x_max"
        
        # Property 2: y_min < y_max for all valid boxes
        assert all(df_valid['y_min'] < df_valid['y_max']), \
            "All valid bounding boxes should have y_min < y_max"
        
        # Property 3: All coordinates >= 0
        assert all(df_valid['x_min'] >= 0), "x_min should be >= 0"
        assert all(df_valid['y_min'] >= 0), "y_min should be >= 0"
        assert all(df_valid['x_max'] >= 0), "x_max should be >= 0"
        assert all(df_valid['y_max'] >= 0), "y_max should be >= 0"
        
        # Property 4: All coordinates within reasonable bounds
        assert all(df_valid['x_max'] <= 3000), "x_max should be <= 3000"
        assert all(df_valid['y_max'] <= 3000), "y_max should be <= 3000"
        
        # Property 5: Number of valid boxes <= original boxes
        assert len(df_valid) <= len(df), \
            "Validation should not add new bounding boxes"
    
    @given(st.integers(min_value=1, max_value=1000))
    @settings(max_examples=50, deadline=None)
    def test_property_43_invalid_boxes_removed(self, n_boxes):
        """
        Property 43: Invalid Bounding Boxes Removal
        
        For any DataFrame containing invalid bounding boxes,
        validation should remove them.
        """
        # Create DataFrame with some invalid boxes
        data = []
        for i in range(n_boxes):
            # Mix of valid and invalid boxes
            if i % 3 == 0:  # Invalid: x_min >= x_max
                bbox = {
                    'image_id': f'img_{i:06d}',
                    'class_name': 'Pneumothorax',
                    'x_min': 200,
                    'y_min': 100,
                    'x_max': 100,  # Invalid!
                    'y_max': 300,
                    'rad_id': 1
                }
            elif i % 3 == 1:  # Invalid: negative coordinates
                bbox = {
                    'image_id': f'img_{i:06d}',
                    'class_name': 'Pleural Effusion',
                    'x_min': -10,  # Invalid!
                    'y_min': 100,
                    'x_max': 200,
                    'y_max': 300,
                    'rad_id': 1
                }
            else:  # Valid
                bbox = {
                    'image_id': f'img_{i:06d}',
                    'class_name': 'Consolidation',
                    'x_min': 100,
                    'y_min': 100,
                    'x_max': 200,
                    'y_max': 300,
                    'rad_id': 1
                }
            data.append(bbox)
        
        df = pd.DataFrame(data)
        
        # Initialize loader
        loader = VinDrCXRDatasetLoader()
        
        # Validate
        df_valid = loader.validate_bounding_boxes(df)
        
        # Property: Invalid boxes should be removed
        expected_valid = n_boxes // 3 + (1 if n_boxes % 3 == 2 else 0)
        assert len(df_valid) == expected_valid, \
            f"Expected {expected_valid} valid boxes, got {len(df_valid)}"
        
        # Property: All remaining boxes should be valid
        assert all(df_valid['x_min'] < df_valid['x_max'])
        assert all(df_valid['y_min'] < df_valid['y_max'])
        assert all(df_valid['x_min'] >= 0)
        assert all(df_valid['y_min'] >= 0)
    
    @given(annotation_dataframe_strategy(n_annotations=st.integers(min_value=10, max_value=100)))
    @settings(max_examples=50, deadline=None)
    def test_property_43_preserves_valid_data(self, df):
        """
        Property 43: Valid Data Preservation
        
        For any DataFrame with valid bounding boxes,
        validation should preserve all data.
        """
        # Initialize loader
        loader = VinDrCXRDatasetLoader()
        
        # Validate
        df_valid = loader.validate_bounding_boxes(df)
        
        # Property: All valid boxes should be preserved
        assert len(df_valid) == len(df), \
            "Validation should preserve all valid bounding boxes"
        
        # Property: Data should be unchanged
        pd.testing.assert_frame_equal(df_valid.reset_index(drop=True), 
                                     df.reset_index(drop=True))
    
    @given(st.integers(min_value=0, max_value=2000),
           st.integers(min_value=0, max_value=2000))
    @settings(max_examples=100, deadline=None)
    def test_property_43_coordinate_ordering(self, x_min, y_min):
        """
        Property 43: Coordinate Ordering
        
        For any valid bounding box, x_min < x_max and y_min < y_max.
        """
        # Generate valid coordinates
        x_max = x_min + np.random.randint(10, 500)
        y_max = y_min + np.random.randint(10, 500)
        
        # Create DataFrame
        df = pd.DataFrame([{
            'image_id': 'test_img',
            'class_name': 'Pneumothorax',
            'x_min': x_min,
            'y_min': y_min,
            'x_max': x_max,
            'y_max': y_max,
            'rad_id': 1
        }])
        
        # Initialize loader
        loader = VinDrCXRDatasetLoader()
        
        # Validate
        df_valid = loader.validate_bounding_boxes(df)
        
        # Property: Should have exactly 1 valid box
        assert len(df_valid) == 1, "Valid box should be preserved"
        
        # Property: Coordinates should maintain ordering
        row = df_valid.iloc[0]
        assert row['x_min'] < row['x_max'], "x_min should be < x_max"
        assert row['y_min'] < row['y_max'], "y_min should be < y_max"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

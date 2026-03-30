"""
Integration Tests for Preprocessing and Detection

This module tests the integration between PreprocessingPipeline
and LungDetectionModel to ensure they work together correctly.

Tests verify:
- Preprocessed images can be fed to detection model
- Detection outputs have correct format
- End-to-end workflow functions properly
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from components.lung_preprocessing import PreprocessingPipeline
from components.lung_detection_model import LungDetectionModel, Detection


class TestPreprocessingDetectionIntegration:
    """Integration tests for preprocessing and detection"""
    
    @pytest.fixture
    def preprocessing_pipeline(self):
        """Create preprocessing pipeline"""
        return PreprocessingPipeline(
            target_size=(512, 512),
            apply_clahe=True,
            normalize=True,
            lung_segmentation=False
        )
    
    @pytest.fixture
    def detection_model(self):
        """Create detection model"""
        return LungDetectionModel(
            model_path=None,  # Mock mode
            device='cpu',
            confidence_threshold=0.3
        )
    
    def test_preprocessed_image_format(self, preprocessing_pipeline):
        """
        Test that preprocessed images have correct format for detection
        
        Verifies:
        - Output shape is correct
        - Output dtype is compatible
        - Values are in expected range
        """
        # Find sample image
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))
        
        if not sample_images:
            pytest.skip("No sample images found")
        
        # Preprocess image
        image_path = str(sample_images[0])
        preprocessed, metadata = preprocessing_pipeline.preprocess(
            image_path,
            return_metadata=True
        )
        
        # Verify shape
        assert preprocessed.shape == (512, 512), \
            f"Expected shape (512, 512), got {preprocessed.shape}"
        
        # Verify dtype
        assert preprocessed.dtype in [np.float32, np.float64], \
            f"Expected float dtype, got {preprocessed.dtype}"
        
        # Verify values are finite
        assert np.all(np.isfinite(preprocessed)), \
            "Preprocessed image contains NaN or Inf"
        
        print(f"✓ Preprocessed image format is correct")
        print(f"  Shape: {preprocessed.shape}")
        print(f"  Dtype: {preprocessed.dtype}")
        print(f"  Value range: [{preprocessed.min():.3f}, {preprocessed.max():.3f}]")
    
    def test_detection_accepts_preprocessed_image(
        self,
        preprocessing_pipeline,
        detection_model
    ):
        """
        Test that detection model accepts preprocessed images
        
        Verifies:
        - Model can process preprocessed images
        - No errors occur during inference
        - Output format is correct
        """
        # Find sample image
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))
        
        if not sample_images:
            pytest.skip("No sample images found")
        
        # Preprocess image
        image_path = str(sample_images[0])
        preprocessed = preprocessing_pipeline.preprocess(image_path)
        
        # Convert to uint8 for detection (model expects 0-255 range)
        # Denormalize if normalized
        if preprocessing_pipeline.normalize:
            # Reverse normalization
            denormalized = (preprocessed * preprocessing_pipeline.normalize_std + 
                          preprocessing_pipeline.normalize_mean)
            # Clip to [0, 1] and scale to [0, 255]
            denormalized = np.clip(denormalized, 0, 1) * 255
            image_for_detection = denormalized.astype(np.uint8)
        else:
            image_for_detection = (preprocessed * 255).astype(np.uint8)
        
        # Run detection
        detections = detection_model.predict(image_for_detection)
        
        # Verify output
        assert isinstance(detections, list), \
            "Detection output should be a list"
        
        for det in detections:
            assert isinstance(det, Detection), \
                f"Expected Detection object, got {type(det)}"
        
        print(f"✓ Detection model accepts preprocessed images")
        print(f"  Found {len(detections)} detections")
    
    def test_end_to_end_workflow(
        self,
        preprocessing_pipeline,
        detection_model
    ):
        """
        Test complete end-to-end workflow
        
        Verifies:
        - Load image -> Preprocess -> Detect works seamlessly
        - All outputs have correct format
        - No errors in the pipeline
        """
        # Find sample images
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))[:3]
        
        if not sample_images:
            pytest.skip("No sample images found")
        
        results = []
        
        for image_path in sample_images:
            # Step 1: Preprocess
            preprocessed, metadata = preprocessing_pipeline.preprocess(
                str(image_path),
                return_metadata=True
            )
            
            # Step 2: Convert for detection
            if preprocessing_pipeline.normalize:
                denormalized = (preprocessed * preprocessing_pipeline.normalize_std + 
                              preprocessing_pipeline.normalize_mean)
                denormalized = np.clip(denormalized, 0, 1) * 255
                image_for_detection = denormalized.astype(np.uint8)
            else:
                image_for_detection = (preprocessed * 255).astype(np.uint8)
            
            # Step 3: Detect
            detections = detection_model.predict(image_for_detection)
            
            # Store results
            results.append({
                'image_path': str(image_path),
                'metadata': metadata,
                'num_detections': len(detections),
                'detections': detections
            })
        
        # Verify all results
        assert len(results) == len(sample_images), \
            "Not all images were processed"
        
        for result in results:
            assert 'image_path' in result
            assert 'metadata' in result
            assert 'num_detections' in result
            assert 'detections' in result
            assert isinstance(result['detections'], list)
        
        print(f"✓ End-to-end workflow successful")
        print(f"  Processed {len(results)} images")
        print(f"  Total detections: {sum(r['num_detections'] for r in results)}")
    
    def test_batch_processing_integration(
        self,
        preprocessing_pipeline,
        detection_model
    ):
        """
        Test batch processing integration
        
        Verifies:
        - Batch preprocessing works
        - Batch detection works
        - Results are consistent
        """
        # Find sample images
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))[:5]
        
        if len(sample_images) < 2:
            pytest.skip("Not enough sample images for batch test")
        
        # Batch preprocess
        image_paths = [str(p) for p in sample_images]
        preprocessed_batch, metadata_list = preprocessing_pipeline.preprocess_batch(
            image_paths,
            return_metadata=True
        )
        
        # Verify batch shape
        assert preprocessed_batch.shape[0] == len(sample_images), \
            "Batch size mismatch"
        assert preprocessed_batch.shape[1:] == (512, 512), \
            "Image dimensions mismatch"
        
        # Convert batch for detection
        batch_for_detection = []
        for preprocessed in preprocessed_batch:
            if preprocessing_pipeline.normalize:
                denormalized = (preprocessed * preprocessing_pipeline.normalize_std + 
                              preprocessing_pipeline.normalize_mean)
                denormalized = np.clip(denormalized, 0, 1) * 255
                image_for_detection = denormalized.astype(np.uint8)
            else:
                image_for_detection = (preprocessed * 255).astype(np.uint8)
            batch_for_detection.append(image_for_detection)
        
        # Batch detect
        batch_detections = detection_model.predict_batch(batch_for_detection)
        
        # Verify batch results
        assert len(batch_detections) == len(sample_images), \
            "Batch detection count mismatch"
        
        for detections in batch_detections:
            assert isinstance(detections, list)
            for det in detections:
                assert isinstance(det, Detection)
        
        print(f"✓ Batch processing integration successful")
        print(f"  Processed {len(batch_detections)} images in batch")
        print(f"  Total detections: {sum(len(d) for d in batch_detections)}")
    
    def test_detection_output_format(
        self,
        preprocessing_pipeline,
        detection_model
    ):
        """
        Test that detection outputs have correct format
        
        Verifies:
        - All required fields are present
        - Field types are correct
        - Values are in valid ranges
        """
        # Find sample image
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))
        
        if not sample_images:
            pytest.skip("No sample images found")
        
        # Preprocess and detect
        image_path = str(sample_images[0])
        preprocessed = preprocessing_pipeline.preprocess(image_path)
        
        # Convert for detection
        if preprocessing_pipeline.normalize:
            denormalized = (preprocessed * preprocessing_pipeline.normalize_std + 
                          preprocessing_pipeline.normalize_mean)
            denormalized = np.clip(denormalized, 0, 1) * 255
            image_for_detection = denormalized.astype(np.uint8)
        else:
            image_for_detection = (preprocessed * 255).astype(np.uint8)
        
        detections = detection_model.predict(image_for_detection)
        
        # Verify each detection
        for det in detections:
            # Check attributes exist
            assert hasattr(det, 'disease_name')
            assert hasattr(det, 'bbox')
            assert hasattr(det, 'confidence')
            assert hasattr(det, 'class_id')
            
            # Check types
            assert isinstance(det.disease_name, str)
            assert isinstance(det.bbox, tuple)
            assert isinstance(det.confidence, (float, np.floating))
            assert isinstance(det.class_id, (int, np.integer))
            
            # Check bbox format
            assert len(det.bbox) == 4
            x_min, y_min, x_max, y_max = det.bbox
            assert x_min < x_max
            assert y_min < y_max
            
            # Check confidence range
            assert 0.0 <= det.confidence <= 1.0
            
            # Check to_dict works
            det_dict = det.to_dict()
            assert isinstance(det_dict, dict)
            assert 'disease_name' in det_dict
            assert 'bbox' in det_dict
            assert 'confidence' in det_dict
            assert 'class_id' in det_dict
        
        print(f"✓ Detection output format is correct")
        print(f"  Verified {len(detections)} detections")


def test_checkpoint_summary():
    """
    Summary test for checkpoint
    
    This test runs a complete workflow and prints a summary.
    """
    print("\n" + "=" * 80)
    print("CHECKPOINT 4: Preprocessing and Detection Integration")
    print("=" * 80)
    
    # Initialize components
    preprocessing = PreprocessingPipeline(
        target_size=(512, 512),
        apply_clahe=True,
        normalize=True
    )
    
    detection = LungDetectionModel(
        model_path=None,
        device='cpu',
        confidence_threshold=0.3
    )
    
    print("\n✓ Components initialized successfully")
    print(f"  Preprocessing: {preprocessing.target_size}, CLAHE={preprocessing.apply_clahe}")
    print(f"  Detection: device={detection.device}, conf_threshold={detection.confidence_threshold}")
    
    # Find sample images
    sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))[:3]
    
    if not sample_images:
        print("\n⚠ No sample images found - skipping workflow test")
        return
    
    print(f"\n✓ Found {len(sample_images)} sample images")
    
    # Process images
    total_detections = 0
    
    for i, image_path in enumerate(sample_images, 1):
        # Preprocess
        preprocessed = preprocessing.preprocess(str(image_path))
        
        # Convert for detection
        denormalized = (preprocessed * preprocessing.normalize_std + 
                       preprocessing.normalize_mean)
        denormalized = np.clip(denormalized, 0, 1) * 255
        image_for_detection = denormalized.astype(np.uint8)
        
        # Detect
        detections = detection.predict(image_for_detection)
        total_detections += len(detections)
        
        print(f"\n  Image {i}: {image_path.name}")
        print(f"    Detections: {len(detections)}")
        for det in detections[:2]:  # Show first 2
            print(f"      - {det.disease_name}: {det.confidence:.3f}")
    
    print(f"\n✓ Workflow completed successfully")
    print(f"  Total detections: {total_detections}")
    print("\n" + "=" * 80)
    print("CHECKPOINT 4: PASSED ✓")
    print("=" * 80)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short", "-s"])

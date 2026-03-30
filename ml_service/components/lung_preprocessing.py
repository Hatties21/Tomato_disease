"""
Lung X-ray Preprocessing Pipeline

This module handles preprocessing of chest X-ray images for the detection model.
Supports DICOM, PNG, and JPG formats with various preprocessing steps.

Key Features:
- DICOM file loading with metadata extraction
- Image resizing to target dimensions
- CLAHE contrast enhancement
- Normalization with dataset statistics
- Optional lung segmentation
- Batch processing support
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Dict, Optional, Union, List
from PIL import Image
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException

# Try to import pydicom (optional dependency)
try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False
    logging.warning("pydicom not available - DICOM support disabled")


class PreprocessingPipeline:
    """
    Preprocessing pipeline for chest X-ray images
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        apply_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: Tuple[int, int] = (8, 8),
        normalize: bool = True,
        normalize_mean: float = 0.485,
        normalize_std: float = 0.229,
        lung_segmentation: bool = False
    ):
        """
        Initialize preprocessing pipeline
        
        Args:
            target_size: Target image dimensions (width, height)
            apply_clahe: Whether to apply CLAHE contrast enhancement
            clahe_clip_limit: CLAHE clip limit (default 2.0)
            clahe_tile_size: CLAHE tile grid size (default 8x8)
            normalize: Whether to normalize pixel values
            normalize_mean: Mean for normalization (ImageNet default)
            normalize_std: Std for normalization (ImageNet default)
            lung_segmentation: Whether to apply lung segmentation
        """
        self.target_size = target_size
        self.apply_clahe = apply_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.normalize = normalize
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.lung_segmentation = lung_segmentation
        
        # Create CLAHE object
        if self.apply_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_size
            )
        
        logging.info(f"Preprocessing pipeline initialized:")
        logging.info(f"  Target size: {target_size}")
        logging.info(f"  CLAHE: {apply_clahe}")
        logging.info(f"  Normalization: {normalize}")
        logging.info(f"  Lung segmentation: {lung_segmentation}")
    
    def load_dicom(self, dicom_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load DICOM file and extract metadata
        
        Args:
            dicom_path: Path to DICOM file
            
        Returns:
            Tuple of (pixel_array, metadata_dict)
            
        Raises:
            MLServiceException: If DICOM loading fails
        """
        try:
            if not DICOM_AVAILABLE:
                raise ImportError("pydicom not installed. Install with: pip install pydicom")
            
            # Read DICOM file
            dcm = pydicom.dcmread(dicom_path)
            
            # Extract pixel array
            pixel_array = dcm.pixel_array
            
            # Extract metadata
            metadata = {
                'patient_age': getattr(dcm, 'PatientAge', None),
                'patient_gender': getattr(dcm, 'PatientSex', None),
                'view_position': getattr(dcm, 'ViewPosition', None),
                'image_width': pixel_array.shape[1],
                'image_height': pixel_array.shape[0],
                'photometric_interpretation': getattr(dcm, 'PhotometricInterpretation', None),
                'bits_stored': getattr(dcm, 'BitsStored', None)
            }
            
            # Handle photometric interpretation
            if metadata['photometric_interpretation'] == 'MONOCHROME1':
                # Invert if MONOCHROME1 (dark is high value)
                pixel_array = np.max(pixel_array) - pixel_array
            
            # Convert to 8-bit if needed
            if pixel_array.dtype != np.uint8:
                pixel_array = self._convert_to_uint8(pixel_array)
            
            logging.info(f"Loaded DICOM: {dicom_path}")
            logging.info(f"  Shape: {pixel_array.shape}")
            logging.info(f"  Patient: {metadata['patient_age']}, {metadata['patient_gender']}")
            logging.info(f"  View: {metadata['view_position']}")
            
            return pixel_array, metadata
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def load_image(self, image_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load image from file (DICOM, PNG, or JPG)
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (pixel_array, metadata_dict)
            
        Raises:
            MLServiceException: If image loading fails
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            # Check file extension
            ext = image_path.suffix.lower()
            
            if ext in ['.dcm', '.dicom']:
                # Load DICOM
                return self.load_dicom(str(image_path))
            
            elif ext in ['.png', '.jpg', '.jpeg']:
                # Load regular image
                image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                
                if image is None:
                    raise ValueError(f"Failed to load image: {image_path}")
                
                metadata = {
                    'image_width': image.shape[1],
                    'image_height': image.shape[0],
                    'format': ext[1:]
                }
                
                return image, metadata
            
            else:
                raise ValueError(f"Unsupported image format: {ext}")
                
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def _convert_to_uint8(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to uint8 format
        
        Args:
            image: Input image
            
        Returns:
            Image in uint8 format
        """
        # Normalize to 0-255 range
        image_min = np.min(image)
        image_max = np.max(image)
        
        if image_max > image_min:
            image = ((image - image_min) / (image_max - image_min) * 255).astype(np.uint8)
        else:
            image = np.zeros_like(image, dtype=np.uint8)
        
        return image
    
    def resize_image(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Resize image to target dimensions
        
        Args:
            image: Input image
            target_size: Target size (width, height). If None, uses self.target_size
            
        Returns:
            Resized image
        """
        try:
            if target_size is None:
                target_size = self.target_size
            
            # Choose interpolation method based on scaling
            current_size = (image.shape[1], image.shape[0])
            
            if current_size[0] > target_size[0] or current_size[1] > target_size[1]:
                # Downsampling - use INTER_AREA
                interpolation = cv2.INTER_AREA
            else:
                # Upsampling - use INTER_CUBIC
                interpolation = cv2.INTER_CUBIC
            
            resized = cv2.resize(image, target_size, interpolation=interpolation)
            
            return resized
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def apply_clahe_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input grayscale image
            
        Returns:
            Contrast-enhanced image
        """
        try:
            if not self.apply_clahe:
                return image
            
            # Ensure image is uint8
            if image.dtype != np.uint8:
                image = self._convert_to_uint8(image)
            
            # Apply CLAHE
            enhanced = self.clahe.apply(image)
            
            return enhanced
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values using dataset statistics
        
        Args:
            image: Input image (0-255 range)
            
        Returns:
            Normalized image (mean=0, std=1 approximately) OR original uint8 if normalize=False
        """
        try:
            if not self.normalize:
                # CRITICAL FIX: Keep as uint8 [0,255] for YOLO models
                # YOLO expects uint8 images, NOT float32
                if image.dtype != np.uint8:
                    image = np.clip(image, 0, 255).astype(np.uint8)
                return image
            
            # Convert to float and scale to [0, 1]
            image = image.astype(np.float32) / 255.0
            
            # Normalize: (x - mean) / std
            image = (image - self.normalize_mean) / self.normalize_std
            
            return image
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def segment_lungs_threshold(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment lung regions using threshold-based method (fast, no model required)
        
        Args:
            image: Input grayscale image (0-255 range)
            
        Returns:
            Tuple of (segmented_image, lung_mask)
        """
        try:
            # Ensure uint8
            if image.dtype != np.uint8:
                image = self._convert_to_uint8(image)
            
            # Apply Otsu's thresholding
            _, binary = cv2.threshold(
                image, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            
            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Find largest connected components (lungs)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            
            # Keep only the 2 largest components (left and right lung)
            if num_labels > 2:
                # Sort by area (excluding background)
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest_indices = np.argsort(areas)[-2:] + 1
                
                # Create mask
                mask = np.zeros_like(binary)
                for idx in largest_indices:
                    mask[labels == idx] = 255
            else:
                mask = binary
            
            # Apply mask to original image
            segmented = cv2.bitwise_and(image, image, mask=mask)
            
            return segmented, mask
            
        except Exception as e:
            logging.warning(f"Threshold-based lung segmentation failed: {str(e)}")
            # Return original image and full mask
            return image, np.ones_like(image) * 255
    
    def segment_lungs_unet(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment lung regions using U-Net based model (more accurate, requires model)
        
        This method uses a pre-trained U-Net model for lung segmentation.
        If model is not available, falls back to threshold-based method.
        
        Args:
            image: Input grayscale image (0-255 range)
            
        Returns:
            Tuple of (segmented_image, lung_mask)
        """
        try:
            # TODO: Implement U-Net based segmentation
            # For now, this is a placeholder that uses advanced morphological operations
            # In production, load a pre-trained U-Net model here
            
            logging.info("U-Net segmentation not yet implemented, using enhanced threshold method")
            
            # Ensure uint8
            if image.dtype != np.uint8:
                image = self._convert_to_uint8(image)
            
            # Enhanced preprocessing for better segmentation
            # Apply bilateral filter to reduce noise while preserving edges
            filtered = cv2.bilateralFilter(image, 9, 75, 75)
            
            # Apply adaptive thresholding for better local contrast
            binary = cv2.adaptiveThreshold(
                filtered, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
            
            # Morphological operations with larger kernels
            kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            
            # Close small holes
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large)
            # Remove small noise
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours by area and position
            valid_contours = []
            image_area = image.shape[0] * image.shape[1]
            
            for contour in contours:
                area = cv2.contourArea(contour)
                # Lung regions should be 5-40% of image area
                if 0.05 * image_area < area < 0.4 * image_area:
                    # Check if contour is roughly in the center region
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        # Lungs should be in central 80% of image
                        if (0.1 * image.shape[1] < cx < 0.9 * image.shape[1] and
                            0.1 * image.shape[0] < cy < 0.9 * image.shape[0]):
                            valid_contours.append(contour)
            
            # Create mask from valid contours
            mask = np.zeros_like(binary)
            if valid_contours:
                # Keep top 2 largest contours (left and right lung)
                valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:2]
                cv2.drawContours(mask, valid_contours, -1, 255, -1)
            else:
                # If no valid contours, use full image
                mask = np.ones_like(binary) * 255
            
            # Apply mask to original image
            segmented = cv2.bitwise_and(image, image, mask=mask)
            
            return segmented, mask
            
        except Exception as e:
            logging.warning(f"U-Net lung segmentation failed: {str(e)}")
            # Fallback to threshold method
            return self.segment_lungs_threshold(image)
    
    def segment_lungs(self, image: np.ndarray, method: str = 'unet') -> np.ndarray:
        """
        Segment lung regions from chest X-ray (optional feature)
        
        Supports multiple segmentation methods:
        - 'threshold': Fast threshold-based segmentation
        - 'unet': U-Net based segmentation (more accurate)
        
        Args:
            image: Input grayscale image (0-255 range)
            method: Segmentation method ('threshold' or 'unet')
            
        Returns:
            Segmented image with lung regions isolated
        """
        try:
            if not self.lung_segmentation:
                return image
            
            # Choose segmentation method
            if method == 'threshold':
                segmented, mask = self.segment_lungs_threshold(image)
            elif method == 'unet':
                segmented, mask = self.segment_lungs_unet(image)
            else:
                logging.warning(f"Unknown segmentation method: {method}, using threshold")
                segmented, mask = self.segment_lungs_threshold(image)
            
            return segmented
            
        except Exception as e:
            logging.warning(f"Lung segmentation failed: {str(e)}")
            return image  # Return original if segmentation fails
    
    def preprocess(
        self,
        image_path: str,
        return_metadata: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        """
        Complete preprocessing pipeline
        
        Args:
            image_path: Path to image file
            return_metadata: Whether to return metadata
            
        Returns:
            Preprocessed image tensor (H, W) or (image, metadata) if return_metadata=True
            
        Raises:
            MLServiceException: If preprocessing fails
        """
        try:
            # Step 1: Load image
            image, metadata = self.load_image(image_path)
            
            # Step 2: Resize
            image = self.resize_image(image)
            
            # Step 3: Lung segmentation (optional)
            if self.lung_segmentation:
                image = self.segment_lungs(image)
            
            # Step 4: CLAHE enhancement
            if self.apply_clahe:
                image = self.apply_clahe_enhancement(image)
            
            # Step 5: Normalize
            image = self.normalize_image(image)
            
            # Add metadata
            metadata['preprocessed_size'] = self.target_size
            metadata['clahe_applied'] = self.apply_clahe
            metadata['normalized'] = self.normalize
            
            if return_metadata:
                return image, metadata
            else:
                return image
                
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def preprocess_batch(
        self,
        image_paths: list,
        return_metadata: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, list]]:
        """
        Preprocess a batch of images
        
        Args:
            image_paths: List of image file paths
            return_metadata: Whether to return metadata
            
        Returns:
            Batch of preprocessed images (N, H, W) or (images, metadata_list)
        """
        try:
            images = []
            metadata_list = []
            
            for image_path in image_paths:
                if return_metadata:
                    image, metadata = self.preprocess(image_path, return_metadata=True)
                    metadata_list.append(metadata)
                else:
                    image = self.preprocess(image_path, return_metadata=False)
                
                images.append(image)
            
            # Stack into batch
            images = np.stack(images, axis=0)
            
            if return_metadata:
                return images, metadata_list
            else:
                return images
                
        except Exception as e:
            raise MLServiceException(e, sys)


def main():
    """Test preprocessing pipeline"""
    try:
        print("Testing Preprocessing Pipeline")
        print("=" * 80)
        
        # Initialize pipeline
        pipeline = PreprocessingPipeline(
            target_size=(512, 512),
            apply_clahe=True,
            normalize=True,
            lung_segmentation=False
        )
        
        print("\nPipeline initialized successfully!")
        print(f"  Target size: {pipeline.target_size}")
        print(f"  CLAHE: {pipeline.apply_clahe}")
        print(f"  Normalization: {pipeline.normalize}")
        
        # Test with a sample image if available
        sample_images = list(Path("data/images_001/images_001/images").glob("*.png"))[:3]
        
        if sample_images:
            print(f"\nTesting with {len(sample_images)} sample images...")
            
            for img_path in sample_images:
                print(f"\nProcessing: {img_path.name}")
                image, metadata = pipeline.preprocess(str(img_path), return_metadata=True)
                
                print(f"  Original size: {metadata['image_width']}x{metadata['image_height']}")
                print(f"  Preprocessed shape: {image.shape}")
                print(f"  Value range: [{image.min():.3f}, {image.max():.3f}]")
                print(f"  Mean: {image.mean():.3f}, Std: {image.std():.3f}")
        
        print("\n" + "=" * 80)
        print("Preprocessing pipeline test successful!")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

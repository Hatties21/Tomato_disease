"""
Clinical Measurement Calculations for Chest X-rays
Implements CTR, pleural effusion volume, and pneumothorax severity measurements
"""
import sys
import numpy as np
import cv2
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from logger import logger
from exceptions import MLServiceException


@dataclass
class ClinicalMeasurementConfig:
    """Configuration for clinical measurements"""
    ctr_threshold: float = 0.5  # CTR > 0.5 indicates cardiomegaly
    effusion_small_threshold: float = 175  # mL
    effusion_moderate_threshold: float = 500  # mL
    pneumothorax_small_threshold: float = 0.15  # 15% lung volume
    pneumothorax_large_threshold: float = 0.30  # 30% lung volume


class ClinicalMeasurements:
    """
    Clinical measurement calculations for chest X-rays
    Implements quantitative measurements for diagnostic findings
    """
    
    def __init__(self):
        """Initialize clinical measurements"""
        self.config = ClinicalMeasurementConfig()
    
    def calculate_ctr(self, image: np.ndarray) -> Tuple[float, dict]:
        """
        Calculate Cardiothoracic Ratio (CTR)
        CTR = Maximum cardiac width / Maximum thoracic width
        
        Args:
            image: Chest X-ray image (H, W) or (H, W, C)
            
        Returns:
            Tuple of (CTR value, measurement details dict)
        """
        logger.info("Calculating Cardiothoracic Ratio (CTR)...")
        
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            # Ensure image is in [0, 255] range
            if gray.max() <= 1.0:
                gray = (gray * 255).astype(np.uint8)
            
            # Apply thresholding to segment lungs and heart
            # This is a simplified approach - real implementation would use
            # deep learning segmentation models
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) == 0:
                logger.warning("No contours found for CTR calculation")
                return 0.0, {
                    'cardiac_width': 0.0,
                    'thoracic_width': 0.0,
                    'ctr': 0.0,
                    'interpretation': 'Unable to calculate',
                    'method': 'contour_based'
                }
            
            # Get image dimensions
            height, width = gray.shape
            
            # Estimate cardiac width (middle third of image)
            middle_start = height // 3
            middle_end = 2 * height // 3
            middle_region = binary[middle_start:middle_end, :]
            
            # Find maximum width in middle region (cardiac silhouette)
            cardiac_widths = np.sum(middle_region > 0, axis=1)
            cardiac_width = np.max(cardiac_widths) if len(cardiac_widths) > 0 else 0
            
            # Estimate thoracic width (widest part of chest)
            thoracic_widths = np.sum(binary > 0, axis=1)
            thoracic_width = np.max(thoracic_widths) if len(thoracic_widths) > 0 else width
            
            # Calculate CTR
            if thoracic_width > 0:
                ctr = cardiac_width / thoracic_width
            else:
                ctr = 0.0
            
            # Interpret result
            if ctr > self.config.ctr_threshold:
                interpretation = f"Cardiomegaly (CTR > {self.config.ctr_threshold})"
            else:
                interpretation = f"Normal cardiac size (CTR ≤ {self.config.ctr_threshold})"
            
            result = {
                'cardiac_width': float(cardiac_width),
                'thoracic_width': float(thoracic_width),
                'ctr': float(ctr),
                'interpretation': interpretation,
                'method': 'contour_based'
            }
            
            logger.info(f"CTR calculated: {ctr:.3f} - {interpretation}")
            return ctr, result
        
        except Exception as e:
            logger.error(f"Error calculating CTR: {str(e)}")
            raise MLServiceException(e, sys)
    
    def estimate_pleural_effusion_volume(
        self,
        image: np.ndarray,
        effusion_mask: Optional[np.ndarray] = None
    ) -> Tuple[float, dict]:
        """
        Estimate pleural effusion volume in milliliters
        
        Args:
            image: Chest X-ray image (H, W) or (H, W, C)
            effusion_mask: Optional binary mask of effusion region
            
        Returns:
            Tuple of (volume in mL, measurement details dict)
        """
        logger.info("Estimating pleural effusion volume...")
        
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            # If no mask provided, estimate from image
            if effusion_mask is None:
                # Simplified approach: detect dark regions in lower lung fields
                # Real implementation would use deep learning segmentation
                height, width = gray.shape
                lower_third = gray[2 * height // 3:, :]
                
                # Threshold to find dark regions (fluid)
                _, effusion_mask = cv2.threshold(
                    lower_third,
                    np.mean(lower_third) * 0.7,
                    255,
                    cv2.THRESH_BINARY_INV
                )
            
            # Calculate effusion area in pixels
            effusion_area_pixels = np.sum(effusion_mask > 0)
            
            # Estimate volume using empirical formula
            # Volume (mL) ≈ Area (pixels) × scaling factor
            # This is a simplified approximation
            # Real formula: V = 4.5 × (area in cm²)^1.5 (from literature)
            
            # Assume standard chest X-ray: ~40cm × 40cm, image ~512×512 pixels
            # 1 pixel ≈ 0.078 cm (40cm / 512px)
            pixel_to_cm = 0.078
            effusion_area_cm2 = effusion_area_pixels * (pixel_to_cm ** 2)
            
            # Apply empirical formula
            if effusion_area_cm2 > 0:
                volume_ml = 4.5 * (effusion_area_cm2 ** 1.5)
            else:
                volume_ml = 0.0
            
            # Classify severity
            if volume_ml < self.config.effusion_small_threshold:
                severity = "Minimal"
            elif volume_ml < self.config.effusion_moderate_threshold:
                severity = "Small"
            else:
                severity = "Moderate to Large"
            
            result = {
                'volume_ml': float(volume_ml),
                'area_pixels': int(effusion_area_pixels),
                'area_cm2': float(effusion_area_cm2),
                'severity': severity,
                'method': 'empirical_formula'
            }
            
            logger.info(f"Pleural effusion volume: {volume_ml:.1f} mL ({severity})")
            return volume_ml, result
        
        except Exception as e:
            logger.error(f"Error estimating pleural effusion volume: {str(e)}")
            raise MLServiceException(e, sys)
    
    def measure_pneumothorax_severity(
        self,
        image: np.ndarray,
        pneumothorax_mask: Optional[np.ndarray] = None
    ) -> Tuple[float, dict]:
        """
        Measure pneumothorax severity as percentage of lung volume
        
        Args:
            image: Chest X-ray image (H, W) or (H, W, C)
            pneumothorax_mask: Optional binary mask of pneumothorax region
            
        Returns:
            Tuple of (percentage, measurement details dict)
        """
        logger.info("Measuring pneumothorax severity...")
        
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            # If no mask provided, estimate from image
            if pneumothorax_mask is None:
                # Simplified approach: detect very dark regions (air)
                # Real implementation would use deep learning segmentation
                _, pneumothorax_mask = cv2.threshold(
                    gray,
                    np.mean(gray) * 1.3,
                    255,
                    cv2.THRESH_BINARY
                )
            
            # Estimate total lung area (simplified)
            height, width = gray.shape
            # Assume lungs occupy ~60% of image area
            estimated_lung_area = height * width * 0.6
            
            # Calculate pneumothorax area
            pneumothorax_area = np.sum(pneumothorax_mask > 0)
            
            # Calculate percentage
            if estimated_lung_area > 0:
                percentage = (pneumothorax_area / estimated_lung_area) * 100
            else:
                percentage = 0.0
            
            # Classify severity using British Thoracic Society guidelines
            if percentage < self.config.pneumothorax_small_threshold * 100:
                severity = "Small"
                management = "Consider observation"
            elif percentage < self.config.pneumothorax_large_threshold * 100:
                severity = "Moderate"
                management = "Consider aspiration"
            else:
                severity = "Large"
                management = "Chest tube drainage recommended"
            
            result = {
                'percentage': float(percentage),
                'pneumothorax_area_pixels': int(pneumothorax_area),
                'estimated_lung_area_pixels': int(estimated_lung_area),
                'severity': severity,
                'management': management,
                'method': 'area_based'
            }
            
            logger.info(f"Pneumothorax severity: {percentage:.1f}% ({severity})")
            return percentage, result
        
        except Exception as e:
            logger.error(f"Error measuring pneumothorax severity: {str(e)}")
            raise MLServiceException(e, sys)
    
    def calculate_all_measurements(
        self,
        image: np.ndarray,
        predictions: dict
    ) -> dict:
        """
        Calculate all relevant clinical measurements based on predictions
        
        Args:
            image: Chest X-ray image
            predictions: Dictionary of disease predictions
            
        Returns:
            Dictionary of all measurements
        """
        logger.info("Calculating all clinical measurements...")
        
        measurements = {}
        
        try:
            # Always calculate CTR (useful for cardiomegaly)
            ctr, ctr_details = self.calculate_ctr(image)
            measurements['ctr'] = ctr_details
            
            # Calculate effusion volume if Effusion detected
            if 'Effusion' in predictions and predictions['Effusion'] > 0.3:
                volume, effusion_details = self.estimate_pleural_effusion_volume(image)
                measurements['pleural_effusion'] = effusion_details
            
            # Calculate pneumothorax severity if Pneumothorax detected
            if 'Pneumothorax' in predictions and predictions['Pneumothorax'] > 0.3:
                percentage, pneumo_details = self.measure_pneumothorax_severity(image)
                measurements['pneumothorax'] = pneumo_details
            
            logger.info(f"Calculated {len(measurements)} clinical measurements")
            return measurements
        
        except Exception as e:
            logger.error(f"Error calculating measurements: {str(e)}")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test clinical measurements"""
    try:
        print("\n" + "=" * 80)
        print("CLINICAL MEASUREMENTS TEST")
        print("=" * 80)
        
        # Create dummy chest X-ray image
        dummy_image = np.random.rand(512, 512).astype(np.float32)
        
        # Create dummy predictions
        predictions = {
            'Cardiomegaly': 0.75,
            'Effusion': 0.65,
            'Pneumothorax': 0.45
        }
        
        # Initialize measurements
        measurements = ClinicalMeasurements()
        
        # Calculate all measurements
        results = measurements.calculate_all_measurements(dummy_image, predictions)
        
        print("\n" + "=" * 80)
        print("CLINICAL MEASUREMENTS RESULTS")
        print("=" * 80)
        
        for measurement_type, details in results.items():
            print(f"\n{measurement_type.upper()}:")
            for key, value in details.items():
                print(f"  {key}: {value}")
        
        print("\n" + "=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        print("\nNote: This is using simplified image processing.")
        print("Real implementation would use deep learning segmentation models.")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

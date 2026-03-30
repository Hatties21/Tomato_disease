"""
Area Calculator Component

This module implements area calculation for segmentation masks.
Calculates disease area in pixels, square centimeters, and percentage of lung area.

Key Features:
- Pixel count calculation
- Square centimeter conversion using pixel spacing
- Percentage of lung area calculation
- Multi-region area calculation
- Support for different pixel spacing values
"""

import os
import sys
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.segmentation_models import SegmentationMask


# ============================================================================
# Area_Calculator Class
# ============================================================================

class Area_Calculator:
    """
    Calculate disease area from segmentation masks
    
    Supports multiple units: pixels, square centimeters, percentage of lung area.
    Uses pixel spacing metadata from DICOM for accurate physical measurements.
    """
    
    def __init__(
        self,
        pixel_spacing_mm: Tuple[float, float] = (0.143, 0.143),
        default_lung_area_cm2: float = 1500.0
    ):
        """
        Initialize area calculator
        
        Args:
            pixel_spacing_mm: Pixel spacing in mm (row_spacing, col_spacing)
                            Default: 0.143mm (typical for chest X-ray at 512x512)
            default_lung_area_cm2: Default total lung area in cm² for percentage calculation
                                  Default: 1500 cm² (typical adult lung area)
        """
        self.pixel_spacing_mm = pixel_spacing_mm
        self.default_lung_area_cm2 = default_lung_area_cm2
        
        # Calculate pixel area in mm²
        self.pixel_area_mm2 = pixel_spacing_mm[0] * pixel_spacing_mm[1]
        
        # Convert to cm²
        self.pixel_area_cm2 = self.pixel_area_mm2 / 100.0  # 1 cm² = 100 mm²
        
        logging.info(f"Area_Calculator initialized:")
        logging.info(f"  Pixel spacing: {pixel_spacing_mm[0]:.3f} x {pixel_spacing_mm[1]:.3f} mm")
        logging.info(f"  Pixel area: {self.pixel_area_mm2:.6f} mm² ({self.pixel_area_cm2:.6f} cm²)")
        logging.info(f"  Default lung area: {default_lung_area_cm2:.1f} cm²")
    
    def calculate_area_pixels(self, mask: np.ndarray) -> int:
        """
        Calculate area in pixels
        
        Args:
            mask: Binary mask (H, W) with 0/1 values
            
        Returns:
            Area in pixels (number of non-zero pixels)
        """
        if mask is None or mask.size == 0:
            return 0
        
        # Count non-zero pixels
        area_pixels = int(np.sum(mask > 0))
        
        return area_pixels
    
    def calculate_area_cm2(
        self,
        mask: np.ndarray,
        pixel_spacing_mm: Optional[Tuple[float, float]] = None
    ) -> float:
        """
        Calculate area in square centimeters
        
        Args:
            mask: Binary mask (H, W) with 0/1 values
            pixel_spacing_mm: Override pixel spacing for this calculation
                            If None, uses default from __init__
            
        Returns:
            Area in square centimeters
        """
        if mask is None or mask.size == 0:
            return 0.0
        
        # Get pixel count
        area_pixels = self.calculate_area_pixels(mask)
        
        # Use provided pixel spacing or default
        if pixel_spacing_mm is not None:
            pixel_area_mm2 = pixel_spacing_mm[0] * pixel_spacing_mm[1]
            pixel_area_cm2 = pixel_area_mm2 / 100.0
        else:
            pixel_area_cm2 = self.pixel_area_cm2
        
        # Convert to cm²
        area_cm2 = area_pixels * pixel_area_cm2
        
        return float(area_cm2)
    
    def calculate_percentage(
        self,
        mask: np.ndarray,
        total_lung_area_cm2: Optional[float] = None,
        pixel_spacing_mm: Optional[Tuple[float, float]] = None
    ) -> float:
        """
        Calculate percentage of lung area
        
        Args:
            mask: Binary mask (H, W) with 0/1 values
            total_lung_area_cm2: Total lung area in cm²
                               If None, uses default from __init__
            pixel_spacing_mm: Override pixel spacing for this calculation
                            If None, uses default from __init__
            
        Returns:
            Percentage of lung area (0.0 to 100.0)
        """
        if mask is None or mask.size == 0:
            return 0.0
        
        # Calculate disease area in cm²
        disease_area_cm2 = self.calculate_area_cm2(mask, pixel_spacing_mm)
        
        # Use provided lung area or default
        lung_area = total_lung_area_cm2 if total_lung_area_cm2 is not None else self.default_lung_area_cm2
        
        # Calculate percentage
        if lung_area <= 0:
            return 0.0
        
        percentage = (disease_area_cm2 / lung_area) * 100.0
        
        # Clamp to [0, 100]
        percentage = max(0.0, min(100.0, percentage))
        
        return float(percentage)
    
    def calculate_multi_region_areas(
        self,
        masks: List[SegmentationMask],
        total_lung_area_cm2: Optional[float] = None,
        pixel_spacing_mm: Optional[Tuple[float, float]] = None
    ) -> Dict[str, any]:
        """
        Calculate areas for multiple disease regions
        
        Args:
            masks: List of SegmentationMask objects
            total_lung_area_cm2: Total lung area in cm²
            pixel_spacing_mm: Override pixel spacing
            
        Returns:
            Dictionary with area statistics:
            {
                'individual_areas': List of dicts with per-mask areas,
                'total_area_pixels': Total affected area in pixels,
                'total_area_cm2': Total affected area in cm²,
                'total_percentage': Total percentage of lung area,
                'disease_breakdown': Dict mapping disease_name -> area stats
            }
        """
        if not masks:
            return {
                'individual_areas': [],
                'total_area_pixels': 0,
                'total_area_cm2': 0.0,
                'total_percentage': 0.0,
                'disease_breakdown': {}
            }
        
        # Calculate individual areas
        individual_areas = []
        total_pixels = 0
        disease_breakdown = {}
        
        for mask in masks:
            # Calculate areas
            area_pixels = self.calculate_area_pixels(mask.mask)
            area_cm2 = self.calculate_area_cm2(mask.mask, pixel_spacing_mm)
            percentage = self.calculate_percentage(mask.mask, total_lung_area_cm2, pixel_spacing_mm)
            
            # Update mask object
            mask.area_pixels = area_pixels
            mask.area_percentage = percentage
            
            # Store individual area info
            area_info = {
                'disease_name': mask.disease_name,
                'area_pixels': area_pixels,
                'area_cm2': area_cm2,
                'percentage': percentage,
                'bbox': mask.bbox,
                'confidence': mask.confidence
            }
            individual_areas.append(area_info)
            
            # Accumulate total
            total_pixels += area_pixels
            
            # Update disease breakdown
            if mask.disease_name not in disease_breakdown:
                disease_breakdown[mask.disease_name] = {
                    'count': 0,
                    'total_pixels': 0,
                    'total_cm2': 0.0,
                    'total_percentage': 0.0
                }
            
            disease_breakdown[mask.disease_name]['count'] += 1
            disease_breakdown[mask.disease_name]['total_pixels'] += area_pixels
            disease_breakdown[mask.disease_name]['total_cm2'] += area_cm2
            disease_breakdown[mask.disease_name]['total_percentage'] += percentage
        
        # Calculate total area in cm²
        total_cm2 = total_pixels * self.pixel_area_cm2
        
        # Calculate total percentage
        lung_area = total_lung_area_cm2 if total_lung_area_cm2 is not None else self.default_lung_area_cm2
        total_percentage = (total_cm2 / lung_area) * 100.0 if lung_area > 0 else 0.0
        total_percentage = max(0.0, min(100.0, total_percentage))
        
        return {
            'individual_areas': individual_areas,
            'total_area_pixels': total_pixels,
            'total_area_cm2': float(total_cm2),
            'total_percentage': float(total_percentage),
            'disease_breakdown': disease_breakdown,
            'num_regions': len(masks)
        }
    
    def update_mask_areas(
        self,
        mask: SegmentationMask,
        total_lung_area_cm2: Optional[float] = None,
        pixel_spacing_mm: Optional[Tuple[float, float]] = None
    ) -> SegmentationMask:
        """
        Update SegmentationMask with calculated areas
        
        Args:
            mask: SegmentationMask object to update
            total_lung_area_cm2: Total lung area in cm²
            pixel_spacing_mm: Override pixel spacing
            
        Returns:
            Updated SegmentationMask object (same object, modified in place)
        """
        # Calculate areas
        mask.area_pixels = self.calculate_area_pixels(mask.mask)
        mask.area_percentage = self.calculate_percentage(
            mask.mask,
            total_lung_area_cm2,
            pixel_spacing_mm
        )
        
        return mask
    
    def get_calculator_info(self) -> Dict:
        """
        Get calculator configuration
        
        Returns:
            Dictionary with calculator settings
        """
        return {
            'pixel_spacing_mm': self.pixel_spacing_mm,
            'pixel_area_mm2': self.pixel_area_mm2,
            'pixel_area_cm2': self.pixel_area_cm2,
            'default_lung_area_cm2': self.default_lung_area_cm2
        }


def main():
    """Test Area_Calculator"""
    try:
        print("Testing Area_Calculator")
        print("=" * 80)
        
        # Initialize calculator
        calculator = Area_Calculator(
            pixel_spacing_mm=(0.143, 0.143),
            default_lung_area_cm2=1500.0
        )
        
        print("\n✓ Calculator initialized successfully!")
        
        # Get calculator info
        info = calculator.get_calculator_info()
        print("\nCalculator Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # ========================================================================
        # Test 1: Calculate area in pixels
        # ========================================================================
        print("\n1. Testing calculate_area_pixels()...")
        print("-" * 80)
        
        # Create test mask (100x100 square)
        test_mask = np.zeros((512, 512), dtype=np.uint8)
        test_mask[100:200, 100:200] = 1
        
        area_pixels = calculator.calculate_area_pixels(test_mask)
        print(f"  Test mask (100x100 square)")
        print(f"  Area in pixels: {area_pixels}")
        print(f"  Expected: 10000")
        print(f"  ✓ Match: {area_pixels == 10000}")
        
        # ========================================================================
        # Test 2: Calculate area in cm²
        # ========================================================================
        print("\n2. Testing calculate_area_cm2()...")
        print("-" * 80)
        
        area_cm2 = calculator.calculate_area_cm2(test_mask)
        print(f"  Area in cm²: {area_cm2:.4f}")
        print(f"  Calculation: {area_pixels} pixels × {calculator.pixel_area_cm2:.6f} cm²/pixel")
        
        # Test with custom pixel spacing
        custom_spacing = (0.2, 0.2)  # 0.2mm spacing
        area_cm2_custom = calculator.calculate_area_cm2(test_mask, custom_spacing)
        print(f"  Area with custom spacing (0.2mm): {area_cm2_custom:.4f} cm²")
        
        # ========================================================================
        # Test 3: Calculate percentage
        # ========================================================================
        print("\n3. Testing calculate_percentage()...")
        print("-" * 80)
        
        percentage = calculator.calculate_percentage(test_mask)
        print(f"  Percentage of lung area: {percentage:.2f}%")
        print(f"  Calculation: ({area_cm2:.4f} / {calculator.default_lung_area_cm2}) × 100")
        
        # Test with custom lung area
        custom_lung_area = 1000.0
        percentage_custom = calculator.calculate_percentage(test_mask, custom_lung_area)
        print(f"  Percentage with custom lung area (1000 cm²): {percentage_custom:.2f}%")
        
        # ========================================================================
        # Test 4: Calculate multi-region areas
        # ========================================================================
        print("\n4. Testing calculate_multi_region_areas()...")
        print("-" * 80)
        
        # Create multiple masks
        from components.segmentation_models import SegmentationMask
        
        mask1 = SegmentationMask(
            mask=test_mask,
            confidence=0.85,
            bbox=(100, 100, 200, 200),
            disease_name="Pneumonia"
        )
        
        # Create second mask
        test_mask2 = np.zeros((512, 512), dtype=np.uint8)
        test_mask2[250:350, 250:350] = 1
        
        mask2 = SegmentationMask(
            mask=test_mask2,
            confidence=0.75,
            bbox=(250, 250, 350, 350),
            disease_name="Infiltration"
        )
        
        # Create third mask (same disease as mask1)
        test_mask3 = np.zeros((512, 512), dtype=np.uint8)
        test_mask3[400:450, 400:450] = 1
        
        mask3 = SegmentationMask(
            mask=test_mask3,
            confidence=0.80,
            bbox=(400, 400, 450, 450),
            disease_name="Pneumonia"
        )
        
        masks = [mask1, mask2, mask3]
        
        multi_result = calculator.calculate_multi_region_areas(masks)
        
        print(f"  Number of regions: {multi_result['num_regions']}")
        print(f"  Total area (pixels): {multi_result['total_area_pixels']}")
        print(f"  Total area (cm²): {multi_result['total_area_cm2']:.4f}")
        print(f"  Total percentage: {multi_result['total_percentage']:.2f}%")
        
        print("\n  Individual areas:")
        for i, area_info in enumerate(multi_result['individual_areas'], 1):
            print(f"    Region {i}: {area_info['disease_name']}")
            print(f"      Pixels: {area_info['area_pixels']}")
            print(f"      cm²: {area_info['area_cm2']:.4f}")
            print(f"      Percentage: {area_info['percentage']:.2f}%")
        
        print("\n  Disease breakdown:")
        for disease, stats in multi_result['disease_breakdown'].items():
            print(f"    {disease}:")
            print(f"      Count: {stats['count']} regions")
            print(f"      Total pixels: {stats['total_pixels']}")
            print(f"      Total cm²: {stats['total_cm2']:.4f}")
            print(f"      Total percentage: {stats['total_percentage']:.2f}%")
        
        # ========================================================================
        # Test 5: Update mask areas
        # ========================================================================
        print("\n5. Testing update_mask_areas()...")
        print("-" * 80)
        
        test_mask_obj = SegmentationMask(
            mask=test_mask,
            confidence=0.90,
            bbox=(100, 100, 200, 200),
            disease_name="Nodule"
        )
        
        print(f"  Before update: area_pixels={test_mask_obj.area_pixels}, area_percentage={test_mask_obj.area_percentage}")
        
        calculator.update_mask_areas(test_mask_obj)
        
        print(f"  After update: area_pixels={test_mask_obj.area_pixels}, area_percentage={test_mask_obj.area_percentage:.2f}%")
        
        # ========================================================================
        # Test 6: Edge cases
        # ========================================================================
        print("\n6. Testing edge cases...")
        print("-" * 80)
        
        # Empty mask
        empty_mask = np.zeros((512, 512), dtype=np.uint8)
        empty_pixels = calculator.calculate_area_pixels(empty_mask)
        empty_percentage = calculator.calculate_percentage(empty_mask)
        print(f"  Empty mask: {empty_pixels} pixels, {empty_percentage:.2f}%")
        
        # Full mask
        full_mask = np.ones((512, 512), dtype=np.uint8)
        full_pixels = calculator.calculate_area_pixels(full_mask)
        full_percentage = calculator.calculate_percentage(full_mask)
        print(f"  Full mask: {full_pixels} pixels, {full_percentage:.2f}%")
        
        # None mask
        none_pixels = calculator.calculate_area_pixels(None)
        none_percentage = calculator.calculate_percentage(None)
        print(f"  None mask: {none_pixels} pixels, {none_percentage:.2f}%")
        
        print("\n" + "=" * 80)
        print("✓ Area_Calculator test successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

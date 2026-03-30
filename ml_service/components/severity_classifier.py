"""
Severity Classifier Component

This module implements severity classification for segmentation masks.
Classifies disease severity based on affected lung area percentage.

Key Features:
- Configurable severity thresholds
- Disease-specific thresholds (Pneumothorax, Pleural Effusion)
- Numeric severity scores (0-100)
- Batch classification support
- Five severity levels: minimal, mild, moderate, severe, critical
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
# Severity_Classifier Class
# ============================================================================

class Severity_Classifier:
    """
    Classify disease severity based on affected lung area
    
    Uses configurable thresholds to classify severity into five levels:
    - minimal: 0-10% (default)
    - mild: 10-25%
    - moderate: 25-50%
    - severe: 50-75%
    - critical: >75%
    
    Supports disease-specific thresholds for conditions like Pneumothorax.
    """
    
    def __init__(
        self,
        default_thresholds: Optional[Dict[str, Tuple[float, float]]] = None,
        disease_specific_thresholds: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None
    ):
        """
        Initialize severity classifier
        
        Args:
            default_thresholds: Default severity thresholds
                              Dict mapping severity_level -> (min%, max%)
                              Example: {'minimal': (0, 10), 'mild': (10, 25), ...}
            disease_specific_thresholds: Disease-specific thresholds
                                        Dict mapping disease_name -> thresholds dict
                                        Example: {'Pneumothorax': {'minimal': (0, 5), ...}}
        """
        # Default severity thresholds
        if default_thresholds is None:
            self.default_thresholds = {
                'minimal': (0.0, 10.0),
                'mild': (10.0, 25.0),
                'moderate': (25.0, 50.0),
                'severe': (50.0, 75.0),
                'critical': (75.0, 100.0)
            }
        else:
            self.default_thresholds = default_thresholds
        
        # Disease-specific thresholds
        if disease_specific_thresholds is None:
            self.disease_specific_thresholds = {
                'Pneumothorax': {
                    'minimal': (0.0, 5.0),
                    'mild': (5.0, 15.0),
                    'moderate': (15.0, 30.0),
                    'severe': (30.0, 50.0),
                    'critical': (50.0, 100.0)
                },
                'Pleural Effusion': {
                    'minimal': (0.0, 10.0),
                    'mild': (10.0, 25.0),
                    'moderate': (25.0, 50.0),
                    'severe': (50.0, 75.0),
                    'critical': (75.0, 100.0)
                }
            }
        else:
            self.disease_specific_thresholds = disease_specific_thresholds
        
        # Severity order for comparison
        self.severity_order = ['minimal', 'mild', 'moderate', 'severe', 'critical']
        
        logging.info(f"Severity_Classifier initialized:")
        logging.info(f"  Default thresholds: {len(self.default_thresholds)} levels")
        logging.info(f"  Disease-specific thresholds: {len(self.disease_specific_thresholds)} diseases")
    
    def _get_thresholds(self, disease_name: str) -> Dict[str, Tuple[float, float]]:
        """
        Get thresholds for a specific disease
        
        Args:
            disease_name: Name of disease
            
        Returns:
            Thresholds dict for the disease
        """
        # Check if disease has specific thresholds
        if disease_name in self.disease_specific_thresholds:
            return self.disease_specific_thresholds[disease_name]
        
        # Use default thresholds
        return self.default_thresholds
    
    def classify_severity(
        self,
        mask: SegmentationMask,
        area_percentage: Optional[float] = None
    ) -> str:
        """
        Classify severity for a single mask
        
        Args:
            mask: SegmentationMask object
            area_percentage: Override area percentage (if None, uses mask.area_percentage)
            
        Returns:
            Severity level: 'minimal', 'mild', 'moderate', 'severe', 'critical', or 'unknown'
        """
        # Get area percentage
        if area_percentage is not None:
            percentage = area_percentage
        else:
            percentage = mask.area_percentage
        
        # Get thresholds for this disease
        thresholds = self._get_thresholds(mask.disease_name)
        
        # Classify based on thresholds
        for severity_level in self.severity_order:
            if severity_level in thresholds:
                min_threshold, max_threshold = thresholds[severity_level]
                
                # Check if percentage falls in this range
                if min_threshold <= percentage < max_threshold:
                    return severity_level
                
                # Handle edge case: exactly at max threshold of last level
                if severity_level == 'critical' and percentage >= min_threshold:
                    return 'critical'
        
        # Unknown if no match
        return 'unknown'
    
    def get_severity_score(
        self,
        mask: SegmentationMask,
        area_percentage: Optional[float] = None
    ) -> float:
        """
        Get numeric severity score (0-100)
        
        Maps area percentage to a severity score:
        - 0-10%: score 0-20
        - 10-25%: score 20-40
        - 25-50%: score 40-60
        - 50-75%: score 60-80
        - 75-100%: score 80-100
        
        Args:
            mask: SegmentationMask object
            area_percentage: Override area percentage
            
        Returns:
            Severity score (0.0 to 100.0)
        """
        # Get area percentage
        if area_percentage is not None:
            percentage = area_percentage
        else:
            percentage = mask.area_percentage
        
        # Clamp to [0, 100]
        percentage = max(0.0, min(100.0, percentage))
        
        # Get thresholds for this disease
        thresholds = self._get_thresholds(mask.disease_name)
        
        # Map percentage to score based on severity level
        severity_level = self.classify_severity(mask, percentage)
        
        if severity_level == 'minimal':
            # 0-10% -> score 0-20
            min_pct, max_pct = thresholds.get('minimal', (0, 10))
            score = (percentage - min_pct) / (max_pct - min_pct) * 20.0 if max_pct > min_pct else 0.0
        elif severity_level == 'mild':
            # 10-25% -> score 20-40
            min_pct, max_pct = thresholds.get('mild', (10, 25))
            score = 20.0 + (percentage - min_pct) / (max_pct - min_pct) * 20.0 if max_pct > min_pct else 20.0
        elif severity_level == 'moderate':
            # 25-50% -> score 40-60
            min_pct, max_pct = thresholds.get('moderate', (25, 50))
            score = 40.0 + (percentage - min_pct) / (max_pct - min_pct) * 20.0 if max_pct > min_pct else 40.0
        elif severity_level == 'severe':
            # 50-75% -> score 60-80
            min_pct, max_pct = thresholds.get('severe', (50, 75))
            score = 60.0 + (percentage - min_pct) / (max_pct - min_pct) * 20.0 if max_pct > min_pct else 60.0
        elif severity_level == 'critical':
            # 75-100% -> score 80-100
            min_pct, max_pct = thresholds.get('critical', (75, 100))
            score = 80.0 + (percentage - min_pct) / (max_pct - min_pct) * 20.0 if max_pct > min_pct else 80.0
        else:
            # Unknown
            score = 0.0
        
        # Clamp to [0, 100]
        score = max(0.0, min(100.0, score))
        
        return float(score)
    
    def classify_batch(
        self,
        masks: List[SegmentationMask]
    ) -> Dict[str, any]:
        """
        Classify severity for multiple masks
        
        Args:
            masks: List of SegmentationMask objects
            
        Returns:
            Dictionary with classification results:
            {
                'classifications': List of dicts with per-mask results,
                'severity_distribution': Dict mapping severity_level -> count,
                'average_severity_score': Average severity score,
                'max_severity_level': Highest severity level found,
                'critical_count': Number of critical cases
            }
        """
        if not masks:
            return {
                'classifications': [],
                'severity_distribution': {},
                'average_severity_score': 0.0,
                'max_severity_level': 'unknown',
                'critical_count': 0,
                'num_masks': 0
            }
        
        # Classify each mask
        classifications = []
        severity_distribution = {level: 0 for level in self.severity_order}
        severity_scores = []
        
        for mask in masks:
            # Classify severity
            severity_level = self.classify_severity(mask)
            severity_score = self.get_severity_score(mask)
            
            # Update mask object
            mask.severity_level = severity_level
            
            # Store classification result
            classification = {
                'disease_name': mask.disease_name,
                'area_percentage': mask.area_percentage,
                'severity_level': severity_level,
                'severity_score': severity_score,
                'bbox': mask.bbox,
                'confidence': mask.confidence
            }
            classifications.append(classification)
            
            # Update distribution
            if severity_level in severity_distribution:
                severity_distribution[severity_level] += 1
            
            # Collect scores
            severity_scores.append(severity_score)
        
        # Calculate statistics
        average_score = np.mean(severity_scores) if severity_scores else 0.0
        
        # Find max severity level
        max_severity_level = 'unknown'
        for level in reversed(self.severity_order):
            if severity_distribution.get(level, 0) > 0:
                max_severity_level = level
                break
        
        # Count critical cases
        critical_count = severity_distribution.get('critical', 0)
        
        return {
            'classifications': classifications,
            'severity_distribution': severity_distribution,
            'average_severity_score': float(average_score),
            'max_severity_level': max_severity_level,
            'critical_count': critical_count,
            'num_masks': len(masks)
        }
    
    def get_classifier_info(self) -> Dict:
        """
        Get classifier configuration
        
        Returns:
            Dictionary with classifier settings
        """
        return {
            'default_thresholds': self.default_thresholds,
            'disease_specific_thresholds': self.disease_specific_thresholds,
            'severity_order': self.severity_order,
            'num_severity_levels': len(self.severity_order)
        }


def main():
    """Test Severity_Classifier"""
    try:
        print("Testing Severity_Classifier")
        print("=" * 80)
        
        # Initialize classifier
        classifier = Severity_Classifier()
        
        print("\n✓ Classifier initialized successfully!")
        
        # Get classifier info
        info = classifier.get_classifier_info()
        print("\nClassifier Info:")
        print(f"  Severity levels: {info['num_severity_levels']}")
        print(f"  Severity order: {info['severity_order']}")
        print(f"  Default thresholds:")
        for level, (min_pct, max_pct) in info['default_thresholds'].items():
            print(f"    {level}: {min_pct:.1f}% - {max_pct:.1f}%")
        
        print(f"\n  Disease-specific thresholds:")
        for disease, thresholds in info['disease_specific_thresholds'].items():
            print(f"    {disease}:")
            for level, (min_pct, max_pct) in thresholds.items():
                print(f"      {level}: {min_pct:.1f}% - {max_pct:.1f}%")
        
        # ========================================================================
        # Test 1: Classify severity for different area percentages
        # ========================================================================
        print("\n1. Testing classify_severity()...")
        print("-" * 80)
        
        from components.segmentation_models import SegmentationMask
        
        test_cases = [
            ("Pneumonia", 5.0, "minimal"),
            ("Pneumonia", 15.0, "mild"),
            ("Pneumonia", 35.0, "moderate"),
            ("Pneumonia", 60.0, "severe"),
            ("Pneumonia", 85.0, "critical"),
            ("Pneumothorax", 3.0, "minimal"),  # Disease-specific threshold
            ("Pneumothorax", 10.0, "mild"),
            ("Pneumothorax", 20.0, "moderate"),
        ]
        
        for disease, area_pct, expected_level in test_cases:
            mask = SegmentationMask(
                mask=np.zeros((512, 512), dtype=np.uint8),
                confidence=0.85,
                bbox=(0, 0, 100, 100),
                disease_name=disease,
                area_percentage=area_pct
            )
            
            severity = classifier.classify_severity(mask)
            match = "✓" if severity == expected_level else "✗"
            print(f"  {match} {disease} @ {area_pct:.1f}%: {severity} (expected: {expected_level})")
        
        # ========================================================================
        # Test 2: Get severity scores
        # ========================================================================
        print("\n2. Testing get_severity_score()...")
        print("-" * 80)
        
        score_test_cases = [0.0, 5.0, 15.0, 35.0, 60.0, 85.0, 100.0]
        
        for area_pct in score_test_cases:
            mask = SegmentationMask(
                mask=np.zeros((512, 512), dtype=np.uint8),
                confidence=0.85,
                bbox=(0, 0, 100, 100),
                disease_name="Pneumonia",
                area_percentage=area_pct
            )
            
            severity = classifier.classify_severity(mask)
            score = classifier.get_severity_score(mask)
            print(f"  Area {area_pct:5.1f}% -> Severity: {severity:8s} -> Score: {score:5.1f}")
        
        # ========================================================================
        # Test 3: Severity score monotonicity
        # ========================================================================
        print("\n3. Testing severity score monotonicity...")
        print("-" * 80)
        
        prev_score = -1
        monotonic = True
        
        for area_pct in np.linspace(0, 100, 21):
            mask = SegmentationMask(
                mask=np.zeros((512, 512), dtype=np.uint8),
                confidence=0.85,
                bbox=(0, 0, 100, 100),
                disease_name="Pneumonia",
                area_percentage=area_pct
            )
            
            score = classifier.get_severity_score(mask)
            
            if score < prev_score:
                monotonic = False
                print(f"  ✗ Non-monotonic at {area_pct:.1f}%: score {score:.1f} < prev {prev_score:.1f}")
            
            prev_score = score
        
        if monotonic:
            print(f"  ✓ Severity scores are monotonically increasing")
        
        # ========================================================================
        # Test 4: Classify batch
        # ========================================================================
        print("\n4. Testing classify_batch()...")
        print("-" * 80)
        
        # Create multiple masks with different severities
        batch_masks = []
        
        test_data = [
            ("Pneumonia", 5.0),
            ("Pneumonia", 15.0),
            ("Infiltration", 35.0),
            ("Pneumothorax", 60.0),
            ("Pleural Effusion", 85.0),
            ("Mass", 90.0),
        ]
        
        for disease, area_pct in test_data:
            mask = SegmentationMask(
                mask=np.zeros((512, 512), dtype=np.uint8),
                confidence=0.85,
                bbox=(0, 0, 100, 100),
                disease_name=disease,
                area_percentage=area_pct
            )
            batch_masks.append(mask)
        
        batch_result = classifier.classify_batch(batch_masks)
        
        print(f"  Number of masks: {batch_result['num_masks']}")
        print(f"  Average severity score: {batch_result['average_severity_score']:.1f}")
        print(f"  Max severity level: {batch_result['max_severity_level']}")
        print(f"  Critical count: {batch_result['critical_count']}")
        
        print("\n  Severity distribution:")
        for level, count in batch_result['severity_distribution'].items():
            if count > 0:
                print(f"    {level}: {count}")
        
        print("\n  Individual classifications:")
        for i, classification in enumerate(batch_result['classifications'], 1):
            print(f"    {i}. {classification['disease_name']}: {classification['severity_level']} "
                  f"(area: {classification['area_percentage']:.1f}%, score: {classification['severity_score']:.1f})")
        
        # ========================================================================
        # Test 5: Edge cases
        # ========================================================================
        print("\n5. Testing edge cases...")
        print("-" * 80)
        
        # Zero area
        zero_mask = SegmentationMask(
            mask=np.zeros((512, 512), dtype=np.uint8),
            confidence=0.85,
            bbox=(0, 0, 100, 100),
            disease_name="Pneumonia",
            area_percentage=0.0
        )
        zero_severity = classifier.classify_severity(zero_mask)
        zero_score = classifier.get_severity_score(zero_mask)
        print(f"  Zero area: {zero_severity} (score: {zero_score:.1f})")
        
        # 100% area
        full_mask = SegmentationMask(
            mask=np.ones((512, 512), dtype=np.uint8),
            confidence=0.85,
            bbox=(0, 0, 512, 512),
            disease_name="Pneumonia",
            area_percentage=100.0
        )
        full_severity = classifier.classify_severity(full_mask)
        full_score = classifier.get_severity_score(full_mask)
        print(f"  Full area (100%): {full_severity} (score: {full_score:.1f})")
        
        # Empty batch
        empty_result = classifier.classify_batch([])
        num_masks = empty_result.get('num_masks', 0)
        avg_score = empty_result.get('average_severity_score', 0.0)
        print(f"  Empty batch: {num_masks} masks, avg score: {avg_score:.1f}")
        
        print("\n" + "=" * 80)
        print("✓ Severity_Classifier test successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

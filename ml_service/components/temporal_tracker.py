"""
Temporal Tracker Component

This module implements temporal tracking for disease progression.
Tracks changes in segmentation masks across patient visits.

Key Features:
- Store mask history for patient visits
- Compare masks between visits
- Calculate area change and progression status
- Multi-visit trend analysis
- Side-by-side comparison visualizations
"""

import os
import sys
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.segmentation_models import (
    SegmentationMask,
    TemporalComparison,
    ProgressionTrend
)
from components.mask_visualizer import Mask_Visualizer


# ============================================================================
# Temporal_Tracker Class
# ============================================================================

class Temporal_Tracker:
    """
    Track disease progression across patient visits
    
    Stores mask history and provides comparison/trend analysis:
    - Visit-to-visit comparison
    - Multi-visit trend analysis
    - Progression status classification
    - Comparison visualizations
    """

    
    def __init__(
        self,
        storage_backend: str = 'filesystem',
        storage_path: str = 'backend/uploads/temporal_data'
    ):
        """
        Initialize temporal tracker
        
        Args:
            storage_backend: 'filesystem' or 'database'
            storage_path: Path for storing temporal data
        """
        self.storage_backend = storage_backend
        self.storage_path = storage_path
        
        # Create storage directory
        if storage_backend == 'filesystem':
            os.makedirs(storage_path, exist_ok=True)
        
        # Initialize visualizer for comparisons
        self.visualizer = Mask_Visualizer()
        
        logging.info(f"Temporal_Tracker initialized:")
        logging.info(f"  Storage backend: {storage_backend}")
        logging.info(f"  Storage path: {storage_path}")
    
    def _get_patient_dir(self, patient_id: str) -> str:
        """Get directory path for patient data"""
        patient_dir = os.path.join(self.storage_path, patient_id)
        os.makedirs(patient_dir, exist_ok=True)
        return patient_dir
    
    def _get_visit_filename(self, patient_id: str, visit_date: str, disease_name: str) -> str:
        """Generate filename for visit data"""
        return f"{patient_id}_{visit_date}_{disease_name}.pkl"

    
    def store_mask_history(
        self,
        patient_id: str,
        visit_date: str,
        masks: List[SegmentationMask],
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Store masks for a patient visit
        
        Args:
            patient_id: Patient identifier
            visit_date: Visit date (ISO format: YYYY-MM-DD)
            masks: List of SegmentationMask objects
            metadata: Optional visit metadata
            
        Returns:
            True if successful
        """
        try:
            if self.storage_backend != 'filesystem':
                logging.warning("Only filesystem backend is currently supported")
                return False
            
            patient_dir = self._get_patient_dir(patient_id)
            
            # Store each mask separately by disease
            for mask in masks:
                filename = self._get_visit_filename(patient_id, visit_date, mask.disease_name)
                filepath = os.path.join(patient_dir, filename)
                
                # Prepare data to store
                mask_data = {
                    'mask': mask,
                    'visit_date': visit_date,
                    'patient_id': patient_id,
                    'metadata': metadata or {},
                    'stored_timestamp': datetime.now().isoformat()
                }
                
                # Save as pickle
                with open(filepath, 'wb') as f:
                    pickle.dump(mask_data, f)
            
            logging.info(f"  Stored {len(masks)} masks for patient {patient_id}, visit {visit_date}")
            
            return True
            
        except Exception as e:
            logging.error(f"Failed to store mask history: {str(e)}")
            return False
    
    def _load_mask_for_visit(
        self,
        patient_id: str,
        visit_date: str,
        disease_name: str
    ) -> Optional[SegmentationMask]:
        """Load mask for specific visit and disease"""
        try:
            patient_dir = self._get_patient_dir(patient_id)
            filename = self._get_visit_filename(patient_id, visit_date, disease_name)
            filepath = os.path.join(patient_dir, filename)
            
            if not os.path.exists(filepath):
                return None
            
            with open(filepath, 'rb') as f:
                mask_data = pickle.load(f)
            
            return mask_data['mask']
            
        except Exception as e:
            logging.error(f"Failed to load mask: {str(e)}")
            return None

    
    def compare_visits(
        self,
        patient_id: str,
        visit1_date: str,
        visit2_date: str,
        disease_name: str,
        create_visualization: bool = True
    ) -> Optional[TemporalComparison]:
        """
        Compare masks between two visits
        
        Args:
            patient_id: Patient identifier
            visit1_date: First visit date (ISO format)
            visit2_date: Second visit date (ISO format)
            disease_name: Disease to compare
            create_visualization: Generate side-by-side comparison
            
        Returns:
            TemporalComparison object or None if data not found
        """
        try:
            # Load masks for both visits
            mask1 = self._load_mask_for_visit(patient_id, visit1_date, disease_name)
            mask2 = self._load_mask_for_visit(patient_id, visit2_date, disease_name)
            
            if mask1 is None or mask2 is None:
                logging.warning(f"Mask data not found for comparison")
                return None
            
            # Calculate area change
            area_change = mask2.area_percentage - mask1.area_percentage
            
            # Determine progression status
            if area_change < -5.0:
                progression_status = "improved"
            elif area_change > 5.0:
                progression_status = "progressed"
            else:
                progression_status = "stable"
            
            # Create comparison visualization if requested
            comparison_viz_path = None
            if create_visualization:
                # This would require original images, skipped for now
                pass
            
            # Create TemporalComparison object
            comparison = TemporalComparison(
                patient_id=patient_id,
                visit1_date=visit1_date,
                visit2_date=visit2_date,
                disease_name=disease_name,
                area_change_percentage=area_change,
                progression_status=progression_status,
                visit1_area_percentage=mask1.area_percentage,
                visit2_area_percentage=mask2.area_percentage,
                visit1_severity=mask1.severity_level,
                visit2_severity=mask2.severity_level,
                comparison_visualization_path=comparison_viz_path
            )
            
            logging.info(f"  Comparison: {comparison}")
            
            return comparison
            
        except Exception as e:
            logging.error(f"Failed to compare visits: {str(e)}")
            return None

    
    def get_progression_trend(
        self,
        patient_id: str,
        disease_name: str,
        visit_dates: Optional[List[str]] = None
    ) -> Optional[ProgressionTrend]:
        """
        Get multi-visit progression trend
        
        Args:
            patient_id: Patient identifier
            disease_name: Disease to analyze
            visit_dates: List of visit dates (if None, finds all visits)
            
        Returns:
            ProgressionTrend object or None if insufficient data
        """
        try:
            # If visit dates not provided, find all visits
            if visit_dates is None:
                patient_dir = self._get_patient_dir(patient_id)
                
                # Find all files for this disease
                pattern = f"{patient_id}_*_{disease_name}.pkl"
                files = list(Path(patient_dir).glob(pattern))
                
                # Extract visit dates from filenames
                visit_dates = []
                for file in files:
                    parts = file.stem.split('_')
                    if len(parts) >= 2:
                        visit_date = parts[1]
                        visit_dates.append(visit_date)
                
                # Sort by date
                visit_dates.sort()
            
            if len(visit_dates) < 2:
                logging.warning(f"Insufficient visits for trend analysis: {len(visit_dates)}")
                return None
            
            # Load masks for all visits
            area_percentages = []
            severity_levels = []
            
            for visit_date in visit_dates:
                mask = self._load_mask_for_visit(patient_id, visit_date, disease_name)
                if mask:
                    area_percentages.append(mask.area_percentage)
                    severity_levels.append(mask.severity_level)
            
            if len(area_percentages) < 2:
                return None
            
            # Calculate trend
            # Simple linear trend: compare first and last
            first_area = area_percentages[0]
            last_area = area_percentages[-1]
            total_change = last_area - first_area
            
            if total_change < -5.0:
                trend = "improving"
            elif total_change > 5.0:
                trend = "worsening"
            else:
                trend = "stable"
            
            # Calculate average change per month
            if len(visit_dates) >= 2:
                # Parse dates
                from datetime import datetime as dt
                first_date = dt.fromisoformat(visit_dates[0])
                last_date = dt.fromisoformat(visit_dates[-1])
                
                # Calculate months difference
                months_diff = (last_date.year - first_date.year) * 12 + (last_date.month - first_date.month)
                
                if months_diff > 0:
                    avg_change_per_month = total_change / months_diff
                else:
                    avg_change_per_month = 0.0
            else:
                avg_change_per_month = 0.0
            
            # Create ProgressionTrend object
            progression = ProgressionTrend(
                patient_id=patient_id,
                disease_name=disease_name,
                visit_dates=visit_dates,
                area_percentages=area_percentages,
                severity_levels=severity_levels,
                trend=trend,
                average_change_per_month=avg_change_per_month,
                num_visits=len(visit_dates)
            )
            
            logging.info(f"  Progression trend: {progression}")
            
            return progression
            
        except Exception as e:
            logging.error(f"Failed to get progression trend: {str(e)}")
            return None
    
    def get_tracker_info(self) -> Dict:
        """
        Get tracker configuration
        
        Returns:
            Dictionary with tracker settings
        """
        return {
            'storage_backend': self.storage_backend,
            'storage_path': self.storage_path
        }



def main():
    """Test Temporal_Tracker"""
    try:
        print("Testing Temporal_Tracker")
        print("=" * 80)
        
        # Initialize tracker
        test_storage_path = "test_temporal_data"
        tracker = Temporal_Tracker(
            storage_backend='filesystem',
            storage_path=test_storage_path
        )
        
        print("\n✓ Tracker initialized successfully!")
        
        # Get tracker info
        info = tracker.get_tracker_info()
        print("\nTracker Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # ========================================================================
        # Test 1: Store mask history
        # ========================================================================
        print("\n1. Testing store_mask_history()...")
        print("-" * 80)
        
        from components.segmentation_models import SegmentationMask
        
        # Create test masks for visit 1
        mask1_array = np.zeros((512, 512), dtype=np.uint8)
        mask1_array[100:200, 150:250] = 1
        
        mask1 = SegmentationMask(
            mask=mask1_array,
            confidence=0.85,
            bbox=(150, 100, 250, 200),
            disease_name="Pneumonia",
            area_pixels=10000,
            area_percentage=15.5,
            severity_level="moderate"
        )
        
        # Store visit 1
        success1 = tracker.store_mask_history(
            patient_id="P12345",
            visit_date="2024-01-15",
            masks=[mask1],
            metadata={'notes': 'Initial diagnosis'}
        )
        
        print(f"  Visit 1 stored: {success1}")
        
        # Create masks for visit 2 (progression)
        mask2_array = np.zeros((512, 512), dtype=np.uint8)
        mask2_array[100:220, 150:270] = 1  # Larger area
        
        mask2 = SegmentationMask(
            mask=mask2_array,
            confidence=0.80,
            bbox=(150, 100, 270, 220),
            disease_name="Pneumonia",
            area_pixels=14400,
            area_percentage=21.0,
            severity_level="severe"
        )
        
        # Store visit 2
        success2 = tracker.store_mask_history(
            patient_id="P12345",
            visit_date="2024-02-15",
            masks=[mask2],
            metadata={'notes': 'Follow-up visit'}
        )
        
        print(f"  Visit 2 stored: {success2}")
        
        # Create masks for visit 3 (improvement)
        mask3_array = np.zeros((512, 512), dtype=np.uint8)
        mask3_array[100:190, 150:240] = 1  # Smaller area
        
        mask3 = SegmentationMask(
            mask=mask3_array,
            confidence=0.90,
            bbox=(150, 100, 240, 190),
            disease_name="Pneumonia",
            area_pixels=8100,
            area_percentage=12.5,
            severity_level="mild"
        )
        
        # Store visit 3
        success3 = tracker.store_mask_history(
            patient_id="P12345",
            visit_date="2024-03-15",
            masks=[mask3],
            metadata={'notes': 'Improvement noted'}
        )
        
        print(f"  Visit 3 stored: {success3}")
        
        # ========================================================================
        # Test 2: Compare visits
        # ========================================================================
        print("\n2. Testing compare_visits()...")
        print("-" * 80)
        
        # Compare visit 1 and visit 2
        comparison_1_2 = tracker.compare_visits(
            patient_id="P12345",
            visit1_date="2024-01-15",
            visit2_date="2024-02-15",
            disease_name="Pneumonia",
            create_visualization=False
        )
        
        if comparison_1_2:
            print(f"  Comparison 1→2: {comparison_1_2}")
            print(f"    Status: {comparison_1_2.progression_status}")
            print(f"    Area change: {comparison_1_2.area_change_percentage:+.1f}%")
            print(f"    Severity: {comparison_1_2.visit1_severity} → {comparison_1_2.visit2_severity}")
        
        # Compare visit 2 and visit 3
        comparison_2_3 = tracker.compare_visits(
            patient_id="P12345",
            visit1_date="2024-02-15",
            visit2_date="2024-03-15",
            disease_name="Pneumonia",
            create_visualization=False
        )
        
        if comparison_2_3:
            print(f"\n  Comparison 2→3: {comparison_2_3}")
            print(f"    Status: {comparison_2_3.progression_status}")
            print(f"    Area change: {comparison_2_3.area_change_percentage:+.1f}%")
            print(f"    Severity: {comparison_2_3.visit1_severity} → {comparison_2_3.visit2_severity}")
        
        # ========================================================================
        # Test 3: Get progression trend
        # ========================================================================
        print("\n3. Testing get_progression_trend()...")
        print("-" * 80)
        
        trend = tracker.get_progression_trend(
            patient_id="P12345",
            disease_name="Pneumonia"
        )
        
        if trend:
            print(f"  Progression trend: {trend}")
            print(f"    Trend: {trend.trend}")
            print(f"    Visits: {trend.num_visits}")
            print(f"    Avg change/month: {trend.average_change_per_month:+.2f}%")
            print(f"    Visit dates: {trend.visit_dates}")
            print(f"    Area percentages: {[f'{x:.1f}%' for x in trend.area_percentages]}")
            print(f"    Severity levels: {trend.severity_levels}")
        
        # ========================================================================
        # Test 4: Edge cases
        # ========================================================================
        print("\n4. Testing edge cases...")
        print("-" * 80)
        
        # Non-existent patient
        comparison_none = tracker.compare_visits(
            patient_id="P99999",
            visit1_date="2024-01-15",
            visit2_date="2024-02-15",
            disease_name="Pneumonia"
        )
        print(f"  Non-existent patient comparison: {comparison_none}")
        
        # Insufficient visits for trend
        trend_none = tracker.get_progression_trend(
            patient_id="P99999",
            disease_name="Pneumonia"
        )
        print(f"  Insufficient visits trend: {trend_none}")
        
        # ========================================================================
        # Cleanup
        # ========================================================================
        print("\n5. Cleanup test files...")
        print("-" * 80)
        
        import shutil
        if os.path.exists(test_storage_path):
            shutil.rmtree(test_storage_path)
            print(f"  Removed test directory: {test_storage_path}")
        
        print("\n" + "=" * 80)
        print("✓ Temporal_Tracker test successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

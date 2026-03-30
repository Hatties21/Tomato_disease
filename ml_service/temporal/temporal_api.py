"""
Temporal Analysis API Integration

This module provides high-level API functions for temporal analysis
that can be called from the backend server.
"""

import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
from ml_service.temporal.image_comparison import SerialImageComparator
from ml_service.temporal.progression_tracker import DiseaseProgressionTracker
from ml_service.logger import logging
from ml_service.exceptions import TemporalAnalysisException
import sys


class TemporalAnalysisAPI:
    """
    High-level API for temporal analysis
    
    This class provides functions that can be called from the backend
    to perform temporal analysis on patient data.
    """
    
    def __init__(self):
        """Initialize temporal analysis API"""
        self.comparator = SerialImageComparator()
        self.tracker = DiseaseProgressionTracker()
        self.logger = logging
    
    def compare_serial_studies(
        self,
        previous_study: Dict,
        current_study: Dict
    ) -> Dict:
        """
        Compare two serial studies (X-rays with predictions)
        
        Args:
            previous_study: Dictionary with:
                - image_path: Path to previous X-ray image
                - predictions: Disease probabilities
                - date: Study date
                - measurements: Optional clinical measurements
            current_study: Dictionary with same structure for current study
            
        Returns:
            Dictionary with comparison results
        """
        try:
            # Load images if paths provided
            if 'image_path' in previous_study and 'image_path' in current_study:
                import cv2
                previous_image = cv2.imread(previous_study['image_path'])
                current_image = cv2.imread(current_study['image_path'])
                
                if previous_image is None or current_image is None:
                    raise ValueError("Could not load one or both images")
                
                # Convert BGR to RGB
                previous_image = cv2.cvtColor(previous_image, cv2.COLOR_BGR2RGB)
                current_image = cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB)
            else:
                # No images available, use dummy images
                previous_image = np.zeros((224, 224, 3), dtype=np.uint8)
                current_image = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # Perform comparison
            result = self.comparator.compare_serial_images(
                previous_image,
                current_image,
                previous_study['predictions'],
                current_study['predictions'],
                previous_study['date'],
                current_study['date']
            )
            
            # Convert to dictionary for JSON serialization
            return result.to_dict()
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def track_patient_progression(
        self,
        patient_history: List[Dict]
    ) -> Dict:
        """
        Track disease progression for a patient over time
        
        Args:
            patient_history: List of historical predictions, each with:
                - date: Study date
                - predictions: Disease probabilities
                - measurements: Optional clinical measurements (CTR, effusion, etc.)
                
        Returns:
            Dictionary with progression analysis for all diseases and measurements
        """
        try:
            if len(patient_history) < 2:
                return {
                    'error': 'Need at least 2 studies for progression tracking',
                    'disease_trends': [],
                    'measurement_trends': []
                }
            
            # Sort by date
            sorted_history = sorted(patient_history, key=lambda x: x['date'])
            
            # Get all diseases tracked
            all_diseases = set()
            for study in sorted_history:
                all_diseases.update(study['predictions'].keys())
            
            # Track progression for each disease
            disease_trends = []
            for disease in all_diseases:
                # Extract historical data for this disease
                disease_history = []
                for study in sorted_history:
                    if disease in study['predictions']:
                        disease_history.append({
                            'date': study['date'],
                            'probability': study['predictions'][disease],
                            'confidence': study.get('confidence', 0.8)
                        })
                
                if len(disease_history) >= 2:
                    trend = self.tracker.track_disease_progression(
                        disease,
                        disease_history
                    )
                    disease_trends.append(trend.to_dict())
            
            # Track clinical measurements if available
            measurement_trends = []
            
            # Track CTR if available
            ctr_measurements = []
            for study in sorted_history:
                if 'measurements' in study and 'ctr' in study['measurements']:
                    ctr_measurements.append({
                        'date': study['date'],
                        'ctr': study['measurements']['ctr'],
                        'confidence': study['measurements'].get('ctr_confidence', 0.9)
                    })
            
            if len(ctr_measurements) >= 2:
                ctr_trend = self.tracker.track_ctr_changes(ctr_measurements)
                measurement_trends.append(ctr_trend.to_dict())
            
            # Track effusion volume if available
            effusion_measurements = []
            for study in sorted_history:
                if 'measurements' in study and 'effusion_volume_ml' in study['measurements']:
                    effusion_measurements.append({
                        'date': study['date'],
                        'volume_ml': study['measurements']['effusion_volume_ml'],
                        'confidence': study['measurements'].get('effusion_confidence', 0.8)
                    })
            
            if len(effusion_measurements) >= 2:
                effusion_trend = self.tracker.track_effusion_volume(effusion_measurements)
                measurement_trends.append(effusion_trend.to_dict())
            
            # Generate longitudinal report
            from ml_service.temporal.progression_tracker import ProgressionTrend, MeasurementTrend
            
            # Convert dicts back to objects for report generation
            trend_objects = []
            for trend_dict in disease_trends:
                # Create minimal trend object for reporting
                class TrendObj:
                    def __init__(self, d):
                        self.disease = d['disease']
                        self.trend_direction = d['trend_direction']
                        self.alert_level = d['alert_level']
                        self._dict = d
                    def to_dict(self):
                        return self._dict
                
                trend_objects.append(TrendObj(trend_dict))
            
            measurement_objects = []
            for meas_dict in measurement_trends:
                class MeasObj:
                    def __init__(self, d):
                        self.measurement_name = d['measurement_name']
                        self.alert_level = d['alert_level']
                        self._dict = d
                    def to_dict(self):
                        return self._dict
                
                measurement_objects.append(MeasObj(meas_dict))
            
            report = self.tracker.generate_longitudinal_report(
                trend_objects,
                measurement_objects
            )
            
            return report
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def analyze_patient_timeline(
        self,
        patient_id: str,
        studies: List[Dict]
    ) -> Dict:
        """
        Comprehensive temporal analysis for a patient
        
        Args:
            patient_id: Patient identifier
            studies: List of all studies for the patient
            
        Returns:
            Comprehensive temporal analysis report
        """
        try:
            if len(studies) == 0:
                return {
                    'patient_id': patient_id,
                    'error': 'No studies available for analysis'
                }
            
            if len(studies) == 1:
                return {
                    'patient_id': patient_id,
                    'num_studies': 1,
                    'message': 'Only one study available, no temporal comparison possible',
                    'latest_study': studies[0]
                }
            
            # Sort studies by date
            sorted_studies = sorted(studies, key=lambda x: x['date'])
            
            # Compare most recent pair
            if len(sorted_studies) >= 2:
                latest_comparison = self.compare_serial_studies(
                    sorted_studies[-2],
                    sorted_studies[-1]
                )
            else:
                latest_comparison = None
            
            # Track overall progression
            progression_report = self.track_patient_progression(sorted_studies)
            
            # Compile comprehensive report
            report = {
                'patient_id': patient_id,
                'num_studies': len(studies),
                'date_range': {
                    'first_study': sorted_studies[0]['date'].isoformat(),
                    'latest_study': sorted_studies[-1]['date'].isoformat()
                },
                'latest_comparison': latest_comparison,
                'progression_analysis': progression_report,
                'timeline': [
                    {
                        'date': study['date'].isoformat(),
                        'predictions': study['predictions'],
                        'measurements': study.get('measurements', {})
                    }
                    for study in sorted_studies
                ]
            }
            
            self.logger.info(
                f"Temporal analysis completed for patient {patient_id}: "
                f"{len(studies)} studies analyzed"
            )
            
            return report
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)


# Global instance for easy import
temporal_api = TemporalAnalysisAPI()

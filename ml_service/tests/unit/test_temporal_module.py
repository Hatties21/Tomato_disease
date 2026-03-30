"""
Unit Tests for Temporal Analysis Module

These tests validate specific functionality of the temporal analysis components.
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
from ml_service.temporal.image_comparison import SerialImageComparator, ImageComparisonResult
from ml_service.temporal.progression_tracker import (
    DiseaseProgressionTracker,
    ProgressionTrend,
    MeasurementTrend
)
from ml_service.temporal.temporal_api import TemporalAnalysisAPI


class TestSerialImageComparator:
    """Test suite for SerialImageComparator"""
    
    def test_comparator_initialization(self):
        """Test that comparator initializes correctly"""
        comparator = SerialImageComparator()
        assert comparator is not None
        assert comparator.STABLE_THRESHOLD == 0.15
        assert comparator.SIGNIFICANT_CHANGE_THRESHOLD == 0.30
    
    def test_compare_identical_images(self):
        """Test comparison of identical images"""
        comparator = SerialImageComparator()
        
        # Create identical images
        image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        predictions = {'Pneumonia': 0.7, 'Cardiomegaly': 0.3}
        
        result = comparator.compare_serial_images(
            image,
            image,
            predictions,
            predictions,
            datetime.now() - timedelta(days=30),
            datetime.now()
        )
        
        assert isinstance(result, ImageComparisonResult)
        assert result.change_status == 'stable'
        assert result.change_score < 0.2
        assert len(result.new_findings) == 0
        assert len(result.resolved_findings) == 0
    
    def test_detect_new_findings(self):
        """Test detection of new findings"""
        comparator = SerialImageComparator()
        
        previous_predictions = {
            'Pneumonia': 0.2,
            'Cardiomegaly': 0.3
        }
        
        current_predictions = {
            'Pneumonia': 0.8,  # Significantly increased
            'Cardiomegaly': 0.3
        }
        
        new_findings = comparator._detect_new_findings(
            previous_predictions,
            current_predictions
        )
        
        assert 'Pneumonia' in new_findings
        assert 'Cardiomegaly' not in new_findings
    
    def test_detect_resolved_findings(self):
        """Test detection of resolved findings"""
        comparator = SerialImageComparator()
        
        previous_predictions = {
            'Pneumonia': 0.8,
            'Cardiomegaly': 0.3
        }
        
        current_predictions = {
            'Pneumonia': 0.2,  # Significantly decreased
            'Cardiomegaly': 0.3
        }
        
        resolved_findings = comparator._detect_resolved_findings(
            previous_predictions,
            current_predictions
        )
        
        assert 'Pneumonia' in resolved_findings
        assert 'Cardiomegaly' not in resolved_findings
    
    def test_calculate_detailed_changes(self):
        """Test detailed change calculation"""
        comparator = SerialImageComparator()
        
        previous_predictions = {'Pneumonia': 0.5}
        current_predictions = {'Pneumonia': 0.7}
        
        changes = comparator._calculate_detailed_changes(
            previous_predictions,
            current_predictions
        )
        
        assert 'Pneumonia' in changes
        assert changes['Pneumonia']['previous_probability'] == 0.5
        assert changes['Pneumonia']['current_probability'] == 0.7
        assert changes['Pneumonia']['absolute_change'] == 0.2
        assert changes['Pneumonia']['status'] in ['worsened', 'slightly_worsened']
    
    def test_image_registration(self):
        """Test image registration functionality"""
        comparator = SerialImageComparator()
        
        # Create two similar images
        image1 = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        image2 = image1.copy()
        
        aligned, quality = comparator._register_images(image1, image2)
        
        assert aligned.shape == image1.shape
        # Allow small floating point error
        assert -0.01 <= quality <= 1.01
    
    def test_difference_map_calculation(self):
        """Test pixel-wise difference map calculation"""
        comparator = SerialImageComparator()
        
        image1 = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        image2 = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        
        diff_map = comparator._calculate_difference_map(image1, image2)
        
        assert diff_map.shape == (128, 128)
        assert np.all(diff_map >= 0.0)
        assert np.all(diff_map <= 1.0)


class TestDiseaseProgressionTracker:
    """Test suite for DiseaseProgressionTracker"""
    
    def test_tracker_initialization(self):
        """Test that tracker initializes correctly"""
        tracker = DiseaseProgressionTracker()
        assert tracker is not None
        assert tracker.STABLE_RATE_THRESHOLD == 0.05
        assert tracker.RAPID_PROGRESSION_THRESHOLD == 0.15
    
    def test_track_improving_disease(self):
        """Test tracking of improving disease"""
        tracker = DiseaseProgressionTracker()
        
        # Create improving trend
        predictions = [
            {'date': datetime.now() - timedelta(days=90), 'probability': 0.8, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=60), 'probability': 0.6, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.4, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.2, 'confidence': 0.9}
        ]
        
        trend = tracker.track_disease_progression('Pneumonia', predictions)
        
        assert isinstance(trend, ProgressionTrend)
        assert trend.disease == 'Pneumonia'
        assert trend.trend_direction == 'improving'
        assert trend.progression_rate < 0
        assert len(trend.data_points) == 4
    
    def test_track_worsening_disease(self):
        """Test tracking of worsening disease"""
        tracker = DiseaseProgressionTracker()
        
        # Create worsening trend
        predictions = [
            {'date': datetime.now() - timedelta(days=90), 'probability': 0.2, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=60), 'probability': 0.4, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.6, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.8, 'confidence': 0.9}
        ]
        
        trend = tracker.track_disease_progression('Cardiomegaly', predictions)
        
        assert trend.trend_direction == 'worsening'
        assert trend.progression_rate > 0
        assert trend.alert_level in ['monitor', 'urgent']
    
    def test_track_stable_disease(self):
        """Test tracking of stable disease"""
        tracker = DiseaseProgressionTracker()
        
        # Create stable trend
        predictions = [
            {'date': datetime.now() - timedelta(days=90), 'probability': 0.5, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=60), 'probability': 0.51, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.49, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.5, 'confidence': 0.9}
        ]
        
        trend = tracker.track_disease_progression('Effusion', predictions)
        
        assert trend.trend_direction == 'stable'
        assert abs(trend.progression_rate) < 0.1
    
    def test_track_ctr_normal(self):
        """Test CTR tracking with normal values"""
        tracker = DiseaseProgressionTracker()
        
        measurements = [
            {'date': datetime.now() - timedelta(days=60), 'ctr': 0.45, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'ctr': 0.46, 'confidence': 0.9},
            {'date': datetime.now(), 'ctr': 0.47, 'confidence': 0.9}
        ]
        
        trend = tracker.track_ctr_changes(measurements)
        
        assert isinstance(trend, MeasurementTrend)
        assert trend.measurement_name == 'Cardiothoracic Ratio'
        assert trend.current_status == 'normal'
        assert len(trend.data_points) == 3
    
    def test_track_ctr_abnormal(self):
        """Test CTR tracking with abnormal values"""
        tracker = DiseaseProgressionTracker()
        
        measurements = [
            {'date': datetime.now() - timedelta(days=60), 'ctr': 0.52, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'ctr': 0.58, 'confidence': 0.9},
            {'date': datetime.now(), 'ctr': 0.64, 'confidence': 0.9}
        ]
        
        trend = tracker.track_ctr_changes(measurements)
        
        assert trend.current_status == 'abnormal'
        assert trend.trend_direction == 'worsening'
        assert trend.alert_level in ['monitor', 'urgent']
    
    def test_track_effusion_volume(self):
        """Test effusion volume tracking"""
        tracker = DiseaseProgressionTracker()
        
        measurements = [
            {'date': datetime.now() - timedelta(days=60), 'volume_ml': 200, 'confidence': 0.8},
            {'date': datetime.now() - timedelta(days=30), 'volume_ml': 400, 'confidence': 0.8},
            {'date': datetime.now(), 'volume_ml': 600, 'confidence': 0.8}
        ]
        
        trend = tracker.track_effusion_volume(measurements)
        
        assert trend.measurement_name == 'Pleural Effusion Volume'
        assert trend.unit == 'mL'
        assert trend.current_status in ['small', 'moderate', 'large']
        assert trend.trend_direction == 'worsening'
    
    def test_progression_rate_calculation(self):
        """Test progression rate calculation"""
        tracker = DiseaseProgressionTracker()
        
        from ml_service.temporal.progression_tracker import ProgressionDataPoint
        
        # Create linear progression
        data_points = [
            ProgressionDataPoint(datetime.now() - timedelta(days=60), 0.3, 0.9),
            ProgressionDataPoint(datetime.now() - timedelta(days=30), 0.4, 0.9),
            ProgressionDataPoint(datetime.now(), 0.5, 0.9)
        ]
        
        rate = tracker._calculate_progression_rate(data_points)
        
        # Should be approximately 0.1 per month
        assert 0.05 < rate < 0.15
    
    def test_longitudinal_report_generation(self):
        """Test longitudinal report generation"""
        tracker = DiseaseProgressionTracker()
        
        # Create some trends
        predictions1 = [
            {'date': datetime.now() - timedelta(days=60), 'probability': 0.3, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.5, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.7, 'confidence': 0.9}
        ]
        
        predictions2 = [
            {'date': datetime.now() - timedelta(days=60), 'probability': 0.8, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.6, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.4, 'confidence': 0.9}
        ]
        
        trend1 = tracker.track_disease_progression('Disease_A', predictions1)
        trend2 = tracker.track_disease_progression('Disease_B', predictions2)
        
        ctr_measurements = [
            {'date': datetime.now() - timedelta(days=60), 'ctr': 0.52, 'confidence': 0.9},
            {'date': datetime.now() - timedelta(days=30), 'ctr': 0.56, 'confidence': 0.9},
            {'date': datetime.now(), 'ctr': 0.60, 'confidence': 0.9}
        ]
        
        ctr_trend = tracker.track_ctr_changes(ctr_measurements)
        
        report = tracker.generate_longitudinal_report([trend1, trend2], [ctr_trend])
        
        assert 'overall_status' in report
        assert 'summary' in report
        assert 'disease_trends' in report
        assert 'measurement_trends' in report
        assert report['summary']['total_diseases_tracked'] == 2


class TestTemporalAnalysisAPI:
    """Test suite for TemporalAnalysisAPI"""
    
    def test_api_initialization(self):
        """Test that API initializes correctly"""
        api = TemporalAnalysisAPI()
        assert api is not None
        assert api.comparator is not None
        assert api.tracker is not None
    
    def test_track_patient_progression_insufficient_data(self):
        """Test progression tracking with insufficient data"""
        api = TemporalAnalysisAPI()
        
        # Only one study
        history = [
            {
                'date': datetime.now(),
                'predictions': {'Pneumonia': 0.7},
                'measurements': {}
            }
        ]
        
        result = api.track_patient_progression(history)
        
        assert 'error' in result
        assert 'at least 2 studies' in result['error'].lower()
    
    def test_track_patient_progression_valid(self):
        """Test progression tracking with valid data"""
        api = TemporalAnalysisAPI()
        
        history = [
            {
                'date': datetime.now() - timedelta(days=60),
                'predictions': {'Pneumonia': 0.3, 'Cardiomegaly': 0.5},
                'measurements': {'ctr': 0.48}
            },
            {
                'date': datetime.now() - timedelta(days=30),
                'predictions': {'Pneumonia': 0.5, 'Cardiomegaly': 0.52},
                'measurements': {'ctr': 0.50}
            },
            {
                'date': datetime.now(),
                'predictions': {'Pneumonia': 0.7, 'Cardiomegaly': 0.54},
                'measurements': {'ctr': 0.52}
            }
        ]
        
        result = api.track_patient_progression(history)
        
        assert 'disease_trends' in result
        assert 'measurement_trends' in result
        assert 'overall_status' in result
        assert len(result['disease_trends']) >= 2
    
    def test_analyze_patient_timeline_single_study(self):
        """Test timeline analysis with single study"""
        api = TemporalAnalysisAPI()
        
        studies = [
            {
                'date': datetime.now(),
                'predictions': {'Pneumonia': 0.7},
                'measurements': {}
            }
        ]
        
        result = api.analyze_patient_timeline('patient_123', studies)
        
        assert result['patient_id'] == 'patient_123'
        assert result['num_studies'] == 1
        assert 'message' in result
    
    def test_analyze_patient_timeline_multiple_studies(self):
        """Test timeline analysis with multiple studies"""
        api = TemporalAnalysisAPI()
        
        studies = [
            {
                'date': datetime.now() - timedelta(days=60),
                'predictions': {'Pneumonia': 0.3},
                'measurements': {}
            },
            {
                'date': datetime.now() - timedelta(days=30),
                'predictions': {'Pneumonia': 0.5},
                'measurements': {}
            },
            {
                'date': datetime.now(),
                'predictions': {'Pneumonia': 0.7},
                'measurements': {}
            }
        ]
        
        result = api.analyze_patient_timeline('patient_456', studies)
        
        assert result['patient_id'] == 'patient_456'
        assert result['num_studies'] == 3
        assert 'date_range' in result
        assert 'progression_analysis' in result
        assert 'timeline' in result


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_comparator_with_different_image_sizes(self):
        """Test comparison with different sized images"""
        comparator = SerialImageComparator()
        
        image1 = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        image2 = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        
        predictions = {'Pneumonia': 0.5}
        
        # Should handle resizing automatically
        result = comparator.compare_serial_images(
            image1,
            image2,
            predictions,
            predictions,
            datetime.now() - timedelta(days=30),
            datetime.now()
        )
        
        assert isinstance(result, ImageComparisonResult)
    
    def test_tracker_with_minimum_data_points(self):
        """Test tracker with exactly 2 data points"""
        tracker = DiseaseProgressionTracker()
        
        predictions = [
            {'date': datetime.now() - timedelta(days=30), 'probability': 0.3, 'confidence': 0.9},
            {'date': datetime.now(), 'probability': 0.7, 'confidence': 0.9}
        ]
        
        trend = tracker.track_disease_progression('TestDisease', predictions)
        
        assert isinstance(trend, ProgressionTrend)
        assert len(trend.data_points) == 2
    
    def test_ctr_status_boundaries(self):
        """Test CTR status at boundary values"""
        tracker = DiseaseProgressionTracker()
        
        # Test normal boundary
        assert tracker._assess_ctr_status(0.50) == 'normal'
        
        # Test borderline
        assert tracker._assess_ctr_status(0.52) == 'borderline'
        
        # Test abnormal
        assert tracker._assess_ctr_status(0.60) == 'abnormal'
    
    def test_effusion_status_boundaries(self):
        """Test effusion status at boundary values"""
        tracker = DiseaseProgressionTracker()
        
        assert tracker._assess_effusion_status(50) == 'normal'
        assert tracker._assess_effusion_status(200) == 'small'
        assert tracker._assess_effusion_status(700) == 'moderate'
        assert tracker._assess_effusion_status(1200) == 'large'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

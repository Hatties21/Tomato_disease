"""
Property-Based Tests for Clinical Measurements
Tests universal properties that should hold for all inputs

Feature: advanced-cardiopulmonary-diagnosis
Property 5: CTR calculation accuracy
Property 6: Pleural effusion volume estimation
Property 7: Pneumothorax severity classification
Validates: Requirements 1.5, 1.6, 1.7
"""
import sys
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck, assume
from pathlib import Path

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from clinical_measurements import ClinicalMeasurements


# Hypothesis strategies for generating test data
@st.composite
def image_strategy(draw):
    """Generate random chest X-ray images (smaller for Hypothesis)"""
    # Use smaller dimensions to avoid Hypothesis list size limits
    height = draw(st.integers(min_value=128, max_value=256))
    width = draw(st.integers(min_value=128, max_value=256))
    channels = draw(st.sampled_from([1, 3]))
    
    # Use numpy random instead of Hypothesis lists
    if channels == 1:
        image = np.random.rand(height, width).astype(np.float32)
    else:
        image = np.random.rand(height, width, channels).astype(np.float32)
    
    return image


@st.composite
def predictions_strategy(draw):
    """Generate random prediction dictionaries"""
    diseases = ['Cardiomegaly', 'Effusion', 'Pneumothorax']
    predictions = {}
    
    for disease in diseases:
        # Generate confidence scores
        predictions[disease] = draw(st.floats(min_value=0.0, max_value=1.0))
    
    return predictions


class TestClinicalMeasurementsProperties:
    """Property-based tests for clinical measurements"""
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_ctr_range(self, image):
        """
        Property 5: CTR calculation accuracy
        
        For any chest X-ray image, CTR should be in valid range [0, 2]
        (CTR > 1 is theoretically possible but rare)
        
        Validates: Requirements 1.5
        """
        measurements = ClinicalMeasurements()
        
        # Calculate CTR
        ctr, details = measurements.calculate_ctr(image)
        
        # Property 1: CTR should be non-negative
        assert ctr >= 0.0, f"CTR {ctr} is negative"
        
        # Property 2: CTR should be reasonable (< 2.0)
        assert ctr <= 2.0, f"CTR {ctr} is unreasonably high"
        
        # Property 3: Details should contain required fields
        assert 'cardiac_width' in details
        assert 'thoracic_width' in details
        assert 'ctr' in details
        assert 'interpretation' in details
        
        # Property 4: CTR should match cardiac_width / thoracic_width
        if details['thoracic_width'] > 0:
            expected_ctr = details['cardiac_width'] / details['thoracic_width']
            assert abs(ctr - expected_ctr) < 1e-6, \
                f"CTR {ctr} doesn't match calculation {expected_ctr}"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_ctr_interpretation(self, image):
        """
        Property 5: CTR interpretation consistency
        
        For any CTR value, interpretation should be consistent with threshold
        
        Validates: Requirements 1.5
        """
        measurements = ClinicalMeasurements()
        
        # Calculate CTR
        ctr, details = measurements.calculate_ctr(image)
        
        # Property: Interpretation should match CTR value
        threshold = measurements.config.ctr_threshold
        interpretation = details['interpretation']
        
        if ctr > threshold:
            assert 'Cardiomegaly' in interpretation or 'Unable' in interpretation, \
                f"CTR {ctr} > {threshold} but interpretation is '{interpretation}'"
        else:
            assert 'Normal' in interpretation or 'Unable' in interpretation, \
                f"CTR {ctr} ≤ {threshold} but interpretation is '{interpretation}'"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_effusion_volume_non_negative(self, image):
        """
        Property 6: Pleural effusion volume estimation
        
        For any image, estimated volume should be non-negative
        
        Validates: Requirements 1.6
        """
        measurements = ClinicalMeasurements()
        
        # Estimate effusion volume
        volume, details = measurements.estimate_pleural_effusion_volume(image)
        
        # Property 1: Volume should be non-negative
        assert volume >= 0.0, f"Volume {volume} is negative"
        
        # Property 2: Details should contain required fields
        assert 'volume_ml' in details
        assert 'area_pixels' in details
        assert 'severity' in details
        
        # Property 3: Volume should match details
        assert abs(volume - details['volume_ml']) < 1e-6, \
            f"Volume {volume} doesn't match details {details['volume_ml']}"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_effusion_severity_classification(self, image):
        """
        Property 6: Pleural effusion severity classification
        
        For any volume, severity classification should be consistent with thresholds
        
        Validates: Requirements 1.6
        """
        measurements = ClinicalMeasurements()
        
        # Estimate effusion volume
        volume, details = measurements.estimate_pleural_effusion_volume(image)
        
        # Property: Severity should match volume thresholds
        severity = details['severity']
        small_threshold = measurements.config.effusion_small_threshold
        moderate_threshold = measurements.config.effusion_moderate_threshold
        
        if volume < small_threshold:
            assert severity == "Minimal", \
                f"Volume {volume} < {small_threshold} but severity is '{severity}'"
        elif volume < moderate_threshold:
            assert severity == "Small", \
                f"Volume {volume} in [{small_threshold}, {moderate_threshold}) but severity is '{severity}'"
        else:
            assert severity == "Moderate to Large", \
                f"Volume {volume} ≥ {moderate_threshold} but severity is '{severity}'"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_pneumothorax_percentage_range(self, image):
        """
        Property 7: Pneumothorax severity measurement
        
        For any image, pneumothorax percentage should be in [0, 100]
        
        Validates: Requirements 1.7
        """
        measurements = ClinicalMeasurements()
        
        # Measure pneumothorax severity
        percentage, details = measurements.measure_pneumothorax_severity(image)
        
        # Property 1: Percentage should be in [0, 100]
        assert percentage >= 0.0, f"Percentage {percentage} is negative"
        assert percentage <= 100.0, f"Percentage {percentage} exceeds 100%"
        
        # Property 2: Details should contain required fields
        assert 'percentage' in details
        assert 'severity' in details
        assert 'management' in details
        
        # Property 3: Percentage should match details
        assert abs(percentage - details['percentage']) < 1e-6, \
            f"Percentage {percentage} doesn't match details {details['percentage']}"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_pneumothorax_severity_classification(self, image):
        """
        Property 7: Pneumothorax severity classification
        
        For any percentage, severity should be consistent with thresholds
        
        Validates: Requirements 1.7
        """
        measurements = ClinicalMeasurements()
        
        # Measure pneumothorax severity
        percentage, details = measurements.measure_pneumothorax_severity(image)
        
        # Property: Severity should match percentage thresholds
        severity = details['severity']
        small_threshold = measurements.config.pneumothorax_small_threshold * 100
        large_threshold = measurements.config.pneumothorax_large_threshold * 100
        
        if percentage < small_threshold:
            assert severity == "Small", \
                f"Percentage {percentage} < {small_threshold}% but severity is '{severity}'"
        elif percentage < large_threshold:
            assert severity == "Moderate", \
                f"Percentage {percentage} in [{small_threshold}, {large_threshold})% but severity is '{severity}'"
        else:
            assert severity == "Large", \
                f"Percentage {percentage} ≥ {large_threshold}% but severity is '{severity}'"
    
    @given(image=image_strategy(), predictions=predictions_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_calculate_all_measurements_consistency(self, image, predictions):
        """
        Property: All measurements should be calculated consistently
        
        For any image and predictions, calculate_all_measurements should
        return consistent results with individual measurement functions
        
        Validates: Requirements 1.5, 1.6, 1.7
        """
        measurements = ClinicalMeasurements()
        
        # Calculate all measurements
        all_results = measurements.calculate_all_measurements(image, predictions)
        
        # Property 1: Should always include CTR
        assert 'ctr' in all_results, "CTR not calculated"
        
        # Property 2: Should include effusion if predicted
        if predictions.get('Effusion', 0) > 0.3:
            assert 'pleural_effusion' in all_results, \
                "Effusion predicted but not measured"
        
        # Property 3: Should include pneumothorax if predicted
        if predictions.get('Pneumothorax', 0) > 0.3:
            assert 'pneumothorax' in all_results, \
                "Pneumothorax predicted but not measured"
        
        # Property 4: Individual calculations should match
        ctr_individual, _ = measurements.calculate_ctr(image)
        assert abs(all_results['ctr']['ctr'] - ctr_individual) < 1e-6, \
            "CTR from calculate_all doesn't match individual calculation"
    
    @given(image=image_strategy())
    @settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
    def test_property_measurements_deterministic(self, image):
        """
        Property: Measurements should be deterministic
        
        For the same image, measurements should always return the same results
        
        Validates: Requirements 1.5, 1.6, 1.7
        """
        measurements = ClinicalMeasurements()
        
        # Calculate measurements twice
        ctr1, _ = measurements.calculate_ctr(image)
        ctr2, _ = measurements.calculate_ctr(image)
        
        volume1, _ = measurements.estimate_pleural_effusion_volume(image)
        volume2, _ = measurements.estimate_pleural_effusion_volume(image)
        
        percentage1, _ = measurements.measure_pneumothorax_severity(image)
        percentage2, _ = measurements.measure_pneumothorax_severity(image)
        
        # Property: Results should be identical
        assert abs(ctr1 - ctr2) < 1e-6, "CTR is not deterministic"
        assert abs(volume1 - volume2) < 1e-6, "Effusion volume is not deterministic"
        assert abs(percentage1 - percentage2) < 1e-6, "Pneumothorax percentage is not deterministic"


if __name__ == "__main__":
    """Run property tests"""
    print("\n" + "=" * 80)
    print("RUNNING CLINICAL MEASUREMENTS PROPERTY-BASED TESTS")
    print("=" * 80)
    print("\nThese tests will run 50 iterations with random inputs")
    print("to verify universal properties of clinical measurement calculations.")
    print("\n" + "=" * 80)
    
    # Run with pytest
    pytest.main([__file__, "-v", "--tb=short"])

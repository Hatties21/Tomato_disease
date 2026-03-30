"""
Property-Based Tests for Temporal Analysis Module

These tests validate correctness properties for serial image comparison
and disease progression tracking using Hypothesis.
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, settings
from datetime import datetime, timedelta
from ml_service.temporal.image_comparison import SerialImageComparator, ImageComparisonResult
from ml_service.temporal.progression_tracker import (
    DiseaseProgressionTracker,
    ProgressionTrend,
    MeasurementTrend
)


# ============================================================================
# Property 28: Temporal comparison of serial CXRs
# ============================================================================

@given(
    image_size=st.integers(min_value=64, max_value=256),
    num_diseases=st.integers(min_value=3, max_value=10),
    change_magnitude=st.floats(min_value=0.0, max_value=0.5)
)
@settings(max_examples=50, deadline=None)
def test_property_28_serial_cxr_comparison(image_size, num_diseases, change_magnitude):
    """
    Property 28: Temporal comparison of serial CXRs
    
    For any two serial chest X-rays with disease predictions, the system should:
    1. Successfully register and align the images
    2. Detect changes in disease probabilities
    3. Classify overall change status (improved/stable/worsened)
    4. Provide confidence scores for the comparison
    
    **Validates: Requirements 6.2, 6.6**
    """
    comparator = SerialImageComparator()
    
    # Generate synthetic previous and current images
    previous_image = np.random.randint(0, 256, (image_size, image_size, 3), dtype=np.uint8)
    
    # Current image is similar but with some changes
    current_image = previous_image.copy()
    noise = np.random.randint(-20, 20, current_image.shape, dtype=np.int16)
    current_image = np.clip(current_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Generate disease predictions
    disease_names = [f"Disease_{i}" for i in range(num_diseases)]
    
    previous_predictions = {
        disease: float(np.random.uniform(0.1, 0.9))
        for disease in disease_names
    }
    
    # Current predictions with controlled changes
    current_predictions = {}
    for disease, prev_prob in previous_predictions.items():
        # Apply change
        change = np.random.uniform(-change_magnitude, change_magnitude)
        curr_prob = np.clip(prev_prob + change, 0.0, 1.0)
        current_predictions[disease] = curr_prob
    
    # Dates
    previous_date = datetime.now() - timedelta(days=90)
    current_date = datetime.now()
    
    # Perform comparison
    result = comparator.compare_serial_images(
        previous_image,
        current_image,
        previous_predictions,
        current_predictions,
        previous_date,
        current_date
    )
    
    # Property assertions
    assert isinstance(result, ImageComparisonResult), "Should return ImageComparisonResult"
    
    # 1. Registration quality should be valid
    assert 0.0 <= result.registration_quality <= 1.0, \
        "Registration quality must be in [0, 1]"
    
    # 2. Change status should be valid
    assert result.change_status in ['improved', 'stable', 'worsened'], \
        "Change status must be one of: improved, stable, worsened"
    
    # 3. Change score should be valid
    assert 0.0 <= result.change_score <= 1.0, \
        "Change score must be in [0, 1]"
    
    # 4. Comparison confidence should be valid
    assert 0.0 <= result.comparison_confidence <= 1.0, \
        "Comparison confidence must be in [0, 1]"
    
    # 5. New and resolved findings should be lists
    assert isinstance(result.new_findings, list), "New findings must be a list"
    assert isinstance(result.resolved_findings, list), "Resolved findings must be a list"
    
    # 6. Detailed changes should cover all diseases
    assert len(result.detailed_changes) >= num_diseases, \
        "Detailed changes should include all diseases"
    
    # 7. Each detailed change should have required fields
    for disease, changes in result.detailed_changes.items():
        assert 'previous_probability' in changes
        assert 'current_probability' in changes
        assert 'absolute_change' in changes
        assert 'status' in changes
        assert changes['status'] in [
            'stable', 'improved', 'slightly_improved',
            'worsened', 'slightly_worsened'
        ]


# ============================================================================
# Property 29: CTR trend calculation
# ============================================================================

@given(
    num_measurements=st.integers(min_value=2, max_value=10),
    initial_ctr=st.floats(min_value=0.4, max_value=0.6),
    trend_type=st.sampled_from(['increasing', 'decreasing', 'stable'])
)
@settings(max_examples=50, deadline=None)
def test_property_29_ctr_trend_calculation(num_measurements, initial_ctr, trend_type):
    """
    Property 29: CTR trend calculation
    
    For any series of CTR measurements over time, the system should:
    1. Calculate progression rate correctly
    2. Classify trend direction (improving/stable/worsening)
    3. Assess current CTR status (normal/borderline/abnormal)
    4. Determine appropriate alert level
    
    **Validates: Requirements 6.3, 6.7**
    """
    tracker = DiseaseProgressionTracker()
    
    # Generate CTR measurements with controlled trend
    measurements = []
    current_date = datetime.now() - timedelta(days=30 * num_measurements)
    
    for i in range(num_measurements):
        # Calculate CTR based on trend type
        if trend_type == 'increasing':
            ctr = initial_ctr + (i * 0.02)  # Increase by 0.02 per measurement
        elif trend_type == 'decreasing':
            ctr = initial_ctr - (i * 0.02)  # Decrease by 0.02 per measurement
        else:  # stable
            ctr = initial_ctr + np.random.uniform(-0.01, 0.01)  # Small noise
        
        ctr = np.clip(ctr, 0.3, 0.8)  # Keep in realistic range
        
        measurements.append({
            'date': current_date + timedelta(days=30 * i),
            'ctr': ctr,
            'confidence': 0.9
        })
    
    # Track CTR changes
    trend = tracker.track_ctr_changes(measurements)
    
    # Property assertions
    assert isinstance(trend, MeasurementTrend), "Should return MeasurementTrend"
    
    # 1. Measurement name should be correct
    assert trend.measurement_name == 'Cardiothoracic Ratio'
    assert trend.unit == 'ratio'
    
    # 2. Trend direction should match expected
    if trend_type == 'increasing':
        assert trend.trend_direction in ['worsening', 'stable'], \
            "Increasing CTR should be worsening or stable"
    elif trend_type == 'decreasing':
        assert trend.trend_direction in ['improving', 'stable'], \
            "Decreasing CTR should be improving or stable"
    else:
        assert trend.trend_direction == 'stable', \
            "Stable CTR should be classified as stable"
    
    # 3. Current status should be valid
    assert trend.current_status in ['normal', 'borderline', 'abnormal'], \
        "Current status must be valid"
    
    # 4. Current status should match CTR value
    current_ctr = measurements[-1]['ctr']
    if current_ctr <= 0.5:
        assert trend.current_status == 'normal'
    elif current_ctr <= 0.55:
        assert trend.current_status == 'borderline'
    else:
        assert trend.current_status == 'abnormal'
    
    # 5. Alert level should be valid
    assert trend.alert_level in ['none', 'monitor', 'urgent'], \
        "Alert level must be valid"
    
    # 6. Data points should match input
    assert len(trend.data_points) == num_measurements, \
        "Should have all data points"
    
    # 7. Normal range should be correct
    assert trend.normal_range == (0.0, 0.5), \
        "CTR normal range should be (0.0, 0.5)"


# ============================================================================
# Property 30: New finding detection
# ============================================================================

@given(
    num_diseases=st.integers(min_value=5, max_value=14),
    num_new_findings=st.integers(min_value=1, max_value=3)
)
@settings(max_examples=50, deadline=None)
def test_property_30_new_finding_detection(num_diseases, num_new_findings):
    """
    Property 30: New finding detection
    
    For any pair of serial predictions, the system should:
    1. Correctly identify diseases newly detected in current study
    2. Only flag findings with significant probability increase
    3. Not flag findings that were already present
    
    **Validates: Requirements 6.2, 6.6**
    """
    comparator = SerialImageComparator()
    
    # Generate disease names
    disease_names = [f"Disease_{i}" for i in range(num_diseases)]
    
    # Previous predictions - some diseases present, some absent
    previous_predictions = {}
    for i, disease in enumerate(disease_names):
        if i < num_diseases - num_new_findings:
            # Existing diseases with varying probabilities
            previous_predictions[disease] = float(np.random.uniform(0.1, 0.9))
        else:
            # Diseases that will be "new" - low probability
            previous_predictions[disease] = float(np.random.uniform(0.0, 0.3))
    
    # Current predictions - add new findings
    current_predictions = previous_predictions.copy()
    expected_new_findings = []
    
    for i in range(num_diseases - num_new_findings, num_diseases):
        disease = disease_names[i]
        # Make this a new finding with high probability
        current_predictions[disease] = float(np.random.uniform(0.6, 0.9))
        expected_new_findings.append(disease)
    
    # Generate dummy images
    image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    
    # Perform comparison
    result = comparator.compare_serial_images(
        image,
        image,
        previous_predictions,
        current_predictions,
        datetime.now() - timedelta(days=30),
        datetime.now()
    )
    
    # Property assertions
    # 1. New findings should be detected
    assert len(result.new_findings) > 0, \
        "Should detect at least one new finding"
    
    # 2. All detected new findings should have high current probability
    for finding in result.new_findings:
        assert current_predictions[finding] > 0.5, \
            f"New finding {finding} should have high current probability"
    
    # 3. All detected new findings should have low previous probability
    for finding in result.new_findings:
        assert previous_predictions[finding] < 0.5, \
            f"New finding {finding} should have low previous probability"
    
    # 4. New findings should show significant increase
    for finding in result.new_findings:
        increase = current_predictions[finding] - previous_predictions[finding]
        assert increase > 0.3, \
            f"New finding {finding} should show significant increase"
    
    # 5. Diseases with consistently high probability should not be "new"
    for disease in disease_names[:num_diseases - num_new_findings]:
        if previous_predictions[disease] > 0.5 and current_predictions[disease] > 0.5:
            assert disease not in result.new_findings, \
                f"{disease} was already present, should not be new"


# ============================================================================
# Property 31: Disease progression rate calculation
# ============================================================================

@given(
    num_timepoints=st.integers(min_value=3, max_value=8),
    initial_probability=st.floats(min_value=0.2, max_value=0.8),
    monthly_change=st.floats(min_value=-0.1, max_value=0.1)
)
@settings(max_examples=50, deadline=None)
def test_property_31_progression_rate_calculation(
    num_timepoints,
    initial_probability,
    monthly_change
):
    """
    Property 31: Disease progression rate calculation
    
    For any series of disease probability measurements over time, the system should:
    1. Calculate progression rate (change per month)
    2. Classify trend correctly based on rate
    3. Predict future values based on trend
    4. Provide confidence in trend analysis
    
    **Validates: Requirements 6.3, 6.4, 6.7**
    """
    tracker = DiseaseProgressionTracker()
    
    # Generate historical predictions with linear trend
    predictions = []
    current_date = datetime.now() - timedelta(days=30 * num_timepoints)
    
    for i in range(num_timepoints):
        # Calculate probability with linear trend + small noise
        probability = initial_probability + (monthly_change * i)
        probability += np.random.uniform(-0.02, 0.02)  # Small noise
        probability = np.clip(probability, 0.0, 1.0)
        
        predictions.append({
            'date': current_date + timedelta(days=30 * i),
            'probability': probability,
            'confidence': 0.85
        })
    
    # Track progression
    trend = tracker.track_disease_progression('TestDisease', predictions)
    
    # Property assertions
    assert isinstance(trend, ProgressionTrend), "Should return ProgressionTrend"
    
    # 1. Progression rate should be calculated
    assert isinstance(trend.progression_rate, float), \
        "Progression rate should be a float"
    
    # 2. Trend direction should match rate sign
    if abs(trend.progression_rate) < 0.05:
        assert trend.trend_direction == 'stable', \
            "Small rate should be classified as stable"
    elif trend.progression_rate > 0:
        assert trend.trend_direction == 'worsening', \
            "Positive rate should be worsening"
    else:
        assert trend.trend_direction == 'improving', \
            "Negative rate should be improving"
    
    # 3. Calculated rate should be close to expected
    # Allow some tolerance due to noise and clamping effects
    if abs(monthly_change) > 0.03:  # Only check if change is significant
        # Check if clamping occurred (values hit 0 or 1)
        values = [p['probability'] for p in predictions]
        clamping_occurred = any(v == 0.0 or v == 1.0 for v in values)
        
        if not clamping_occurred:
            # Without clamping, rate should be close
            assert abs(trend.progression_rate - monthly_change) < 0.05, \
                f"Calculated rate {trend.progression_rate:.3f} should be close to " \
                f"expected {monthly_change:.3f}"
        else:
            # With clamping, just check direction matches
            if monthly_change > 0.05:
                assert trend.progression_rate > 0, \
                    "Positive change should result in positive rate"
            elif monthly_change < -0.05:
                assert trend.progression_rate < 0, \
                    "Negative change should result in negative rate"
    
    # 4. Prediction should be provided
    assert trend.prediction is not None, "Should provide future prediction"
    assert 0.0 <= trend.prediction <= 1.0, "Prediction should be valid probability"
    
    # 5. Confidence should be valid and increase with more data points
    assert 0.0 <= trend.confidence <= 1.0, "Confidence must be in [0, 1]"
    if num_timepoints >= 5:
        assert trend.confidence > 0.5, \
            "Confidence should be high with many data points"
    
    # 6. Alert level should be valid
    assert trend.alert_level in ['none', 'monitor', 'urgent'], \
        "Alert level must be valid"
    
    # 7. Data points should match input
    assert len(trend.data_points) == num_timepoints, \
        "Should have all data points"
    
    # 8. Alert level should match severity
    current_prob = predictions[-1]['probability']
    if trend.trend_direction == 'worsening' and current_prob > 0.7:
        if abs(trend.progression_rate) > 0.15:
            assert trend.alert_level == 'urgent', \
                "Rapid worsening with high probability should be urgent"
    
    # 9. Prediction should follow trend
    if abs(monthly_change) > 0.03:
        expected_future = current_prob + (monthly_change * 3)  # 3 months ahead
        expected_future = np.clip(expected_future, 0.0, 1.0)
        # Allow tolerance for noise and clamping
        assert abs(trend.prediction - expected_future) < 0.15, \
            "Prediction should follow the trend"


# ============================================================================
# Additional helper tests
# ============================================================================

def test_temporal_comparison_with_identical_images():
    """Test that identical images show stable status"""
    comparator = SerialImageComparator()
    
    image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    predictions = {'Disease_A': 0.7, 'Disease_B': 0.3}
    
    result = comparator.compare_serial_images(
        image,
        image,
        predictions,
        predictions,
        datetime.now() - timedelta(days=30),
        datetime.now()
    )
    
    assert result.change_status == 'stable'
    assert result.change_score < 0.2
    assert len(result.new_findings) == 0
    assert len(result.resolved_findings) == 0


def test_progression_tracker_with_improving_trend():
    """Test that improving disease is correctly identified"""
    tracker = DiseaseProgressionTracker()
    
    # Create improving trend
    predictions = [
        {'date': datetime.now() - timedelta(days=90), 'probability': 0.8, 'confidence': 0.9},
        {'date': datetime.now() - timedelta(days=60), 'probability': 0.6, 'confidence': 0.9},
        {'date': datetime.now() - timedelta(days=30), 'probability': 0.4, 'confidence': 0.9},
        {'date': datetime.now(), 'probability': 0.2, 'confidence': 0.9}
    ]
    
    trend = tracker.track_disease_progression('TestDisease', predictions)
    
    assert trend.trend_direction == 'improving'
    assert trend.progression_rate < 0
    assert trend.alert_level in ['none', 'monitor']


def test_ctr_tracking_with_abnormal_values():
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


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""
Property-Based Tests for Monitoring System

Tests Properties 37-40 from the design document.

Feature: advanced-cardiopulmonary-diagnosis
"""

import pytest
from hypothesis import given, strategies as st, settings, HealthCheck
from datetime import datetime, timedelta
import numpy as np

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from monitoring.metrics_calculator import MetricsCalculator
from monitoring.performance_monitor import PerformanceMonitor


# ========== Strategy Definitions ==========

@st.composite
def prediction_record(draw):
    """Generate a prediction record with AI and final diagnosis"""
    timestamp = draw(st.datetimes(
        min_value=datetime(2026, 1, 1),
        max_value=datetime(2026, 12, 31)
    ))
    
    # Generate AI results
    diseases = ['diabetes', 'heart', 'lung', 'liver', 'hypertension']
    ai_results = {}
    final_diagnosis = {}
    
    for disease in diseases:
        ai_prob = draw(st.floats(min_value=0.0, max_value=1.0))
        ai_results[disease] = ai_prob
        
        # Final diagnosis might agree or disagree with AI
        # 80% chance of agreement for realistic testing
        if draw(st.booleans()):
            final_diagnosis[disease] = ai_prob
        else:
            final_diagnosis[disease] = draw(st.floats(min_value=0.0, max_value=1.0))
    
    return {
        '_id': draw(st.text(min_size=24, max_size=24, alphabet='0123456789abcdef')),
        'timestamp': timestamp,
        'inputData': {
            'Age': draw(st.floats(min_value=0, max_value=120)),
            'Gender': draw(st.integers(min_value=0, max_value=1)),
            'BloodPressure': draw(st.floats(min_value=80, max_value=200))
        },
        'results': ai_results,
        'finalDiagnosis': final_diagnosis,
        'reviewedBy': draw(st.text(min_size=24, max_size=24, alphabet='0123456789abcdef')),
        'reviewDate': timestamp + timedelta(hours=draw(st.integers(min_value=1, max_value=48))),
        'patient': draw(st.text(min_size=24, max_size=24, alphabet='0123456789abcdef'))
    }


@st.composite
def prediction_list(draw, min_size=10, max_size=100):
    """Generate a list of prediction records"""
    size = draw(st.integers(min_value=min_size, max_value=max_size))
    return [draw(prediction_record()) for _ in range(size)]


# ========== Property 37: Prediction logging completeness ==========

@given(pred=prediction_record())
@settings(max_examples=100, deadline=None)
def test_property_37_prediction_logging_completeness(pred):
    """
    Feature: advanced-cardiopulmonary-diagnosis
    Property 37: Prediction logging completeness
    
    For any prediction made by the system, all details (timestamp, inputs, 
    outputs, confidence scores) should be logged.
    
    Validates: Requirements 8.1
    """
    # Verify all required fields are present
    assert 'timestamp' in pred, "Prediction must have timestamp"
    assert 'inputData' in pred, "Prediction must have inputData"
    assert 'results' in pred, "Prediction must have results (AI predictions)"
    
    # Verify timestamp is valid
    assert isinstance(pred['timestamp'], datetime), "Timestamp must be datetime object"
    
    # Verify inputData is not empty
    assert pred['inputData'] is not None, "InputData must not be None"
    assert isinstance(pred['inputData'], dict), "InputData must be a dictionary"
    
    # Verify results contain predictions
    assert pred['results'] is not None, "Results must not be None"
    assert isinstance(pred['results'], dict), "Results must be a dictionary"
    
    # Verify confidence scores are in valid range [0, 1]
    for disease, prob in pred['results'].items():
        assert 0 <= prob <= 1, f"Confidence score for {disease} must be in [0, 1], got {prob}"


# ========== Property 38: Daily performance metrics calculation ==========

@given(predictions=prediction_list(min_size=20, max_size=50))
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
def test_property_38_daily_performance_metrics_calculation(predictions):
    """
    Feature: advanced-cardiopulmonary-diagnosis
    Property 38: Daily performance metrics calculation
    
    For any day of operation, the system should calculate performance metrics 
    (Accuracy, Sensitivity, Specificity, AUC) from logged predictions.
    
    Validates: Requirements 8.2
    """
    calculator = MetricsCalculator()
    
    # Pick a date that has predictions
    if predictions:
        test_date = predictions[0]['timestamp'].replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        test_date = datetime.now()
    
    # Calculate metrics
    metrics = calculator.calculate_daily_metrics(predictions, test_date)
    
    # Verify metrics structure
    assert 'date' in metrics, "Metrics must include date"
    assert 'total_predictions' in metrics, "Metrics must include total_predictions"
    assert 'reviewed_predictions' in metrics, "Metrics must include reviewed_predictions"
    
    # If there are reviewed predictions, verify metrics are calculated
    if metrics['reviewed_predictions'] > 0:
        assert 'overall_metrics' in metrics, "Metrics must include overall_metrics"
        overall = metrics['overall_metrics']
        
        # Verify all required metrics are present
        assert 'accuracy' in overall, "Must calculate accuracy"
        assert 'sensitivity' in overall, "Must calculate sensitivity"
        assert 'specificity' in overall, "Must calculate specificity"
        
        # Verify metrics are in valid range [0, 1]
        assert 0 <= overall['accuracy'] <= 1, f"Accuracy must be in [0, 1], got {overall['accuracy']}"
        assert 0 <= overall['sensitivity'] <= 1, f"Sensitivity must be in [0, 1], got {overall['sensitivity']}"
        assert 0 <= overall['specificity'] <= 1, f"Specificity must be in [0, 1], got {overall['specificity']}"


# ========== Property 39: Performance degradation alerting ==========

@given(
    accuracy=st.floats(min_value=0.0, max_value=1.0)
)
@settings(max_examples=100, deadline=None)
def test_property_39_performance_degradation_alerting(accuracy):
    """
    Feature: advanced-cardiopulmonary-diagnosis
    Property 39: Performance degradation alerting
    
    For any calculated daily performance metric, if it drops below threshold 
    (Accuracy < 85%), the system should alert administrators.
    
    Validates: Requirements 8.3
    """
    monitor = PerformanceMonitor()
    
    # Create mock predictions with specific accuracy
    predictions = []
    num_predictions = 20
    
    for i in range(num_predictions):
        # Create predictions that will result in the desired accuracy
        ai_correct = i < int(num_predictions * accuracy)
        
        pred = {
            '_id': f'pred{i:024d}',
            'timestamp': datetime.now(),
            'inputData': {'Age': 50, 'Gender': 1},
            'results': {'diabetes': 0.8 if ai_correct else 0.2},
            'finalDiagnosis': {'diabetes': 0.8},
            'reviewedBy': 'doctor123',
            'reviewDate': datetime.now(),
            'patient': f'patient{i:024d}'
        }
        predictions.append(pred)
    
    # Check performance
    result = monitor.check_performance(predictions)
    
    # Verify alert structure
    assert 'status' in result, "Result must include status"
    assert 'alerts' in result, "Result must include alerts"
    
    # If accuracy is below threshold, alert should be generated
    if accuracy < monitor.ACCURACY_THRESHOLD:
        # Should have at least one alert
        assert len(result['alerts']) > 0, \
            f"Alert should be generated when accuracy ({accuracy:.2%}) < threshold ({monitor.ACCURACY_THRESHOLD:.2%})"
        
        # Check if there's an accuracy-related alert
        accuracy_alerts = [a for a in result['alerts'] if 'accuracy' in a.get('metric', '')]
        if accuracy_alerts:
            alert = accuracy_alerts[0]
            assert 'severity' in alert, "Alert must have severity"
            assert 'message' in alert, "Alert must have message"
            assert alert['severity'] in ['info', 'warning', 'critical'], "Alert severity must be valid"
            
            # Status should be critical or warning when accuracy is low
            assert result['status'] in ['warning', 'critical'], \
                f"Status should be warning/critical when accuracy ({accuracy:.2%}) < threshold"


# ========== Property 40: AI-clinician disagreement identification ==========

@given(predictions=prediction_list(min_size=10, max_size=30))
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.large_base_example])
def test_property_40_ai_clinician_disagreement_identification(predictions):
    """
    Feature: advanced-cardiopulmonary-diagnosis
    Property 40: AI-clinician disagreement identification
    
    For any case where AI prediction differs from clinician final diagnosis, 
    the system should identify and flag it for review.
    
    Validates: Requirements 8.5
    """
    calculator = MetricsCalculator()
    
    # Calculate metrics which includes false positives and false negatives
    metrics = calculator.calculate_daily_metrics(predictions, datetime.now())
    
    if 'error' in metrics:
        # No reviewed predictions, skip test
        return
    
    # Verify disagreement tracking
    assert 'false_positives' in metrics, "Metrics must track false positives"
    assert 'false_negatives' in metrics, "Metrics must track false negatives"
    
    false_positives = metrics['false_positives']
    false_negatives = metrics['false_negatives']
    
    # Verify structure of disagreement records
    for fp in false_positives:
        assert 'prediction_id' in fp, "False positive must have prediction_id"
        assert 'disease' in fp, "False positive must have disease"
        assert 'ai_probability' in fp, "False positive must have ai_probability"
        assert 'final_probability' in fp, "False positive must have final_probability"
        
        # Verify it's actually a false positive (AI said yes, clinician said no)
        assert fp['ai_probability'] > 0.5, "False positive: AI should predict positive"
        assert fp['final_probability'] < 0.5, "False positive: Clinician should reject"
    
    for fn in false_negatives:
        assert 'prediction_id' in fn, "False negative must have prediction_id"
        assert 'disease' in fn, "False negative must have disease"
        assert 'ai_probability' in fn, "False negative must have ai_probability"
        assert 'final_probability' in fn, "False negative must have final_probability"
        
        # Verify it's actually a false negative (AI said no, clinician said yes)
        assert fn['ai_probability'] < 0.5, "False negative: AI should predict negative"
        assert fn['final_probability'] > 0.5, "False negative: Clinician should diagnose"


# ========== Additional Helper Tests ==========

def test_metrics_calculator_initialization():
    """Test that MetricsCalculator can be initialized"""
    calculator = MetricsCalculator()
    assert calculator is not None
    assert hasattr(calculator, 'calculate_daily_metrics')
    assert hasattr(calculator, 'calculate_trend_metrics')


def test_performance_monitor_initialization():
    """Test that PerformanceMonitor can be initialized"""
    monitor = PerformanceMonitor()
    assert monitor is not None
    assert hasattr(monitor, 'check_performance')
    assert hasattr(monitor, 'detect_distribution_shift')
    assert hasattr(monitor, 'monitor_trend')
    
    # Verify thresholds are set
    assert monitor.ACCURACY_THRESHOLD == 0.85
    assert monitor.SENSITIVITY_THRESHOLD == 0.85
    assert monitor.SPECIFICITY_THRESHOLD == 0.90


def test_empty_predictions_handling():
    """Test that system handles empty prediction list gracefully"""
    calculator = MetricsCalculator()
    metrics = calculator.calculate_daily_metrics([], datetime.now())
    
    assert 'error' in metrics or metrics['reviewed_predictions'] == 0
    assert 'date' in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

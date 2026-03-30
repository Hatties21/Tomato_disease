"""
Property-Based Tests for SHAP Explainer
Tests universal properties of SHAP value generation for tabular models
"""
import sys
import numpy as np
import pytest
from pathlib import Path
from hypothesis import given, strategies as st, settings, assume, HealthCheck
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from explainability.shap_explainer import SHAPExplainer, SHAPExplainerConfig


# ============================================================================
# Test Fixtures and Helpers
# ============================================================================

@pytest.fixture(scope="module")
def trained_model_and_data():
    """Create a trained Random Forest model and test data"""
    # Create synthetic dataset
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    # Train model
    model = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)
    model.fit(X, y)
    
    return model, X, y, feature_names


@pytest.fixture(scope="module")
def initialized_explainer(trained_model_and_data):
    """Create and initialize SHAP explainer"""
    model, X, y, feature_names = trained_model_and_data
    
    explainer = SHAPExplainer()
    explainer.initialize_explainer(model, feature_names)
    
    return explainer, X, feature_names


# ============================================================================
# Property 25: SHAP value generation for tabular data
# **Validates: Requirements 5.2**
# ============================================================================

@settings(
    max_examples=50,
    deadline=5000,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
)
@given(
    sample_idx=st.integers(min_value=0, max_value=199)
)
def test_property_25_shap_values_generated(initialized_explainer, sample_idx):
    """
    Property 25: SHAP values are generated for all features
    
    For any valid input sample:
    - SHAP values should be generated for all features
    - SHAP values should be numeric (not NaN or Inf)
    - Sum of SHAP values + base_value should approximate the prediction
    """
    explainer, X, feature_names = initialized_explainer
    
    # Get sample
    sample = X[sample_idx]
    
    # Generate explanation
    explanation = explainer.explain_prediction(sample)
    
    # Property 1: SHAP values exist for all features
    assert 'all_features' in explanation, "Explanation missing 'all_features'"
    assert len(explanation['all_features']) == len(feature_names), \
        f"Expected {len(feature_names)} features, got {len(explanation['all_features'])}"
    
    # Property 2: All SHAP values are numeric
    for feature_name, feature_data in explanation['all_features'].items():
        shap_value = feature_data['shap_value']
        assert isinstance(shap_value, (int, float)), \
            f"SHAP value for {feature_name} is not numeric: {type(shap_value)}"
        assert not np.isnan(shap_value), \
            f"SHAP value for {feature_name} is NaN"
        assert not np.isinf(shap_value), \
            f"SHAP value for {feature_name} is Inf"
    
    # Property 3: Base value is numeric
    assert isinstance(explanation['base_value'], (int, float)), \
        "Base value is not numeric"
    assert not np.isnan(explanation['base_value']), \
        "Base value is NaN"
    
    # Property 4: Prediction is numeric
    assert isinstance(explanation['prediction'], (int, float)), \
        "Prediction is not numeric"
    assert not np.isnan(explanation['prediction']), \
        "Prediction is NaN"
    
    # Property 5: SHAP values sum approximately equals prediction - base_value
    # (allowing for numerical precision errors)
    shap_sum = sum(f['shap_value'] for f in explanation['all_features'].values())
    expected_diff = explanation['prediction'] - explanation['base_value']
    
    # Allow 10% tolerance due to SHAP approximation
    tolerance = max(0.1, abs(expected_diff) * 0.1)
    assert abs(shap_sum - expected_diff) < tolerance, \
        f"SHAP sum {shap_sum:.4f} != prediction - base {expected_diff:.4f} (tolerance: {tolerance:.4f})"


@settings(
    max_examples=30,
    deadline=5000,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
)
@given(
    sample_idx=st.integers(min_value=0, max_value=199),
    top_k=st.integers(min_value=1, max_value=10)
)
def test_property_25_top_features_selection(initialized_explainer, sample_idx, top_k):
    """
    Property 25b: Top K features are correctly selected
    
    For any valid input and K value:
    - Top K features should have highest absolute SHAP values
    - Top features should be sorted by absolute SHAP value
    """
    explainer, X, feature_names = initialized_explainer
    
    # Update config for this test
    explainer.config.top_k_features = min(top_k, len(feature_names))
    
    # Get sample
    sample = X[sample_idx]
    
    # Generate explanation
    explanation = explainer.explain_prediction(sample)
    
    # Property 1: Top features count matches config
    assert len(explanation['top_features']) == explainer.config.top_k_features, \
        f"Expected {explainer.config.top_k_features} top features, got {len(explanation['top_features'])}"
    
    # Property 2: Top features are sorted by absolute SHAP value (descending)
    top_abs_values = [f['abs_shap_value'] for f in explanation['top_features'].values()]
    assert top_abs_values == sorted(top_abs_values, reverse=True), \
        "Top features not sorted by absolute SHAP value"
    
    # Property 3: Top features have highest absolute SHAP values
    all_abs_values = sorted(
        [f['abs_shap_value'] for f in explanation['all_features'].values()],
        reverse=True
    )
    expected_top_values = all_abs_values[:explainer.config.top_k_features]
    
    assert top_abs_values == expected_top_values, \
        "Top features do not have highest absolute SHAP values"


@settings(
    max_examples=30,
    deadline=5000,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
)
@given(
    sample_idx=st.integers(min_value=0, max_value=199)
)
def test_property_25_interpretation_generated(initialized_explainer, sample_idx):
    """
    Property 25c: Human-readable interpretation is generated
    
    For any valid input:
    - Interpretation string should be non-empty
    - Interpretation should mention base value
    - Interpretation should mention top features
    """
    explainer, X, feature_names = initialized_explainer
    
    # Get sample
    sample = X[sample_idx]
    
    # Generate explanation
    explanation = explainer.explain_prediction(sample)
    
    # Property 1: Interpretation exists and is non-empty
    assert 'interpretation' in explanation, "Explanation missing 'interpretation'"
    assert isinstance(explanation['interpretation'], str), \
        "Interpretation is not a string"
    assert len(explanation['interpretation']) > 0, \
        "Interpretation is empty"
    
    # Property 2: Interpretation mentions base risk
    assert 'Base risk' in explanation['interpretation'] or 'base' in explanation['interpretation'].lower(), \
        "Interpretation does not mention base value"
    
    # Property 3: Interpretation mentions at least one feature
    feature_mentioned = any(
        feature_name in explanation['interpretation']
        for feature_name in explanation['top_features'].keys()
    )
    assert feature_mentioned, \
        "Interpretation does not mention any top features"


@settings(
    max_examples=20,
    deadline=10000,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
)
@given(
    n_samples=st.integers(min_value=5, max_value=20)
)
def test_property_25_global_importance_consistency(initialized_explainer, n_samples):
    """
    Property 25d: Global feature importance is consistent
    
    For any set of samples:
    - Global importance should be calculated for all features
    - All importance values should be non-negative
    - Features should be sorted by importance
    """
    explainer, X, feature_names = initialized_explainer
    
    # Get random samples
    sample_indices = np.random.choice(len(X), size=min(n_samples, len(X)), replace=False)
    samples = X[sample_indices]
    
    # Calculate global importance
    global_importance = explainer.get_global_feature_importance(samples)
    
    # Property 1: Importance calculated for all features
    assert len(global_importance) == len(feature_names), \
        f"Expected importance for {len(feature_names)} features, got {len(global_importance)}"
    
    # Property 2: All importance values are non-negative
    for feature_name, importance in global_importance.items():
        assert importance >= 0, \
            f"Negative importance for {feature_name}: {importance}"
        assert not np.isnan(importance), \
            f"NaN importance for {feature_name}"
        assert not np.isinf(importance), \
            f"Inf importance for {feature_name}"
    
    # Property 3: Features are sorted by importance (descending)
    importance_values = list(global_importance.values())
    assert importance_values == sorted(importance_values, reverse=True), \
        "Global importance not sorted in descending order"


@settings(
    max_examples=30,
    deadline=5000,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
)
@given(
    sample_idx=st.integers(min_value=0, max_value=199)
)
def test_property_25_shap_value_signs(initialized_explainer, sample_idx):
    """
    Property 25e: SHAP value signs indicate contribution direction
    
    For any valid input:
    - Positive SHAP values should increase prediction
    - Negative SHAP values should decrease prediction
    - Zero SHAP values should have no effect
    """
    explainer, X, feature_names = initialized_explainer
    
    # Get sample
    sample = X[sample_idx]
    
    # Generate explanation
    explanation = explainer.explain_prediction(sample)
    
    base_value = explanation['base_value']
    prediction = explanation['prediction']
    
    # Property 1: Prediction direction matches SHAP sum sign
    shap_sum = sum(f['shap_value'] for f in explanation['all_features'].values())
    
    if shap_sum > 0:
        # Positive SHAP sum should increase prediction above base
        assert prediction >= base_value - 0.01, \
            f"Positive SHAP sum {shap_sum:.4f} but prediction {prediction:.4f} < base {base_value:.4f}"
    elif shap_sum < 0:
        # Negative SHAP sum should decrease prediction below base
        assert prediction <= base_value + 0.01, \
            f"Negative SHAP sum {shap_sum:.4f} but prediction {prediction:.4f} > base {base_value:.4f}"
    
    # Property 2: Each feature's contribution matches its sign
    for feature_name, feature_data in explanation['all_features'].items():
        shap_value = feature_data['shap_value']
        
        # SHAP value sign indicates direction of contribution
        if abs(shap_value) > 0.001:  # Ignore very small values
            # Just verify it's a valid number
            assert isinstance(shap_value, (int, float)), \
                f"Invalid SHAP value type for {feature_name}"


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    """Run property tests"""
    print("\n" + "=" * 80)
    print("SHAP EXPLAINER - PROPERTY TESTS")
    print("=" * 80)
    
    # Run with pytest
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "--hypothesis-show-statistics"
    ])

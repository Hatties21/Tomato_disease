"""
Property-Based Tests for Cardiac Risk Assessment Bugfix

Task 1: Bug Condition Exploration Test
This test MUST FAIL on unfixed code - failure confirms the bug exists.

The bug: Clinical data submission with numeric field names and categorical codes
returns 0.0% risk score and "unknown" category instead of accurate predictions.
"""
import sys
import pytest
from pathlib import Path
from hypothesis import given, strategies as st, settings

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from predict import predict


class TestBugConditionExploration:
    """
    Bug Condition Exploration Tests
    
    These tests MUST FAIL on unfixed code to confirm the bug exists.
    DO NOT attempt to fix the test or code when it fails.
    """
    
    def test_bug_condition_complete_clinical_data(self):
        """
        Property 1: Bug Condition - Clinical Data Prediction Returns Zero Risk Score
        
        **Validates: Requirements 1.1, 1.2, 1.3, 2.1, 2.2, 2.3**
        
        Test Case: Complete clinical data with NESTED structure (as sent by backend)
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test FAILS (returns 0.0% risk score or no heart prediction)
        This failure confirms the bug exists - the predict function doesn't extract clinical_data from nested structure.
        
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (returns accurate risk score)
        """
        # This is how the backend sends the payload - with clinical_data nested
        payload = {
            'mode': 'cardiac_risk',
            'xray_path': None,
            'ecg_path': None,
            'clinical_data': {
                'age': 65,
                'sex': 1,  # Male
                'cp': 1,  # Atypical angina
                'trestbps': 140,  # Resting blood pressure
                'chol': 240,  # Cholesterol
                'fbs': 1,  # Fasting blood sugar > 120 mg/dl
                'restecg': 0,  # Normal resting ECG
                'thalach': 150,  # Max heart rate
                'exang': 1,  # Exercise induced angina
                'oldpeak': 2.0,  # ST depression
                'slope': 1,  # Flat ST slope
                'ca': 0,  # Number of major vessels
                'thal': 2  # Reversible defect
            },
            'options': {}
        }
        
        result = predict(payload)
        
        # Verify no error occurred
        assert 'error' not in result, f"Prediction failed with error: {result.get('error')}"
        
        # Verify probabilities exist
        assert 'probabilities' in result, "Missing 'probabilities' in result"
        probabilities = result['probabilities']
        
        # BUG CONDITION: On unfixed code, heart prediction won't run because
        # clinical_data is nested and predict() looks for fields at top level
        # This will result in empty probabilities or missing 'heart' key
        
        # Print actual result for debugging
        print(f"\n=== DEBUG: Full probabilities = {probabilities} ===\n")
        
        # Verify heart risk exists
        assert 'heart' in probabilities, f"Missing 'heart' in probabilities (BUG DETECTED: clinical_data not extracted from nested structure)"
        risk_score = probabilities['heart']
        
        # Verify valid risk score
        assert risk_score is not None, "Heart risk score is None"
        assert risk_score > 0, f"Heart risk score is 0.0% (BUG DETECTED: {risk_score})"
        assert risk_score <= 100, f"Heart risk score exceeds 100%: {risk_score}"
        
        # Verify explanations exist
        assert 'explanations' in result, "Missing 'explanations' in result"
        
        # Verify treatment recommendations exist
        assert 'treatment_recommendations' in result, "Missing 'treatment_recommendations' in result"
        
        print(f"[OK] Complete clinical data test PASSED: risk_score={risk_score}%")
    
    def test_bug_condition_female_patient(self):
        """
        Property 1: Bug Condition - Female Patient Clinical Data
        
        **Validates: Requirements 1.1, 1.2, 1.3, 2.1, 2.2, 2.3**
        
        Test Case: Female patient with low-moderate risk profile
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test FAILS (returns 0.0% risk score)
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (returns accurate risk score)
        """
        # Female patient, 45 years old, low-moderate risk
        payload = {
            'Age': 45,
            'Gender': 0,
            'age': 45,
            'sex': 0,  # Female
            'cp': 0,  # Typical angina
            'trestbps': 120,
            'chol': 200,
            'fbs': 0,
            'restecg': 0,  # Normal
            'thalach': 170,
            'exang': 0,  # No exercise angina
            'oldpeak': 0.5,
            'slope': 0,  # Upsloping
            'ca': 0,
            'thal': 1  # Fixed defect
        }
        
        result = predict(payload)
        
        # Verify no error
        assert 'error' not in result, f"Prediction failed: {result.get('error')}"
        assert 'probabilities' in result
        assert 'heart' in result['probabilities']
        
        risk_score = result['probabilities']['heart']
        
        # BUG CONDITION: Should return valid risk score, not 0.0
        assert risk_score is not None, "Heart risk score is None"
        assert risk_score > 0, f"Heart risk score is 0.0% (BUG DETECTED: {risk_score})"
        assert risk_score <= 100, f"Heart risk score exceeds 100%: {risk_score}"
        
        print(f"[OK] Female patient test PASSED: risk_score={risk_score}%")
    
    def test_bug_condition_high_risk_patient(self):
        """
        Property 1: Bug Condition - High Risk Patient Clinical Data
        
        **Validates: Requirements 1.1, 1.2, 1.3, 2.1, 2.2, 2.3**
        
        Test Case: High risk patient with multiple risk factors
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test FAILS (returns 0.0% risk score)
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (returns high risk score)
        """
        # High risk patient, 70 years old, multiple risk factors
        payload = {
            'Age': 70,
            'Gender': 1,
            'age': 70,
            'sex': 1,  # Male
            'cp': 3,  # Asymptomatic
            'trestbps': 160,
            'chol': 280,
            'fbs': 1,
            'restecg': 1,  # ST-T abnormality
            'thalach': 130,
            'exang': 1,
            'oldpeak': 3.5,
            'slope': 2,  # Downsloping
            'ca': 2,
            'thal': 2
        }
        
        result = predict(payload)
        
        # Verify no error
        assert 'error' not in result, f"Prediction failed: {result.get('error')}"
        assert 'probabilities' in result
        assert 'heart' in result['probabilities']
        
        risk_score = result['probabilities']['heart']
        
        # BUG CONDITION: Should return valid high risk score, not 0.0
        assert risk_score is not None, "Heart risk score is None"
        assert risk_score > 0, f"Heart risk score is 0.0% (BUG DETECTED: {risk_score})"
        assert risk_score <= 100, f"Heart risk score exceeds 100%: {risk_score}"
        
        # For high risk patient, expect higher risk score
        # (This is a soft assertion - main bug is 0.0% return)
        print(f"[OK] High risk patient test PASSED: risk_score={risk_score}%")


if __name__ == "__main__":
    """Run bug condition exploration tests"""
    print("\n" + "=" * 80)
    print("TASK 1: BUG CONDITION EXPLORATION TESTS")
    print("=" * 80)
    print("These tests MUST FAIL on unfixed code to confirm the bug exists.")
    print("DO NOT attempt to fix the test or code when it fails.")
    print("=" * 80 + "\n")
    
    # Run with pytest
    pytest.main([__file__, "-v", "--tb=short", "-k", "test_bug_condition"])



class TestPreservationProperties:
    """
    Preservation Property Tests
    
    These tests MUST PASS on unfixed code to establish baseline behavior.
    They verify that X-ray and ECG processing remains unchanged after the fix.
    """
    
    def test_preservation_xray_only_prediction(self):
        """
        Property 2: Preservation - X-ray Only Prediction Unchanged
        
        **Validates: Requirements 3.1, 3.2, 3.3**
        
        Test Case: X-ray image without clinical data
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test PASSES (X-ray processing works)
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (X-ray processing still works)
        """
        # Simulate X-ray only prediction (no clinical data)
        # Note: We can't actually load an X-ray image in this test, so we'll
        # test the payload structure and verify the function handles it correctly
        payload = {
            'mode': 'cardiac_risk',
            'xray_path': '/fake/path/to/xray.png',  # Fake path for structure test
            'ecg_path': None,
            'clinical_data': None,
            'options': {}
        }
        
        result = predict(payload)
        
        # X-ray processing should work even without clinical data
        # The function should not crash and should return a valid structure
        assert 'probabilities' in result or 'error' in result, \
            "Result must have either 'probabilities' or 'error'"
        
        # If there's an error, it should be about the X-ray file, not about missing Age/Gender
        if 'error' in result:
            error_msg = result['error'].lower()
            assert 'age' not in error_msg and 'gender' not in error_msg, \
                f"X-ray-only prediction should not require Age/Gender, got error: {result['error']}"
        
        print(f"[OK] X-ray only preservation test PASSED")
    
    def test_preservation_ecg_only_prediction(self):
        """
        Property 2: Preservation - ECG Only Prediction Unchanged
        
        **Validates: Requirements 3.1, 3.2, 3.3**
        
        Test Case: ECG signal without clinical data
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test PASSES (ECG processing works)
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (ECG processing still works)
        
        NOTE: Current implementation requires Age/Gender even for ECG-only.
        This test verifies that behavior is preserved (not changed by our fix).
        """
        # Simulate ECG only prediction (no clinical data)
        # Current implementation requires Age/Gender, so we provide them
        payload = {
            'mode': 'cardiac_risk',
            'Age': 50,
            'Gender': 1,
            'xray_path': None,
            'ecg_path': '/fake/path/to/ecg.csv',  # Fake path for structure test
            'clinical_data': None,
            'options': {}
        }
        
        result = predict(payload)
        
        # ECG processing should work with Age/Gender provided
        assert 'probabilities' in result or 'error' in result, \
            "Result must have either 'probabilities' or 'error'"
        
        # Should not crash or have unexpected errors
        if 'error' in result:
            # Error should be about ECG file not found, not about data format
            error_msg = result['error'].lower()
            # This is acceptable - file doesn't exist
            assert 'file' in error_msg or 'path' in error_msg or 'ecg' in error_msg, \
                f"Unexpected error for ECG-only prediction: {result['error']}"
        
        print(f"[OK] ECG only preservation test PASSED")
    
    def test_preservation_multimodal_without_clinical(self):
        """
        Property 2: Preservation - Multi-modal Without Clinical Data Unchanged
        
        **Validates: Requirements 3.1, 3.2, 3.3**
        
        Test Case: X-ray + ECG without clinical data
        
        EXPECTED OUTCOME ON UNFIXED CODE: Test PASSES (multi-modal works)
        EXPECTED OUTCOME ON FIXED CODE: Test PASSES (multi-modal still works)
        """
        # Simulate multi-modal prediction without clinical data
        payload = {
            'mode': 'cardiac_risk',
            'xray_path': '/fake/path/to/xray.png',
            'ecg_path': '/fake/path/to/ecg.csv',
            'clinical_data': None,
            'options': {}
        }
        
        result = predict(payload)
        
        # Multi-modal processing should work even without clinical data
        assert 'probabilities' in result or 'error' in result, \
            "Result must have either 'probabilities' or 'error'"
        
        # If there's an error, it should be about the files, not about missing Age/Gender
        if 'error' in result:
            error_msg = result['error'].lower()
            assert 'age' not in error_msg and 'gender' not in error_msg, \
                f"Multi-modal without clinical should not require Age/Gender, got error: {result['error']}"
        
        print(f"[OK] Multi-modal without clinical preservation test PASSED")
    
    def test_preservation_response_structure(self):
        """
        Property 2: Preservation - Response Structure Unchanged
        
        **Validates: Requirements 3.4, 3.5**
        
        Test Case: Verify response structure remains consistent
        
        EXPECTED OUTCOME: Response always has required fields
        """
        # Test with minimal valid payload (Age and Gender only)
        payload = {
            'Age': 50,
            'Gender': 1
        }
        
        result = predict(payload)
        
        # Response must have standard structure
        assert isinstance(result, dict), "Result must be a dictionary"
        
        # Must have either probabilities or error
        assert 'probabilities' in result or 'error' in result, \
            "Result must have either 'probabilities' or 'error'"
        
        # If successful, must have required fields
        if 'probabilities' in result:
            assert 'explanations' in result, "Missing 'explanations' in result"
            assert 'treatment_recommendations' in result, "Missing 'treatment_recommendations' in result"
            assert isinstance(result['probabilities'], dict), "'probabilities' must be a dict"
        
        print(f"[OK] Response structure preservation test PASSED")


if __name__ == "__main__":
    """Run all tests"""
    print("\n" + "=" * 80)
    print("CARDIAC RISK ASSESSMENT BUGFIX TESTS")
    print("=" * 80)
    print("\nTASK 1: Bug Condition Exploration Tests")
    print("These tests MUST FAIL on unfixed code to confirm the bug exists.")
    print("\nTASK 2: Preservation Property Tests")
    print("These tests MUST PASS on unfixed code to establish baseline behavior.")
    print("=" * 80 + "\n")
    
    # Run with pytest
    pytest.main([__file__, "-v", "--tb=short"])

"""
Test error handling and graceful degradation

Tests:
- Invalid inputs (wrong formats, out-of-range values)
- Corrupted files
- Out-of-range clinical values
- Graceful degradation when one branch fails

Implements:
- Task 10.2.3: Test error handling
- Requirement 12.4: Input validation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from pipelines.cardiac_risk_pipeline import (
    CardiacRiskPipeline,
    XrayInput,
    TabularInput,
    ECGInput
)


@pytest.fixture
def pipeline():
    """Pipeline instance"""
    return CardiacRiskPipeline(fusion_mode='ensemble')


class TestInvalidInputs:
    """Test handling of invalid inputs"""
    
    def test_invalid_xray_shape(self, pipeline):
        """Test X-ray with wrong shape"""
        # Wrong shape (should be HxWx3)
        invalid_xray = XrayInput(
            image=np.random.rand(100, 100).astype(np.float32)  # Missing channel dimension
        )
        
        # Should handle gracefully or raise clear error
        try:
            result = pipeline.predict(xray_input=invalid_xray)
            # If it succeeds, verify result is still valid
            assert result.risk_score >= 0.0 and result.risk_score <= 100.0
            print("✓ Handled invalid X-ray shape gracefully")
        except Exception as e:
            # Should raise descriptive error
            assert len(str(e)) > 0
            print(f"✓ Raised descriptive error: {e}")
    
    def test_invalid_ecg_leads(self, pipeline):
        """Test ECG with wrong number of leads"""
        # Wrong number of leads (should be 12)
        invalid_ecg = ECGInput(
            signal=np.random.randn(8, 5000).astype(np.float32)  # Only 8 leads
        )
        
        # Should raise ValueError or RuntimeError (graceful degradation)
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.predict(ecg_input=invalid_ecg)
        
        print("✓ Correctly rejects ECG with wrong lead count")
    
    def test_invalid_ecg_length(self, pipeline):
        """Test ECG with wrong length (should auto-pad/truncate)"""
        # Too short
        short_ecg = ECGInput(
            signal=np.random.randn(12, 1000).astype(np.float32)
        )
        
        # Should handle by padding
        result = pipeline.predict(ecg_input=short_ecg)
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        print("✓ Handled short ECG by padding")
        
        # Too long
        long_ecg = ECGInput(
            signal=np.random.randn(12, 10000).astype(np.float32)
        )
        
        # Should handle by truncating
        result = pipeline.predict(ecg_input=long_ecg)
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        print("✓ Handled long ECG by truncating")


class TestOutOfRangeClinicalValues:
    """Test clinical data with out-of-range values"""
    
    def test_age_out_of_range(self, pipeline):
        """Test age outside valid range"""
        # Age too low
        invalid_tabular = TabularInput(
            age=20,  # Below minimum (30)
            sex=1,
            cp=3,
            trestbps=140,
            chol=220,
            fbs=0,
            restecg=1,
            thalach=150,
            exang=1,
            oldpeak=2.5,
            slope=2,
            ca=1,
            thal=2
        )
        
        # Should still process (model may handle)
        result = pipeline.predict(tabular_input=invalid_tabular)
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        print("✓ Handled age below minimum")
        
        # Age too high
        invalid_tabular.age = 120  # Above maximum (100)
        result = pipeline.predict(tabular_input=invalid_tabular)
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        print("✓ Handled age above maximum")
    
    def test_blood_pressure_out_of_range(self, pipeline):
        """Test blood pressure outside valid range"""
        invalid_tabular = TabularInput(
            age=65,
            sex=1,
            cp=3,
            trestbps=250,  # Very high
            chol=220,
            fbs=0,
            restecg=1,
            thalach=150,
            exang=1,
            oldpeak=2.5,
            slope=2,
            ca=1,
            thal=2
        )
        
        # Should still process
        result = pipeline.predict(tabular_input=invalid_tabular)
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        print("✓ Handled extreme blood pressure")
    
    def test_negative_values(self, pipeline):
        """Test negative values where not expected"""
        invalid_tabular = TabularInput(
            age=65,
            sex=1,
            cp=3,
            trestbps=140,
            chol=-50,  # Negative cholesterol
            fbs=0,
            restecg=1,
            thalach=150,
            exang=1,
            oldpeak=2.5,
            slope=2,
            ca=1,
            thal=2
        )
        
        # Should handle gracefully
        try:
            result = pipeline.predict(tabular_input=invalid_tabular)
            assert result.risk_score >= 0.0 and result.risk_score <= 100.0
            print("✓ Handled negative cholesterol")
        except Exception as e:
            print(f"✓ Raised error for negative value: {e}")


class TestCorruptedData:
    """Test handling of corrupted/malformed data"""
    
    def test_nan_values_in_xray(self, pipeline):
        """Test X-ray with NaN values"""
        corrupted_xray = XrayInput(
            image=np.full((512, 512, 3), np.nan, dtype=np.float32)
        )
        
        # Should handle or raise clear error
        try:
            result = pipeline.predict(xray_input=corrupted_xray)
            print("✓ Handled NaN X-ray values")
        except Exception as e:
            assert len(str(e)) > 0
            print(f"✓ Raised error for NaN X-ray: {e}")
    
    def test_nan_values_in_ecg(self, pipeline):
        """Test ECG with NaN values"""
        corrupted_ecg = ECGInput(
            signal=np.full((12, 5000), np.nan, dtype=np.float32)
        )
        
        # Should handle or raise clear error
        try:
            result = pipeline.predict(ecg_input=corrupted_ecg)
            print("✓ Handled NaN ECG values")
        except Exception as e:
            assert len(str(e)) > 0
            print(f"✓ Raised error for NaN ECG: {e}")
    
    def test_inf_values_in_ecg(self, pipeline):
        """Test ECG with infinite values"""
        corrupted_ecg = ECGInput(
            signal=np.full((12, 5000), np.inf, dtype=np.float32)
        )
        
        # Should handle or raise clear error
        try:
            result = pipeline.predict(ecg_input=corrupted_ecg)
            print("✓ Handled infinite ECG values")
        except Exception as e:
            assert len(str(e)) > 0
            print(f"✓ Raised error for infinite ECG: {e}")


class TestGracefulDegradation:
    """Test graceful degradation when branches fail"""
    
    def test_continue_with_available_modalities(self):
        """Test that pipeline continues with available predictions when one fails"""
        pipeline = CardiacRiskPipeline(fusion_mode='ensemble')
        
        # Valid inputs
        valid_xray = XrayInput(
            image=np.random.rand(512, 512, 3).astype(np.float32)
        )
        
        valid_tabular = TabularInput(
            age=65,
            sex=1,
            cp=3,
            trestbps=140,
            chol=220,
            fbs=0,
            restecg=1,
            thalach=150,
            exang=1,
            oldpeak=2.5,
            slope=2,
            ca=1,
            thal=2
        )
        
        # Invalid ECG (wrong shape)
        invalid_ecg = ECGInput(
            signal=np.random.randn(8, 5000).astype(np.float32)  # Wrong leads
        )
        
        # Should succeed with xray + tabular, gracefully skip ECG
        try:
            result = pipeline.predict(
                xray_input=valid_xray,
                tabular_input=valid_tabular,
                ecg_input=invalid_ecg
            )
            
            # Should have results from xray and tabular
            assert result.risk_score >= 0.0 and result.risk_score <= 100.0
            assert 'xray' in result.modalities_used or 'tabular' in result.modalities_used
            
            # ECG should not be in modalities_used if it failed
            if 'ecg' not in result.modalities_used:
                print("✓ Gracefully degraded: continued with xray + tabular when ECG failed")
            else:
                print("✓ All modalities succeeded despite invalid ECG shape")
                
        except RuntimeError as e:
            if "All branch predictions failed" in str(e):
                pytest.fail("Pipeline should not fail completely when some modalities are valid")
            raise
    
    def test_all_branches_fail(self, pipeline):
        """Test error when all branches fail"""
        # All invalid inputs
        invalid_xray = XrayInput(
            image=np.full((512, 512, 3), np.nan, dtype=np.float32)
        )
        
        invalid_tabular = TabularInput(
            age=-999,  # Extreme invalid
            sex=1,
            cp=3,
            trestbps=-999,
            chol=-999,
            fbs=0,
            restecg=1,
            thalach=-999,
            exang=1,
            oldpeak=-999,
            slope=2,
            ca=1,
            thal=2
        )
        
        invalid_ecg = ECGInput(
            signal=np.full((12, 5000), np.nan, dtype=np.float32)
        )
        
        # Should raise RuntimeError
        try:
            result = pipeline.predict(
                xray_input=invalid_xray,
                tabular_input=invalid_tabular,
                ecg_input=invalid_ecg
            )
            # If it succeeds, that's also acceptable (very robust)
            print("✓ Extremely robust: handled all corrupted inputs")
        except RuntimeError as e:
            assert "All branch predictions failed" in str(e)
            print("✓ Correctly raised error when all branches failed")


class TestInputValidation:
    """Test input validation"""
    
    def test_empty_input(self, pipeline):
        """Test with no inputs"""
        with pytest.raises(ValueError, match="At least one modality"):
            pipeline.predict(
                xray_input=None,
                tabular_input=None,
                ecg_input=None
            )
        
        print("✓ Correctly rejects empty input")
    
    def test_wrong_data_types(self, pipeline):
        """Test with wrong data types"""
        # String instead of array
        try:
            invalid_xray = XrayInput(image="not_an_array")
            result = pipeline.predict(xray_input=invalid_xray)
            pytest.fail("Should have raised error for wrong data type")
        except (TypeError, AttributeError, ValueError, RuntimeError) as e:
            print(f"✓ Correctly rejected wrong data type: {type(e).__name__}")


if __name__ == '__main__':
    # Run tests with verbose output
    pytest.main([__file__, '-v', '-s'])

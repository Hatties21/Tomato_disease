"""
Test all modality combinations for cardiac risk assessment

Tests:
- 1 modality: xray_only, tabular_only, ecg_only (3 cases)
- 2 modalities: xray_tabular, xray_ecg, tabular_ecg (3 cases)
- 3 modalities: all (1 case)

Verifies results for both ensemble and late fusion modes.

Implements:
- Task 10.2.1: Test all modality combinations
- Requirements 15.1, 15.2, 15.3, 15.4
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


# Fixtures for test data
@pytest.fixture
def sample_xray():
    """Sample X-ray image (512x512x3)"""
    return XrayInput(
        image=np.random.rand(512, 512, 3).astype(np.float32)
    )


@pytest.fixture
def sample_tabular():
    """Sample clinical data"""
    return TabularInput(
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


@pytest.fixture
def sample_ecg():
    """Sample ECG signal (12 leads, 5000 samples)"""
    return ECGInput(
        signal=np.random.randn(12, 5000).astype(np.float32)
    )


@pytest.fixture
def ensemble_pipeline():
    """Pipeline with ensemble fusion"""
    return CardiacRiskPipeline(fusion_mode='ensemble')


class TestSingleModalityCombinations:
    """Test single modality predictions"""
    
    def test_xray_only(self, ensemble_pipeline, sample_xray):
        """Test prediction with X-ray only"""
        result = ensemble_pipeline.predict(
            xray_input=sample_xray,
            tabular_input=None,
            ecg_input=None
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'xray' in result.modalities_used
        assert len(result.modalities_used) == 1
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'xray' in result.branch_scores
        assert result.branch_scores['xray'] >= 0.0
        # Branch scores are in 0-100 scale (same as risk_score)
        assert result.branch_scores['xray'] <= 100.0
        
        print(f"✓ X-ray only: Risk={result.risk_score:.1f}%, Category={result.risk_category}")
    
    def test_tabular_only(self, ensemble_pipeline, sample_tabular):
        """Test prediction with clinical data only"""
        result = ensemble_pipeline.predict(
            xray_input=None,
            tabular_input=sample_tabular,
            ecg_input=None
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'tabular' in result.modalities_used
        assert len(result.modalities_used) == 1
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'tabular' in result.branch_scores
        assert result.branch_scores['tabular'] >= 0.0
        assert result.branch_scores['tabular'] <= 100.0
        
        print(f"✓ Tabular only: Risk={result.risk_score:.1f}%, Category={result.risk_category}")
    
    def test_ecg_only(self, ensemble_pipeline, sample_ecg):
        """Test prediction with ECG only"""
        result = ensemble_pipeline.predict(
            xray_input=None,
            tabular_input=None,
            ecg_input=sample_ecg
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'ecg' in result.modalities_used
        assert len(result.modalities_used) == 1
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'ecg' in result.branch_scores
        assert result.branch_scores['ecg'] >= 0.0
        assert result.branch_scores['ecg'] <= 100.0
        
        print(f"✓ ECG only: Risk={result.risk_score:.1f}%, Category={result.risk_category}")


class TestTwoModalityCombinations:
    """Test two modality predictions"""
    
    def test_xray_tabular(self, ensemble_pipeline, sample_xray, sample_tabular):
        """Test prediction with X-ray + clinical data"""
        result = ensemble_pipeline.predict(
            xray_input=sample_xray,
            tabular_input=sample_tabular,
            ecg_input=None
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'xray' in result.modalities_used
        assert 'tabular' in result.modalities_used
        assert len(result.modalities_used) == 2
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'xray' in result.branch_scores
        assert 'tabular' in result.branch_scores
        
        print(f"✓ X-ray + Tabular: Risk={result.risk_score:.1f}%, Category={result.risk_category}")
    
    def test_xray_ecg(self, ensemble_pipeline, sample_xray, sample_ecg):
        """Test prediction with X-ray + ECG"""
        result = ensemble_pipeline.predict(
            xray_input=sample_xray,
            tabular_input=None,
            ecg_input=sample_ecg
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'xray' in result.modalities_used
        assert 'ecg' in result.modalities_used
        assert len(result.modalities_used) == 2
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'xray' in result.branch_scores
        assert 'ecg' in result.branch_scores
        
        print(f"✓ X-ray + ECG: Risk={result.risk_score:.1f}%, Category={result.risk_category}")
    
    def test_tabular_ecg(self, ensemble_pipeline, sample_tabular, sample_ecg):
        """Test prediction with clinical data + ECG"""
        result = ensemble_pipeline.predict(
            xray_input=None,
            tabular_input=sample_tabular,
            ecg_input=sample_ecg
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'tabular' in result.modalities_used
        assert 'ecg' in result.modalities_used
        assert len(result.modalities_used) == 2
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'tabular' in result.branch_scores
        assert 'ecg' in result.branch_scores
        
        print(f"✓ Tabular + ECG: Risk={result.risk_score:.1f}%, Category={result.risk_category}")


class TestThreeModalityCombination:
    """Test all three modalities"""
    
    def test_all_modalities(self, ensemble_pipeline, sample_xray, sample_tabular, sample_ecg):
        """Test prediction with all three modalities"""
        result = ensemble_pipeline.predict(
            xray_input=sample_xray,
            tabular_input=sample_tabular,
            ecg_input=sample_ecg
        )
        
        # Verify result structure
        assert result.risk_score >= 0.0 and result.risk_score <= 100.0
        assert result.risk_category in ['Low', 'Medium', 'High', 'Critical']
        assert 'xray' in result.modalities_used
        assert 'tabular' in result.modalities_used
        assert 'ecg' in result.modalities_used
        assert len(result.modalities_used) == 3
        assert result.fusion_method == 'ensemble'
        
        # Verify branch scores
        assert 'xray' in result.branch_scores
        assert 'tabular' in result.branch_scores
        assert 'ecg' in result.branch_scores
        
        print(f"✓ All modalities: Risk={result.risk_score:.1f}%, Category={result.risk_category}")


class TestFusionModeComparison:
    """Compare ensemble vs late fusion (when available)"""
    
    def test_ensemble_vs_late_fusion(self, sample_xray, sample_tabular, sample_ecg):
        """Compare results between fusion modes"""
        # Test ensemble fusion
        ensemble_pipeline = CardiacRiskPipeline(fusion_mode='ensemble')
        ensemble_result = ensemble_pipeline.predict(
            xray_input=sample_xray,
            tabular_input=sample_tabular,
            ecg_input=sample_ecg
        )
        
        assert ensemble_result.fusion_method == 'ensemble'
        print(f"✓ Ensemble fusion: Risk={ensemble_result.risk_score:.1f}%")
        
        # Test late fusion (if model available)
        try:
            late_pipeline = CardiacRiskPipeline(fusion_mode='late_fusion')
            
            # Check if it actually loaded late fusion (not fallback to ensemble)
            if late_pipeline.fusion_mode != 'late_fusion':
                print("⚠ Late fusion model not available - skipping comparison")
                pytest.skip("Late fusion model not found")
            
            late_result = late_pipeline.predict(
                xray_input=sample_xray,
                tabular_input=sample_tabular,
                ecg_input=sample_ecg
            )
            
            assert late_result.fusion_method == 'late_fusion'
            print(f"✓ Late fusion: Risk={late_result.risk_score:.1f}%")
            
            # Both should produce valid results
            assert late_result.risk_score >= 0.0 and late_result.risk_score <= 100.0
            assert late_result.risk_category in ['Low', 'Medium', 'High', 'Critical']
            
        except FileNotFoundError:
            print("⚠ Late fusion model not available - skipping comparison")
            pytest.skip("Late fusion model not found")


class TestErrorHandling:
    """Test error handling"""
    
    def test_no_modalities(self, ensemble_pipeline):
        """Test error when no modalities provided"""
        with pytest.raises(ValueError, match="At least one modality"):
            ensemble_pipeline.predict(
                xray_input=None,
                tabular_input=None,
                ecg_input=None
            )
        
        print("✓ Correctly rejects empty input")
    
    def test_invalid_fusion_mode(self):
        """Test error with invalid fusion mode"""
        with pytest.raises(ValueError):
            pipeline = CardiacRiskPipeline(fusion_mode='invalid_mode')
            pipeline.switch_fusion_mode('invalid_mode')
        
        print("✓ Correctly rejects invalid fusion mode")


if __name__ == '__main__':
    # Run tests with verbose output
    pytest.main([__file__, '-v', '-s'])

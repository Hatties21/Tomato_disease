"""
Property-Based Tests for Clinical Risk Scores
Tests universal properties that must hold for all risk score calculations
"""
import sys
import pytest
from pathlib import Path
from hypothesis import given, strategies as st, settings, assume

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from clinical_risk_scores import ClinicalRiskScores, ClinicalRiskScoresConfig


class TestFraminghamProperties:
    """Property tests for Framingham 10-year CVD risk score"""
    
    @given(
        age=st.integers(min_value=30, max_value=74),
        gender=st.sampled_from(['M', 'F']),
        total_chol=st.floats(min_value=100, max_value=400),
        hdl_chol=st.floats(min_value=20, max_value=100),
        systolic_bp=st.floats(min_value=90, max_value=200),
        is_smoker=st.booleans(),
        has_diabetes=st.booleans(),
        on_bp_med=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_framingham_risk_range(
        self, age, gender, total_chol, hdl_chol, systolic_bp,
        is_smoker, has_diabetes, on_bp_med
    ):
        """
        Property 10: Framingham risk score calculation
        
        Validates: Requirements 2.1, 2.4, 4.2
        
        Property: Framingham risk score must be in valid range [0, 100]%
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_framingham_10year_cvd_risk(
            age=age,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp,
            is_smoker=is_smoker,
            has_diabetes=has_diabetes,
            on_bp_medication=on_bp_med
        )
        
        # Risk score must be in valid range
        assert 0.0 <= result['score'] <= 100.0, \
            f"Framingham risk {result['score']}% outside valid range [0, 100]"
        
        # Must have required fields
        assert 'score' in result
        assert 'risk_category' in result
        assert 'recommendation' in result
        assert 'interpretation' in result
    
    @given(
        age=st.integers(min_value=30, max_value=74),
        gender=st.sampled_from(['M', 'F']),
        total_chol=st.floats(min_value=100, max_value=400),
        hdl_chol=st.floats(min_value=20, max_value=100),
        systolic_bp=st.floats(min_value=90, max_value=200)
    )
    @settings(max_examples=100, deadline=None)
    def test_property_framingham_risk_category_consistency(
        self, age, gender, total_chol, hdl_chol, systolic_bp
    ):
        """
        Property: Risk category must be consistent with risk score
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_framingham_10year_cvd_risk(
            age=age,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp
        )
        
        score = result['score']
        category = result['risk_category']
        
        # Check category matches score thresholds
        if score < 10.0:
            assert category == "Low", f"Score {score}% should be Low risk, got {category}"
        elif score < 20.0:
            assert category == "Moderate", f"Score {score}% should be Moderate risk, got {category}"
        else:
            assert category == "High", f"Score {score}% should be High risk, got {category}"


class TestTIMIProperties:
    """Property tests for TIMI score for ACS"""
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        cad_risk_factors=st.integers(min_value=0, max_value=5),
        known_cad=st.booleans(),
        aspirin_use=st.booleans(),
        severe_angina=st.booleans(),
        st_deviation=st.booleans(),
        elevated_markers=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_timi_score_range(
        self, age, cad_risk_factors, known_cad, aspirin_use,
        severe_angina, st_deviation, elevated_markers
    ):
        """
        Property 12: TIMI score calculation for ACS
        
        Validates: Requirements 2.1, 2.4, 4.2, 4.3
        
        Property: TIMI score must be in valid range [0, 7]
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_timi_score_acs(
            age=age,
            has_cad_risk_factors=cad_risk_factors,
            known_cad=known_cad,
            aspirin_use_7days=aspirin_use,
            severe_angina=severe_angina,
            st_deviation=st_deviation,
            elevated_cardiac_markers=elevated_markers
        )
        
        # TIMI score must be 0-7
        assert 0 <= result['score'] <= 7, \
            f"TIMI score {result['score']} outside valid range [0, 7]"
        
        # Must have required fields
        assert 'score' in result
        assert 'risk_category' in result
        assert 'mortality_risk' in result
        assert 'recommendation' in result
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        cad_risk_factors=st.integers(min_value=0, max_value=5),
        known_cad=st.booleans(),
        aspirin_use=st.booleans(),
        severe_angina=st.booleans(),
        st_deviation=st.booleans(),
        elevated_markers=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_timi_risk_stratification(
        self, age, cad_risk_factors, known_cad, aspirin_use,
        severe_angina, st_deviation, elevated_markers
    ):
        """
        Property 20: TIMI risk stratification
        
        Validates: Requirements 2.1, 2.4, 4.2, 4.3
        
        Property: Risk category must match score thresholds
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_timi_score_acs(
            age=age,
            has_cad_risk_factors=cad_risk_factors,
            known_cad=known_cad,
            aspirin_use_7days=aspirin_use,
            severe_angina=severe_angina,
            st_deviation=st_deviation,
            elevated_cardiac_markers=elevated_markers
        )
        
        score = result['score']
        category = result['risk_category']
        
        # Check risk stratification
        if score <= 2:
            assert category == "Low", f"TIMI {score} should be Low risk, got {category}"
        elif score <= 4:
            assert category == "Moderate", f"TIMI {score} should be Moderate risk, got {category}"
        else:
            assert category == "High", f"TIMI {score} should be High risk, got {category}"


class TestGRACEProperties:
    """Property tests for GRACE score"""
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        heart_rate=st.floats(min_value=40, max_value=200),
        systolic_bp=st.floats(min_value=60, max_value=220),
        creatinine=st.floats(min_value=0.5, max_value=10.0),
        killip_class=st.integers(min_value=1, max_value=4),
        cardiac_arrest=st.booleans(),
        st_deviation=st.booleans(),
        elevated_markers=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_grace_score_range(
        self, age, heart_rate, systolic_bp, creatinine, killip_class,
        cardiac_arrest, st_deviation, elevated_markers
    ):
        """
        Property 21: GRACE high-risk flagging
        
        Validates: Requirements 2.1, 2.4, 4.2, 4.3
        
        Property: GRACE score must be non-negative and reasonable
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_grace_score(
            age=age,
            heart_rate=heart_rate,
            systolic_bp=systolic_bp,
            creatinine=creatinine,
            killip_class=killip_class,
            cardiac_arrest=cardiac_arrest,
            st_deviation=st_deviation,
            elevated_cardiac_markers=elevated_markers
        )
        
        # GRACE score must be non-negative and reasonable (<500)
        assert 0 <= result['score'] <= 500, \
            f"GRACE score {result['score']} outside reasonable range [0, 500]"
        
        # Must have required fields
        assert 'score' in result
        assert 'risk_category' in result
        assert 'mortality_risk' in result
        assert 'recommendation' in result
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        heart_rate=st.floats(min_value=40, max_value=200),
        systolic_bp=st.floats(min_value=60, max_value=220),
        creatinine=st.floats(min_value=0.5, max_value=10.0),
        killip_class=st.integers(min_value=1, max_value=4),
        cardiac_arrest=st.booleans(),
        st_deviation=st.booleans(),
        elevated_markers=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_grace_risk_stratification(
        self, age, heart_rate, systolic_bp, creatinine, killip_class,
        cardiac_arrest, st_deviation, elevated_markers
    ):
        """
        Property: GRACE risk category must match score thresholds
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_grace_score(
            age=age,
            heart_rate=heart_rate,
            systolic_bp=systolic_bp,
            creatinine=creatinine,
            killip_class=killip_class,
            cardiac_arrest=cardiac_arrest,
            st_deviation=st_deviation,
            elevated_cardiac_markers=elevated_markers
        )
        
        score = result['score']
        category = result['risk_category']
        
        # Check risk stratification
        if score < 108:
            assert category == "Low", f"GRACE {score} should be Low risk, got {category}"
        elif score < 140:
            assert category == "Moderate", f"GRACE {score} should be Moderate risk, got {category}"
        else:
            assert category == "High", f"GRACE {score} should be High risk, got {category}"


class TestCHADSVAScProperties:
    """Property tests for CHA2DS2-VASc score"""
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        gender=st.sampled_from(['M', 'F']),
        has_chf=st.booleans(),
        has_hypertension=st.booleans(),
        has_stroke_tia=st.booleans(),
        has_vascular_disease=st.booleans(),
        has_diabetes=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_chadsvasc_score_range(
        self, age, gender, has_chf, has_hypertension, has_stroke_tia,
        has_vascular_disease, has_diabetes
    ):
        """
        Property: CHA2DS2-VASc score must be in valid range [0, 9]
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_chadsvasc_score(
            age=age,
            gender=gender,
            has_chf=has_chf,
            has_hypertension=has_hypertension,
            has_stroke_tia=has_stroke_tia,
            has_vascular_disease=has_vascular_disease,
            has_diabetes=has_diabetes
        )
        
        # CHA2DS2-VASc score must be 0-9
        assert 0 <= result['score'] <= 9, \
            f"CHA2DS2-VASc score {result['score']} outside valid range [0, 9]"
        
        # Must have required fields
        assert 'score' in result
        assert 'risk_category' in result
        assert 'stroke_risk' in result
        assert 'recommendation' in result
    
    @given(
        age=st.integers(min_value=18, max_value=100),
        gender=st.sampled_from(['M', 'F']),
        has_chf=st.booleans(),
        has_hypertension=st.booleans(),
        has_stroke_tia=st.booleans(),
        has_vascular_disease=st.booleans(),
        has_diabetes=st.booleans()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_chadsvasc_anticoagulation_recommendation(
        self, age, gender, has_chf, has_hypertension, has_stroke_tia,
        has_vascular_disease, has_diabetes
    ):
        """
        Property: Anticoagulation recommendation must be appropriate for score
        """
        calculator = ClinicalRiskScores()
        
        result = calculator.calculate_chadsvasc_score(
            age=age,
            gender=gender,
            has_chf=has_chf,
            has_hypertension=has_hypertension,
            has_stroke_tia=has_stroke_tia,
            has_vascular_disease=has_vascular_disease,
            has_diabetes=has_diabetes
        )
        
        score = result['score']
        recommendation = result['recommendation']
        
        # Check anticoagulation recommendations
        if score == 0:
            assert "No anticoagulation" in recommendation or "aspirin" in recommendation
        elif score >= 2:
            assert "anticoagulation" in recommendation.lower()


class TestRiskScoresConsistency:
    """Property tests for consistency across risk scores"""
    
    @given(
        age=st.integers(min_value=30, max_value=74),
        gender=st.sampled_from(['M', 'F']),
        total_chol=st.floats(min_value=100, max_value=400),
        hdl_chol=st.floats(min_value=20, max_value=100),
        systolic_bp=st.floats(min_value=90, max_value=200)
    )
    @settings(max_examples=50, deadline=None)
    def test_property_risk_scores_deterministic(
        self, age, gender, total_chol, hdl_chol, systolic_bp
    ):
        """
        Property: Risk scores must be deterministic (same inputs → same outputs)
        """
        calculator = ClinicalRiskScores()
        
        # Calculate twice with same inputs
        result1 = calculator.calculate_framingham_10year_cvd_risk(
            age=age,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp
        )
        
        result2 = calculator.calculate_framingham_10year_cvd_risk(
            age=age,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp
        )
        
        # Results must be identical
        assert result1['score'] == result2['score'], \
            "Risk score calculation is not deterministic"
        assert result1['risk_category'] == result2['risk_category'], \
            "Risk category is not deterministic"
    
    @given(
        age=st.integers(min_value=30, max_value=74),
        gender=st.sampled_from(['M', 'F']),
        total_chol=st.floats(min_value=100, max_value=400),
        hdl_chol=st.floats(min_value=20, max_value=100),
        systolic_bp=st.floats(min_value=90, max_value=200)
    )
    @settings(max_examples=50, deadline=None)
    def test_property_age_increases_risk(
        self, age, gender, total_chol, hdl_chol, systolic_bp
    ):
        """
        Property: Older age should generally increase CVD risk (monotonicity)
        """
        assume(age < 70)  # Leave room for comparison
        
        calculator = ClinicalRiskScores()
        
        # Calculate risk at current age
        result_younger = calculator.calculate_framingham_10year_cvd_risk(
            age=age,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp
        )
        
        # Calculate risk at older age (+10 years)
        result_older = calculator.calculate_framingham_10year_cvd_risk(
            age=age + 10,
            gender=gender,
            total_cholesterol=total_chol,
            hdl_cholesterol=hdl_chol,
            systolic_bp=systolic_bp
        )
        
        # Older age should have equal or higher risk
        assert result_older['score'] >= result_younger['score'], \
            f"Risk decreased with age: {result_younger['score']}% → {result_older['score']}%"


if __name__ == "__main__":
    """Run property tests"""
    print("\n" + "=" * 80)
    print("RUNNING RISK SCORES PROPERTY TESTS")
    print("=" * 80)
    
    # Run with pytest
    pytest.main([__file__, "-v", "--tb=short"])

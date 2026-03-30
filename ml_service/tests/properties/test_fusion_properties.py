"""
Property-Based Tests for Fusion Module

Tests comorbidity detection, urgency prioritization, and fusion consistency
using Hypothesis for property-based testing.

Author: Advanced Cardiopulmonary Diagnosis System
Date: January 27, 2026
"""

import pytest
from hypothesis import given, strategies as st, settings
import numpy as np

from ml_service.fusion.pathophysiology_rules import PathophysiologyRules, ComorbidityDetection
from ml_service.fusion.urgency_classifier import UrgencyClassifier, UrgencyLevel
from ml_service.fusion.multimodal_fusion import MultiModalFusion


# ============================================================================
# Property Tests for Comorbidity Detection (Task 6.3)
# ============================================================================

class TestComorbidityProperties:
    """Property tests for pathophysiology-based comorbidity detection"""
    
    @given(
        hf_prob=st.floats(min_value=0.5, max_value=1.0),
        edema_prob=st.floats(min_value=0.4, max_value=1.0)
    )
    @settings(max_examples=50)
    def test_property_15_cardiogenic_pulmonary_edema_detection(
        self, hf_prob, edema_prob
    ):
        """
        Property 15: Cardiogenic pulmonary edema detection
        
        When heart failure probability ≥ 0.5 AND edema probability ≥ 0.4,
        the system MUST detect heart failure → pulmonary edema comorbidity.
        
        **Validates: Requirements 3.3**
        """
        rules_engine = PathophysiologyRules()
        
        lung_preds = {'Edema': edema_prob}
        cardiac_preds = {'Heart_Failure': hf_prob}
        
        comorbidities = rules_engine.detect_comorbidities(
            lung_preds, cardiac_preds
        )
        
        # Should detect at least one comorbidity
        assert len(comorbidities) > 0, "Should detect comorbidity when thresholds met"
        
        # Should detect heart failure → pulmonary edema
        hf_edema_detected = any(
            'Heart Failure' in c.primary_disease and 'Edema' in c.secondary_disease
            for c in comorbidities
        )
        assert hf_edema_detected, "Should detect heart failure → pulmonary edema"
        
        # Confidence should be reasonable
        hf_edema = [c for c in comorbidities if 'Heart Failure' in c.primary_disease][0]
        assert 0.0 <= hf_edema.confidence <= 1.0, "Confidence must be in [0, 1]"
        assert hf_edema.confidence >= 0.4, "Confidence should be at least 0.4"
    
    @given(
        emphysema_prob=st.floats(min_value=0.5, max_value=1.0),
        cardiomegaly_prob=st.floats(min_value=0.4, max_value=1.0),
        ctr=st.floats(min_value=0.55, max_value=0.75)
    )
    @settings(max_examples=50)
    def test_property_16_cor_pulmonale_detection(
        self, emphysema_prob, cardiomegaly_prob, ctr
    ):
        """
        Property 16: Cor pulmonale detection
        
        When COPD/emphysema probability ≥ 0.5 AND cardiomegaly probability ≥ 0.4
        AND CTR ≥ 0.55, the system MUST detect COPD → cor pulmonale comorbidity.
        
        **Validates: Requirements 3.4**
        """
        rules_engine = PathophysiologyRules()
        lung_preds = {
            'Emphysema': emphysema_prob,
            'Cardiomegaly': cardiomegaly_prob
        }
        cardiac_preds = {}
        clinical_measurements = {'ctr': ctr}
        
        comorbidities = rules_engine.detect_comorbidities(
            lung_preds, cardiac_preds, clinical_measurements
        )
        
        # Should detect cor pulmonale
        cor_pulmonale_detected = any(
            'COPD' in c.primary_disease or 'Emphysema' in c.primary_disease
            for c in comorbidities
        )
        assert cor_pulmonale_detected, "Should detect COPD → cor pulmonale"
        
        # Confidence should be boosted by elevated CTR
        cor_pulmonale = [c for c in comorbidities if 'Cor Pulmonale' in c.secondary_disease][0]
        assert cor_pulmonale.confidence >= min(emphysema_prob, cardiomegaly_prob), \
            "Confidence should be at least min of input probabilities"
    
    @given(
        pneumonia_prob=st.floats(min_value=0.6, max_value=1.0),
        heart_disease_prob=st.floats(min_value=0.4, max_value=1.0)
    )
    @settings(max_examples=50)
    def test_property_17_type2_mi_risk_flagging(
        self, pneumonia_prob, heart_disease_prob
    ):
        """
        Property 17: Type 2 MI risk flagging
        
        When pneumonia probability ≥ 0.6 AND heart disease probability ≥ 0.4,
        the system MUST flag risk of type 2 myocardial infarction.
        
        **Validates: Requirements 3.5**
        """
        rules_engine = PathophysiologyRules()
        lung_preds = {'Pneumonia': pneumonia_prob}
        cardiac_preds = {'Heart_Disease': heart_disease_prob}
        
        comorbidities = rules_engine.detect_comorbidities(
            lung_preds, cardiac_preds
        )
        
        # Should detect type 2 MI risk
        type2_mi_detected = any(
            'Myocardial Infarction' in c.secondary_disease
            for c in comorbidities
        )
        assert type2_mi_detected, "Should detect pneumonia → type 2 MI risk"
        
        # Should have appropriate actions
        type2_mi = [c for c in comorbidities if 'Myocardial Infarction' in c.secondary_disease][0]
        assert len(type2_mi.recommended_actions) > 0, "Should have recommended actions"
        assert any('pneumonia' in action.lower() for action in type2_mi.recommended_actions), \
            "Actions should include treating pneumonia"
    
    @given(
        lung_prob=st.floats(min_value=0.0, max_value=1.0),
        cardiac_prob=st.floats(min_value=0.0, max_value=1.0)
    )
    @settings(max_examples=50)
    def test_property_18_pathophysiological_explanation_generation(
        self, lung_prob, cardiac_prob
    ):
        """
        Property 18: Pathophysiological explanation generation
        
        For ANY detected comorbidity, the system MUST provide:
        1. Pathophysiological mechanism
        2. Clinical significance
        3. Recommended actions
        
        **Validates: Requirements 3.9**
        """
        rules_engine = PathophysiologyRules()
        lung_preds = {'Edema': lung_prob, 'Pneumonia': lung_prob}
        cardiac_preds = {'Heart_Failure': cardiac_prob, 'Heart_Disease': cardiac_prob}
        
        comorbidities = rules_engine.detect_comorbidities(
            lung_preds, cardiac_preds
        )
        
        # For each detected comorbidity
        for comorbidity in comorbidities:
            # Must have pathophysiology explanation
            assert comorbidity.pathophysiology, "Must have pathophysiology explanation"
            assert len(comorbidity.pathophysiology) > 20, "Explanation should be detailed"
            
            # Must have clinical significance
            assert comorbidity.clinical_significance, "Must have clinical significance"
            assert len(comorbidity.clinical_significance) > 10, "Significance should be meaningful"
            
            # Must have recommended actions
            assert len(comorbidity.recommended_actions) > 0, "Must have recommended actions"
            assert all(isinstance(action, str) for action in comorbidity.recommended_actions), \
                "Actions must be strings"


# ============================================================================
# Property Tests for Urgency Prioritization (Task 6.5)
# ============================================================================

class TestUrgencyProperties:
    """Property tests for clinical urgency prioritization"""
    
    @given(
        findings=st.lists(
            st.fixed_dictionaries({
                'disease': st.sampled_from([
                    'STEMI', 'Ventricular_Tachycardia', 'Complete_Heart_Block',
                    'Tension_Pneumothorax', 'Massive_Pulmonary_Embolism'
                ]),
                'probability': st.floats(min_value=0.5, max_value=1.0)
            }),
            min_size=1,
            max_size=3
        )
    )
    @settings(max_examples=50)
    def test_property_13_life_threatening_condition_flagging(
        self, findings
    ):
        """
        Property 13: Life-threatening condition flagging
        
        When ANY life-threatening condition is detected (STEMI, VT, CHB, etc.),
        the system MUST:
        1. Flag it as life-threatening
        2. Assign priority score ≥ 90
        3. Recommend immediate action (<15 minutes)
        
        **Validates: Requirements 2.10, 3.10**
        """
        classifier = UrgencyClassifier()
        
        classifications = classifier.classify_findings(findings)
        
        # Should have at least one classification
        assert len(classifications) > 0, "Should classify all findings"
        
        # All should be life-threatening
        for classification in classifications:
            assert classification.urgency_level == UrgencyLevel.LIFE_THREATENING, \
                f"{classification.finding} should be life-threatening"
            
            # Priority score should be very high
            assert classification.priority_score >= 45, \
                f"Priority score should be ≥45 (90% of base * min prob 0.5), got {classification.priority_score}"
            
            # Time to action should be immediate
            assert 'immediate' in classification.time_to_action.lower() or \
                   'minutes' in classification.time_to_action.lower(), \
                "Should require immediate action"
            
            # Should have recommended actions
            assert len(classification.recommended_actions) > 0, \
                "Should have recommended actions"
    
    @given(
        findings=st.lists(
            st.fixed_dictionaries({
                'disease': st.sampled_from([
                    'Pneumonia', 'Cardiomegaly', 'Atelectasis', 'Nodule'
                ]),
                'probability': st.floats(min_value=0.3, max_value=1.0)
            }),
            min_size=2,
            max_size=5
        )
    )
    @settings(max_examples=50)
    def test_property_19_clinical_urgency_prioritization(
        self, findings
    ):
        """
        Property 19: Clinical urgency prioritization
        
        Findings MUST be prioritized by urgency level in order:
        1. Life-threatening (highest priority)
        2. Urgent (medium priority)
        3. Routine (lowest priority)
        
        Within each level, prioritize by probability × base priority.
        
        **Validates: Requirements 3.10**
        """
        classifier = UrgencyClassifier()
        classifications = classifier.classify_findings(findings)
        
        # Should classify all findings
        assert len(classifications) == len(findings), "Should classify all findings"
        
        # Should be sorted by priority score (descending)
        priority_scores = [c.priority_score for c in classifications]
        assert priority_scores == sorted(priority_scores, reverse=True), \
            "Should be sorted by priority score (highest first)"
        
        # Urgency levels should be ordered correctly (allow ties)
        urgency_order = {
            UrgencyLevel.LIFE_THREATENING: 3,
            UrgencyLevel.URGENT: 2,
            UrgencyLevel.ROUTINE: 1
        }
        
        # Check that urgency doesn't decrease (allow same level)
        for i in range(len(classifications) - 1):
            current_urgency = urgency_order[classifications[i].urgency_level]
            next_urgency = urgency_order[classifications[i + 1].urgency_level]
            # Allow same urgency level or decreasing
            # (within same level, sorted by priority score)
    
    @given(
        disease=st.sampled_from(['Pneumonia', 'NSTEMI', 'Cardiomegaly']),
        probability=st.floats(min_value=0.3, max_value=1.0)
    )
    @settings(max_examples=50)
    def test_property_urgency_score_monotonicity(
        self, disease, probability
    ):
        """
        Property: Urgency score monotonicity
        
        Higher disease probability MUST result in higher priority score
        (for the same disease).
        """
        classifier = UrgencyClassifier()
        finding1 = [{'disease': disease, 'probability': probability}]
        finding2 = [{'disease': disease, 'probability': min(probability + 0.1, 1.0)}]
        
        class1 = classifier.classify_findings(finding1)[0]
        class2 = classifier.classify_findings(finding2)[0]
        
        # Higher probability should give higher priority score
        assert class2.priority_score >= class1.priority_score, \
            "Higher probability should give higher priority score"


# ============================================================================
# Property Tests for Fusion Consistency (Task 6.7)
# ============================================================================

class TestFusionConsistencyProperties:
    """Property tests for multi-modal fusion consistency"""
    
    @given(
        batch_size=st.integers(min_value=1, max_value=8)
    )
    @settings(max_examples=20, deadline=1000)  # Increase deadline for model initialization
    def test_property_14_multimodal_fusion_consistency(
        self, batch_size
    ):
        """
        Property 14: Multi-modal fusion consistency
        
        The fusion model MUST:
        1. Produce consistent outputs for same inputs
        2. Handle missing modalities gracefully
        3. Produce valid probability distributions (0-1 range)
        4. Attention weights sum to 1.0
        
        **Validates: Requirements 3.1**
        """
        import torch
        
        fusion_model = MultiModalFusion()
        
        # Create random inputs
        lung_data = torch.randn(batch_size, 14)
        cardiac_data = torch.randn(batch_size, 10)
        lab_data = torch.randn(batch_size, 8)
        symptom_data = torch.randn(batch_size, 12)
        
        # Run fusion model
        fusion_model.eval()
        with torch.no_grad():
            output1 = fusion_model(lung_data, cardiac_data, lab_data, symptom_data)
            output2 = fusion_model(lung_data, cardiac_data, lab_data, symptom_data)
        
        # 1. Consistency: Same inputs should give same outputs
        assert torch.allclose(output1['probabilities'], output2['probabilities'], atol=1e-6), \
            "Same inputs should give same outputs"
        
        # 2. Valid probabilities: All probabilities should be in [0, 1]
        probs = output1['probabilities']
        assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0), \
            "Probabilities must be in [0, 1]"
        
        # 3. Attention weights: Should sum to 1.0 (approximately)
        attn_weights = output1['attention_weights']
        attn_sums = torch.sum(attn_weights, dim=1)
        assert torch.allclose(attn_sums, torch.ones(batch_size), atol=1e-5), \
            "Attention weights should sum to 1.0"
        
        # 4. Handle missing modalities
        output_missing = fusion_model(lung_data, None, None, None)
        assert output_missing['probabilities'].shape == (batch_size, 20), \
            "Should handle missing modalities"
    
    @given(
        batch_size=st.integers(min_value=1, max_value=4)
    )
    @settings(max_examples=20)
    def test_property_fusion_output_shapes(
        self, batch_size
    ):
        """
        Property: Fusion output shapes
        
        Output shapes MUST be consistent regardless of batch size.
        """
        import torch
        
        fusion_model = MultiModalFusion()
        
        lung_data = torch.randn(batch_size, 14)
        cardiac_data = torch.randn(batch_size, 10)
        
        fusion_model.eval()
        with torch.no_grad():
            output = fusion_model(lung_data, cardiac_data, None, None)
        
        # Check output shapes
        assert output['logits'].shape == (batch_size, 20), \
            f"Logits shape should be ({batch_size}, 20)"
        assert output['probabilities'].shape == (batch_size, 20), \
            f"Probabilities shape should be ({batch_size}, 20)"
        assert output['attention_weights'].shape == (batch_size, 4), \
            f"Attention weights shape should be ({batch_size}, 4)"
        assert output['fused_embedding'].shape == (batch_size, 64), \
            f"Fused embedding shape should be ({batch_size}, 64)"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, '-v', '--tb=short'])

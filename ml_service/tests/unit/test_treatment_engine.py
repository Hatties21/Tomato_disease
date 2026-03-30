"""
Unit tests for treatment recommendation engine

Tests specific examples and edge cases for treatment recommendations,
drug contraindication checking, and clinical decision support.
"""

import pytest
import sys
from pathlib import Path

# Add ml_service to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    TREATMENT_GUIDELINES,
    DRUG_INTERACTIONS,
    check_drug_contraindications,
    get_alternative_medications,
    check_allergy_cross_reactivity
)


class TestTreatmentGuidelines:
    """Test treatment guidelines structure and content"""
    
    def test_stemi_guidelines_exist(self):
        """Test that STEMI treatment guidelines exist and are complete"""
        assert 'stemi' in TREATMENT_GUIDELINES
        stemi = TREATMENT_GUIDELINES['stemi']
        
        assert stemi['urgency'] == 'immediate'
        assert '90 minutes' in stemi['door_to_balloon_time']
        assert 'immediate_actions' in stemi
        assert len(stemi['immediate_actions']) > 0
        assert 'reperfusion_strategy' in stemi
        assert 'post_pci_medications' in stemi
    
    def test_nstemi_guidelines_exist(self):
        """Test that NSTEMI treatment guidelines exist and are complete"""
        assert 'nstemi' in TREATMENT_GUIDELINES
        nstemi = TREATMENT_GUIDELINES['nstemi']
        
        assert nstemi['urgency'] == 'urgent'
        assert 'GRACE' in nstemi['risk_stratification']
        assert 'invasive_strategy' in nstemi
        assert 'early_invasive' in nstemi['invasive_strategy']
    
    def test_heart_failure_hfref_guidelines_exist(self):
        """Test that HFrEF treatment guidelines exist and include GDMT"""
        assert 'heart_failure_hfref' in TREATMENT_GUIDELINES
        hfref = TREATMENT_GUIDELINES['heart_failure_hfref']
        
        assert 'gdmt_medications' in hfref
        gdmt = hfref['gdmt_medications']
        assert 'first_line' in gdmt
        
        # Verify key GDMT components
        first_line = gdmt['first_line']
        assert any('ACE inhibitor' in med or 'ARB' in med for med in first_line)
        assert any('Beta-blocker' in med for med in first_line)
        assert any('SGLT2' in med for med in first_line)
    
    def test_pneumonia_icu_guidelines_exist(self):
        """Test that ICU pneumonia guidelines exist with appropriate antibiotics"""
        assert 'pneumonia_icu' in TREATMENT_GUIDELINES
        icu_pneumonia = TREATMENT_GUIDELINES['pneumonia_icu']
        
        assert icu_pneumonia['setting'] == 'ICU'
        assert 'antibiotics' in icu_pneumonia
        antibiotics = icu_pneumonia['antibiotics']
        
        assert 'standard' in antibiotics
        assert 'pseudomonas_risk' in antibiotics
        assert 'mrsa_risk' in antibiotics
    
    def test_copd_exacerbation_guidelines_exist(self):
        """Test that COPD exacerbation guidelines exist"""
        assert 'copd_exacerbation_mild' in TREATMENT_GUIDELINES
        assert 'copd_exacerbation_moderate_severe' in TREATMENT_GUIDELINES
        
        mild = TREATMENT_GUIDELINES['copd_exacerbation_mild']
        assert 'bronchodilators' in mild
        assert 'corticosteroids' in mild
        assert 'antibiotics' in mild


class TestDrugContraindications:
    """Test drug contraindication checking functionality"""
    
    def test_aspirin_contraindicated_with_active_bleeding(self):
        """Test that Aspirin is contraindicated with active bleeding"""
        result = check_drug_contraindications(
            ['Aspirin'],
            {
                'allergies': [],
                'comorbidities': ['Active bleeding'],
                'current_medications': []
            }
        )
        
        assert 'Aspirin' in result['contraindicated_medications']
        assert len(result['warnings']) > 0
    
    def test_warfarin_contraindicated_in_pregnancy(self):
        """Test that Warfarin is contraindicated in pregnancy"""
        result = check_drug_contraindications(
            ['Warfarin'],
            {
                'allergies': [],
                'comorbidities': ['Pregnancy'],
                'current_medications': []
            }
        )
        
        assert 'Warfarin' in result['contraindicated_medications']
        assert any('Pregnancy' in warning for warning in result['warnings'])
    
    def test_ace_inhibitor_contraindicated_in_pregnancy(self):
        """Test that ACE inhibitors are contraindicated in pregnancy"""
        result = check_drug_contraindications(
            ['ACE inhibitor'],
            {
                'allergies': [],
                'comorbidities': ['Pregnancy'],
                'current_medications': []
            }
        )
        
        assert 'ACE inhibitor' in result['contraindicated_medications']
        assert any('Pregnancy' in warning for warning in result['warnings'])
    
    def test_beta_blocker_contraindicated_with_severe_asthma(self):
        """Test that Beta-blockers are contraindicated with severe asthma"""
        result = check_drug_contraindications(
            ['Beta-blocker'],
            {
                'allergies': [],
                'comorbidities': ['Severe asthma'],
                'current_medications': []
            }
        )
        
        assert 'Beta-blocker' in result['contraindicated_medications']
    
    def test_aspirin_warfarin_interaction(self):
        """Test that Aspirin + Warfarin generates interaction warning"""
        result = check_drug_contraindications(
            ['Aspirin'],
            {
                'allergies': [],
                'comorbidities': [],
                'current_medications': ['Warfarin']
            }
        )
        
        assert len(result['warnings']) > 0
        assert any('Warfarin' in warning or 'warfarin' in warning for warning in result['warnings'])
    
    def test_clopidogrel_omeprazole_interaction(self):
        """Test that Clopidogrel + Omeprazole generates interaction warning"""
        result = check_drug_contraindications(
            ['Clopidogrel'],
            {
                'allergies': [],
                'comorbidities': [],
                'current_medications': ['Omeprazole']
            }
        )
        
        assert len(result['warnings']) > 0
        assert any('omeprazole' in warning.lower() for warning in result['warnings'])
    
    def test_safe_medication_no_contraindications(self):
        """Test that medications without contraindications are marked as safe"""
        result = check_drug_contraindications(
            ['Metformin'],
            {
                'allergies': [],
                'comorbidities': [],
                'current_medications': []
            }
        )
        
        assert 'Metformin' in result['safe_medications']
        assert 'Metformin' not in result['contraindicated_medications']
    
    def test_alternatives_provided_for_contraindicated_drugs(self):
        """Test that alternatives are provided for contraindicated drugs"""
        result = check_drug_contraindications(
            ['Aspirin'],
            {
                'allergies': [],
                'comorbidities': ['Active bleeding'],
                'current_medications': []
            }
        )
        
        assert 'Aspirin' in result['alternatives']
        alternatives = result['alternatives']['Aspirin']
        assert len(alternatives) > 0
        assert any('Clopidogrel' in alt or 'Ticagrelor' in alt for alt in alternatives)


class TestAllergyChecking:
    """Test allergy and cross-reactivity checking"""
    
    def test_penicillin_allergy_cross_reactivity(self):
        """Test that penicillin allergy warns about cephalosporins"""
        warnings = check_allergy_cross_reactivity(['Penicillin'])
        
        assert 'Penicillin' in warnings
        assert 'cephalosporins_low_risk' in warnings['Penicillin']
    
    def test_aspirin_allergy_cross_reactivity(self):
        """Test that aspirin allergy warns about NSAIDs"""
        warnings = check_allergy_cross_reactivity(['Aspirin'])
        
        assert 'Aspirin' in warnings
        assert 'nsaids' in warnings['Aspirin']
    
    def test_sulfa_allergy_cross_reactivity(self):
        """Test that sulfa allergy warns about related drugs"""
        warnings = check_allergy_cross_reactivity(['Sulfa'])
        
        assert 'Sulfa' in warnings
        cross_reactive = warnings['Sulfa']
        assert any('sulfa' in drug.lower() for drug in cross_reactive)
    
    def test_no_allergy_no_warnings(self):
        """Test that no allergies result in no warnings"""
        warnings = check_allergy_cross_reactivity([])
        
        assert len(warnings) == 0


class TestAlternativeMedications:
    """Test alternative medication suggestions"""
    
    def test_get_alternatives_for_aspirin(self):
        """Test that alternatives are available for Aspirin"""
        alternatives = get_alternative_medications('Aspirin')
        
        assert len(alternatives) > 0
        assert any('Clopidogrel' in alt or 'Ticagrelor' in alt for alt in alternatives)
    
    def test_get_alternatives_for_warfarin(self):
        """Test that alternatives are available for Warfarin"""
        alternatives = get_alternative_medications('Warfarin')
        
        assert len(alternatives) > 0
        assert any('DOAC' in alt or 'Apixaban' in alt or 'Rivaroxaban' in alt for alt in alternatives)
    
    def test_get_alternatives_for_ace_inhibitor(self):
        """Test that alternatives are available for ACE inhibitors"""
        alternatives = get_alternative_medications('ACE inhibitor')
        
        assert len(alternatives) > 0
        assert any('ARB' in alt or 'Calcium channel blocker' in alt for alt in alternatives)
    
    def test_get_alternatives_for_unknown_drug(self):
        """Test that unknown drugs return empty alternatives list"""
        alternatives = get_alternative_medications('UnknownDrug123')
        
        assert isinstance(alternatives, list)
        assert len(alternatives) == 0


class TestDrugInteractionDatabase:
    """Test drug interaction database completeness"""
    
    def test_cardiovascular_drugs_in_database(self):
        """Test that key cardiovascular drugs are in the database"""
        assert 'aspirin' in DRUG_INTERACTIONS
        assert 'clopidogrel' in DRUG_INTERACTIONS
        assert 'warfarin' in DRUG_INTERACTIONS
        assert 'statin' in DRUG_INTERACTIONS
        assert 'ace_inhibitors' in DRUG_INTERACTIONS
        assert 'beta_blockers' in DRUG_INTERACTIONS
    
    def test_antibiotic_drugs_in_database(self):
        """Test that key antibiotics are in the database"""
        assert 'fluoroquinolones' in DRUG_INTERACTIONS
        assert 'macrolides' in DRUG_INTERACTIONS
    
    def test_diabetes_drugs_in_database(self):
        """Test that key diabetes drugs are in the database"""
        assert 'metformin' in DRUG_INTERACTIONS
        assert 'sglt2_inhibitors' in DRUG_INTERACTIONS
        assert 'insulin' in DRUG_INTERACTIONS
    
    def test_mental_health_drugs_in_database(self):
        """Test that key mental health drugs are in the database"""
        assert 'ssri' in DRUG_INTERACTIONS
        assert 'snri' in DRUG_INTERACTIONS
        assert 'benzodiazepines' in DRUG_INTERACTIONS
    
    def test_drug_interaction_structure(self):
        """Test that drug interactions have required fields"""
        for drug, interaction in DRUG_INTERACTIONS.items():
            assert 'avoid_with' in interaction
            assert 'warning' in interaction
            assert 'contraindications' in interaction
            assert isinstance(interaction['avoid_with'], list)
            assert isinstance(interaction['contraindications'], list)


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_medication_list(self):
        """Test handling of empty medication list"""
        result = check_drug_contraindications(
            [],
            {
                'allergies': [],
                'comorbidities': [],
                'current_medications': []
            }
        )
        
        assert len(result['safe_medications']) == 0
        assert len(result['contraindicated_medications']) == 0
    
    def test_empty_patient_data(self):
        """Test handling of empty patient data"""
        result = check_drug_contraindications(
            ['Aspirin'],
            {
                'allergies': [],
                'comorbidities': [],
                'current_medications': []
            }
        )
        
        # Should still work, just no contraindications
        assert 'Aspirin' in result['safe_medications']
    
    def test_case_insensitive_matching(self):
        """Test that drug matching is case-insensitive"""
        result1 = check_drug_contraindications(
            ['aspirin'],
            {
                'allergies': [],
                'comorbidities': ['Active bleeding'],
                'current_medications': []
            }
        )
        
        result2 = check_drug_contraindications(
            ['ASPIRIN'],
            {
                'allergies': [],
                'comorbidities': ['Active bleeding'],
                'current_medications': []
            }
        )
        
        # Both should be contraindicated
        assert len(result1['contraindicated_medications']) > 0
        assert len(result2['contraindicated_medications']) > 0
    
    def test_multiple_contraindications(self):
        """Test handling of multiple contraindications for same drug"""
        result = check_drug_contraindications(
            ['Warfarin'],
            {
                'allergies': [],
                'comorbidities': ['Pregnancy', 'Active bleeding'],
                'current_medications': ['Aspirin']
            }
        )
        
        assert 'Warfarin' in result['contraindicated_medications']
        # Should have warnings for both contraindications and interaction
        assert len(result['warnings']) >= 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""
Unit tests for Recommendation Engine

Tests:
- Recommendation engine initialization
- Loading recommendations from JSON
- Validation of recommendations
- Lookup by disease class
- Individual field getters
- Error handling
- Property 7: Recommendation Completeness
"""

import pytest
import json
import tempfile
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from recommendation_engine import (
    RecommendationEngine,
    RecommendationEngineError,
    RecommendationNotFoundError,
    get_recommendation_engine,
    get_recommendation
)
from config import DISEASE_CLASSES


class TestRecommendationEngineInitialization:
    """Test recommendation engine initialization"""
    
    def test_initialization_success(self):
        """Test successful initialization"""
        engine = RecommendationEngine()
        assert engine is not None
        assert len(engine.recommendations) > 0
    
    def test_initialization_with_custom_file(self, tmp_path):
        """Test initialization with custom recommendations file"""
        # Create temporary recommendations file with all required disease classes
        recommendations = {
            disease: {
                "nameVi": f"Bệnh {disease}",
                "nameEn": disease,
                "symptoms": "Test symptoms",
                "cause": "Test cause",
                "treatment": "Test treatment",
                "prevention": "Test prevention"
            }
            for disease in DISEASE_CLASSES
        }
        
        temp_file = tmp_path / "test_recommendations.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(recommendations, f, ensure_ascii=False)
        
        engine = RecommendationEngine(temp_file)
        assert len(engine.recommendations) == len(DISEASE_CLASSES)
        assert all(disease in engine.recommendations for disease in DISEASE_CLASSES)
    
    def test_initialization_file_not_found(self, tmp_path):
        """Test initialization with non-existent file"""
        non_existent_file = tmp_path / "non_existent.json"
        
        with pytest.raises(RecommendationEngineError, match="not found"):
            RecommendationEngine(non_existent_file)
    
    def test_initialization_invalid_json(self, tmp_path):
        """Test initialization with invalid JSON"""
        temp_file = tmp_path / "invalid.json"
        with open(temp_file, 'w') as f:
            f.write("{ invalid json }")
        
        with pytest.raises(RecommendationEngineError, match="Invalid JSON"):
            RecommendationEngine(temp_file)


class TestRecommendationValidation:
    """Test recommendation validation"""
    
    def test_validation_missing_disease_class(self, tmp_path):
        """Test validation fails when disease class is missing"""
        # Create recommendations missing one disease class
        recommendations = {
            disease: {
                "nameVi": f"Bệnh {disease}",
                "nameEn": disease,
                "symptoms": "Test symptoms",
                "cause": "Test cause",
                "treatment": "Test treatment",
                "prevention": "Test prevention"
            }
            for disease in DISEASE_CLASSES[:-1]  # Skip last disease
        }
        
        temp_file = tmp_path / "incomplete.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(recommendations, f, ensure_ascii=False)
        
        with pytest.raises(RecommendationEngineError, match="Missing recommendations"):
            RecommendationEngine(temp_file)
    
    def test_validation_missing_field(self, tmp_path):
        """Test validation fails when required field is missing"""
        recommendations = {
            disease: {
                "nameVi": f"Bệnh {disease}",
                "nameEn": disease,
                "symptoms": "Test symptoms",
                "cause": "Test cause",
                "treatment": "Test treatment"
                # Missing 'prevention' field
            }
            for disease in DISEASE_CLASSES
        }
        
        temp_file = tmp_path / "missing_field.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(recommendations, f, ensure_ascii=False)
        
        with pytest.raises(RecommendationEngineError, match="Missing fields"):
            RecommendationEngine(temp_file)
    
    def test_validation_empty_field(self, tmp_path):
        """Test validation fails when field is empty"""
        recommendations = {
            disease: {
                "nameVi": f"Bệnh {disease}",
                "nameEn": disease,
                "symptoms": "",  # Empty field
                "cause": "Test cause",
                "treatment": "Test treatment",
                "prevention": "Test prevention"
            }
            for disease in DISEASE_CLASSES
        }
        
        temp_file = tmp_path / "empty_field.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(recommendations, f, ensure_ascii=False)
        
        with pytest.raises(RecommendationEngineError, match="Empty or invalid"):
            RecommendationEngine(temp_file)


class TestRecommendationLookup:
    """Test recommendation lookup functions"""
    
    @pytest.fixture
    def engine(self):
        """Create recommendation engine instance"""
        return RecommendationEngine()
    
    def test_get_recommendation_success(self, engine):
        """Test getting recommendation for valid disease class"""
        recommendation = engine.get_recommendation("Early_Blight")
        
        assert recommendation is not None
        assert "nameVi" in recommendation
        assert "nameEn" in recommendation
        assert "symptoms" in recommendation
        assert "cause" in recommendation
        assert "treatment" in recommendation
        assert "prevention" in recommendation
    
    def test_get_recommendation_invalid_class(self, engine):
        """Test getting recommendation for invalid disease class"""
        with pytest.raises(RecommendationNotFoundError):
            engine.get_recommendation("Invalid_Disease")
    
    def test_get_recommendation_returns_copy(self, engine):
        """Test that get_recommendation returns a copy, not reference"""
        recommendation1 = engine.get_recommendation("Early_Blight")
        recommendation2 = engine.get_recommendation("Early_Blight")
        
        # Modify one copy
        recommendation1["nameVi"] = "Modified"
        
        # Other copy should be unchanged
        assert recommendation2["nameVi"] != "Modified"
    
    def test_get_all_recommendations(self, engine):
        """Test getting all recommendations"""
        all_recommendations = engine.get_all_recommendations()
        
        assert len(all_recommendations) == len(DISEASE_CLASSES)
        assert all(disease in all_recommendations for disease in DISEASE_CLASSES)
    
    def test_get_disease_classes(self, engine):
        """Test getting list of disease classes"""
        disease_classes = engine.get_disease_classes()
        
        assert len(disease_classes) == len(DISEASE_CLASSES)
        assert set(disease_classes) == set(DISEASE_CLASSES)
    
    def test_has_recommendation(self, engine):
        """Test checking if recommendation exists"""
        assert engine.has_recommendation("Early_Blight") is True
        assert engine.has_recommendation("Invalid_Disease") is False


class TestIndividualGetters:
    """Test individual field getter methods"""
    
    @pytest.fixture
    def engine(self):
        """Create recommendation engine instance"""
        return RecommendationEngine()
    
    def test_get_symptoms(self, engine):
        """Test getting symptoms"""
        symptoms = engine.get_symptoms("Early_Blight")
        assert isinstance(symptoms, str)
        assert len(symptoms) > 0
    
    def test_get_treatment(self, engine):
        """Test getting treatment"""
        treatment = engine.get_treatment("Early_Blight")
        assert isinstance(treatment, str)
        assert len(treatment) > 0
    
    def test_get_prevention(self, engine):
        """Test getting prevention"""
        prevention = engine.get_prevention("Early_Blight")
        assert isinstance(prevention, str)
        assert len(prevention) > 0
    
    def test_get_cause(self, engine):
        """Test getting cause"""
        cause = engine.get_cause("Early_Blight")
        assert isinstance(cause, str)
        assert len(cause) > 0
    
    def test_individual_getters_invalid_class(self, engine):
        """Test individual getters with invalid disease class"""
        with pytest.raises(RecommendationNotFoundError):
            engine.get_symptoms("Invalid_Disease")
        
        with pytest.raises(RecommendationNotFoundError):
            engine.get_treatment("Invalid_Disease")
        
        with pytest.raises(RecommendationNotFoundError):
            engine.get_prevention("Invalid_Disease")
        
        with pytest.raises(RecommendationNotFoundError):
            engine.get_cause("Invalid_Disease")


class TestSingletonPattern:
    """Test singleton pattern for recommendation engine"""
    
    def test_get_recommendation_engine_singleton(self):
        """Test that get_recommendation_engine returns same instance"""
        engine1 = get_recommendation_engine()
        engine2 = get_recommendation_engine()
        
        assert engine1 is engine2
    
    def test_convenience_function(self):
        """Test convenience function get_recommendation"""
        recommendation = get_recommendation("Early_Blight")
        
        assert recommendation is not None
        assert "nameVi" in recommendation
        assert "treatment" in recommendation


class TestProperty7RecommendationCompleteness:
    """
    Property 7: Recommendation Completeness
    
    Validates: Requirements 5.1, 5.2, 5.3, 5.6
    
    Test that:
    - All 10 disease classes have recommendations
    - All recommendations have required fields (nameVi, nameEn, symptoms, cause, treatment, prevention)
    - All fields are non-empty
    - All text is in Vietnamese (nameVi, symptoms, cause, treatment, prevention)
    """
    
    @pytest.fixture
    def engine(self):
        """Create recommendation engine instance"""
        return RecommendationEngine()
    
    def test_all_disease_classes_have_recommendations(self, engine):
        """Test that all 10 disease classes have recommendations"""
        disease_classes = engine.get_disease_classes()
        
        # Should have exactly 10 disease classes
        assert len(disease_classes) == 10
        
        # All disease classes from config should be present
        for disease_class in DISEASE_CLASSES:
            assert disease_class in disease_classes, \
                f"Missing recommendation for {disease_class}"
    
    def test_all_recommendations_have_required_fields(self, engine):
        """Test that all recommendations have all required fields"""
        required_fields = ['nameVi', 'nameEn', 'symptoms', 'cause', 'treatment', 'prevention']
        
        for disease_class in DISEASE_CLASSES:
            recommendation = engine.get_recommendation(disease_class)
            
            for field in required_fields:
                assert field in recommendation, \
                    f"Missing field '{field}' in recommendation for {disease_class}"
    
    def test_all_fields_are_non_empty(self, engine):
        """Test that all fields are non-empty strings"""
        required_fields = ['nameVi', 'nameEn', 'symptoms', 'cause', 'treatment', 'prevention']
        
        for disease_class in DISEASE_CLASSES:
            recommendation = engine.get_recommendation(disease_class)
            
            for field in required_fields:
                value = recommendation[field]
                assert isinstance(value, str), \
                    f"Field '{field}' in {disease_class} is not a string"
                assert len(value.strip()) > 0, \
                    f"Field '{field}' in {disease_class} is empty"
    
    def test_vietnamese_text_contains_vietnamese_characters(self, engine):
        """Test that Vietnamese fields contain Vietnamese characters"""
        vietnamese_fields = ['nameVi', 'symptoms', 'cause', 'treatment', 'prevention']
        
        # Vietnamese characters (diacritics)
        vietnamese_chars = set('áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ'
                              'ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ')
        
        for disease_class in DISEASE_CLASSES:
            recommendation = engine.get_recommendation(disease_class)
            
            # Check at least one Vietnamese field contains Vietnamese characters
            has_vietnamese = False
            for field in vietnamese_fields:
                text = recommendation[field]
                if any(char in vietnamese_chars for char in text):
                    has_vietnamese = True
                    break
            
            # Healthy class might not have Vietnamese chars in all fields, so we're lenient
            # But at least nameVi should have Vietnamese chars for disease classes
            if disease_class != "Healthy":
                assert has_vietnamese, \
                    f"No Vietnamese characters found in recommendation for {disease_class}"
    
    def test_recommendation_structure_consistency(self, engine):
        """Test that all recommendations have consistent structure"""
        all_recommendations = engine.get_all_recommendations()
        
        # Get field names from first recommendation
        first_disease = DISEASE_CLASSES[0]
        expected_fields = set(all_recommendations[first_disease].keys())
        
        # All recommendations should have same fields
        for disease_class in DISEASE_CLASSES:
            actual_fields = set(all_recommendations[disease_class].keys())
            assert actual_fields == expected_fields, \
                f"Inconsistent fields in recommendation for {disease_class}"
    
    @pytest.mark.parametrize("disease_class", DISEASE_CLASSES)
    def test_each_disease_class_individually(self, engine, disease_class):
        """Test each disease class has complete recommendation"""
        recommendation = engine.get_recommendation(disease_class)
        
        # Check all required fields present
        required_fields = ['nameVi', 'nameEn', 'symptoms', 'cause', 'treatment', 'prevention']
        for field in required_fields:
            assert field in recommendation
            assert isinstance(recommendation[field], str)
            assert len(recommendation[field].strip()) > 0
    
    def test_recommendation_text_length(self, engine):
        """Test that recommendation texts have reasonable length"""
        for disease_class in DISEASE_CLASSES:
            recommendation = engine.get_recommendation(disease_class)
            
            # nameVi and nameEn should be short (< 100 chars)
            assert len(recommendation['nameVi']) < 100, \
                f"nameVi too long for {disease_class}"
            assert len(recommendation['nameEn']) < 100, \
                f"nameEn too long for {disease_class}"
            
            # Other fields should have substantial content (> 20 chars)
            for field in ['symptoms', 'cause', 'treatment', 'prevention']:
                assert len(recommendation[field]) > 20, \
                    f"Field '{field}' too short for {disease_class}"


class TestRecommendationContent:
    """Test recommendation content quality"""
    
    @pytest.fixture
    def engine(self):
        """Create recommendation engine instance"""
        return RecommendationEngine()
    
    def test_healthy_class_has_positive_content(self, engine):
        """Test that Healthy class has appropriate positive content"""
        recommendation = engine.get_recommendation("Healthy")
        
        assert "khỏe mạnh" in recommendation['nameVi'].lower() or \
               "healthy" in recommendation['nameEn'].lower()
        
        # Treatment should indicate no treatment needed
        assert "không cần" in recommendation['treatment'].lower() or \
               "không" in recommendation['treatment'].lower()
    
    def test_disease_classes_have_treatment_info(self, engine):
        """Test that disease classes have actual treatment information"""
        disease_classes = [d for d in DISEASE_CLASSES if d != "Healthy"]
        
        for disease_class in disease_classes:
            recommendation = engine.get_recommendation(disease_class)
            
            # Treatment should not be empty or just say "no treatment"
            treatment = recommendation['treatment'].lower()
            assert len(treatment) > 50, \
                f"Treatment too short for {disease_class}"
    
    def test_virus_diseases_mention_no_cure(self, engine):
        """Test that virus diseases mention no direct cure"""
        virus_diseases = ["Yellow_Leaf_Curl_Virus", "Mosaic_Virus"]
        
        for disease_class in virus_diseases:
            recommendation = engine.get_recommendation(disease_class)
            treatment = recommendation['treatment'].lower()
            
            # Should mention that there's no cure for virus
            # (Vietnamese: "không có thuốc" or similar)
            assert "không có thuốc" in treatment or "không có" in treatment, \
                f"Virus disease {disease_class} should mention no cure"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

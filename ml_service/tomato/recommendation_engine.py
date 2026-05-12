"""
Recommendation Engine for Tomato Disease Detection

This module provides treatment and prevention recommendations for detected tomato diseases.
It loads recommendations from a JSON file and provides lookup functions by disease class.

Requirements:
- 5.1: Load recommendations from JSON file
- 5.2: Provide symptoms information
- 5.3: Provide treatment and prevention advice
- 5.6: All text in Vietnamese
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional, List
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config

RECOMMENDATIONS_FILE = config.RECOMMENDATIONS_FILE
DISEASE_CLASSES = config.DISEASE_CLASSES

# Configure logging
logger = logging.getLogger(__name__)


class RecommendationEngineError(Exception):
    """Base exception for recommendation engine errors"""
    pass


class RecommendationNotFoundError(RecommendationEngineError):
    """Raised when recommendation for a disease class is not found"""
    pass


class RecommendationEngine:
    """
    Recommendation Engine for providing disease treatment and prevention advice
    
    This class loads recommendations from a JSON file and provides lookup functions
    to retrieve recommendations by disease class.
    
    Attributes:
        recommendations (Dict): Dictionary mapping disease classes to recommendations
        recommendations_file (Path): Path to recommendations JSON file
    """
    
    def __init__(self, recommendations_file: Optional[Path] = None):
        """
        Initialize the Recommendation Engine
        
        Args:
            recommendations_file (Path, optional): Path to recommendations JSON file.
                                                   Defaults to config.RECOMMENDATIONS_FILE
        
        Raises:
            RecommendationEngineError: If recommendations file cannot be loaded
        """
        self.recommendations_file = recommendations_file or RECOMMENDATIONS_FILE
        self.recommendations: Dict[str, Dict] = {}
        
        # Load recommendations from file
        self._load_recommendations()
        
        # Validate recommendations
        self._validate_recommendations()
        
        logger.info(f"Recommendation Engine initialized with {len(self.recommendations)} disease classes")
    
    def _load_recommendations(self):
        """
        Load recommendations from JSON file
        
        Raises:
            RecommendationEngineError: If file cannot be read or parsed
        """
        try:
            if not self.recommendations_file.exists():
                raise RecommendationEngineError(
                    f"Recommendations file not found: {self.recommendations_file}"
                )
            
            with open(self.recommendations_file, 'r', encoding='utf-8') as f:
                self.recommendations = json.load(f)
            
            logger.info(f"Loaded recommendations from {self.recommendations_file}")
            
        except json.JSONDecodeError as e:
            raise RecommendationEngineError(
                f"Invalid JSON in recommendations file: {e}"
            )
        except Exception as e:
            raise RecommendationEngineError(
                f"Error loading recommendations file: {e}"
            )
    
    def _validate_recommendations(self):
        """
        Validate that all disease classes have complete recommendations
        
        Raises:
            RecommendationEngineError: If validation fails
        """
        required_fields = ['nameVi', 'nameEn', 'symptoms', 'cause', 'treatment', 'prevention']
        
        # Check that all disease classes have recommendations
        missing_classes = set(DISEASE_CLASSES) - set(self.recommendations.keys())
        if missing_classes:
            raise RecommendationEngineError(
                f"Missing recommendations for disease classes: {missing_classes}"
            )
        
        # Check that all recommendations have required fields
        for disease_class, recommendation in self.recommendations.items():
            missing_fields = set(required_fields) - set(recommendation.keys())
            if missing_fields:
                raise RecommendationEngineError(
                    f"Missing fields in recommendation for {disease_class}: {missing_fields}"
                )
            
            # Check that all fields are non-empty strings
            for field in required_fields:
                value = recommendation[field]
                if not isinstance(value, str) or not value.strip():
                    raise RecommendationEngineError(
                        f"Empty or invalid field '{field}' in recommendation for {disease_class}"
                    )
        
        logger.info("All recommendations validated successfully")
    
    def get_recommendation(self, disease_class: str) -> Dict[str, str]:
        """
        Get recommendation for a specific disease class
        
        Args:
            disease_class (str): Disease class name (e.g., "Early_Blight")
        
        Returns:
            Dict[str, str]: Recommendation dictionary with keys:
                - nameVi: Vietnamese disease name
                - nameEn: English disease name
                - symptoms: Disease symptoms description
                - cause: Disease cause description
                - treatment: Treatment recommendations
                - prevention: Prevention recommendations
        
        Raises:
            RecommendationNotFoundError: If disease class not found
        """
        if disease_class not in self.recommendations:
            raise RecommendationNotFoundError(
                f"Không tìm thấy khuyến nghị cho bệnh: {disease_class}"
            )
        
        return self.recommendations[disease_class].copy()
    
    def get_all_recommendations(self) -> Dict[str, Dict[str, str]]:
        """
        Get all recommendations
        
        Returns:
            Dict[str, Dict[str, str]]: Dictionary mapping disease classes to recommendations
        """
        return self.recommendations.copy()
    
    def get_disease_classes(self) -> List[str]:
        """
        Get list of all disease classes with recommendations
        
        Returns:
            List[str]: List of disease class names
        """
        return list(self.recommendations.keys())
    
    def has_recommendation(self, disease_class: str) -> bool:
        """
        Check if recommendation exists for a disease class
        
        Args:
            disease_class (str): Disease class name
        
        Returns:
            bool: True if recommendation exists, False otherwise
        """
        return disease_class in self.recommendations
    
    def get_symptoms(self, disease_class: str) -> str:
        """
        Get symptoms description for a disease class
        
        Args:
            disease_class (str): Disease class name
        
        Returns:
            str: Symptoms description in Vietnamese
        
        Raises:
            RecommendationNotFoundError: If disease class not found
        """
        recommendation = self.get_recommendation(disease_class)
        return recommendation['symptoms']
    
    def get_treatment(self, disease_class: str) -> str:
        """
        Get treatment recommendations for a disease class
        
        Args:
            disease_class (str): Disease class name
        
        Returns:
            str: Treatment recommendations in Vietnamese
        
        Raises:
            RecommendationNotFoundError: If disease class not found
        """
        recommendation = self.get_recommendation(disease_class)
        return recommendation['treatment']
    
    def get_prevention(self, disease_class: str) -> str:
        """
        Get prevention recommendations for a disease class
        
        Args:
            disease_class (str): Disease class name
        
        Returns:
            str: Prevention recommendations in Vietnamese
        
        Raises:
            RecommendationNotFoundError: If disease class not found
        """
        recommendation = self.get_recommendation(disease_class)
        return recommendation['prevention']
    
    def get_cause(self, disease_class: str) -> str:
        """
        Get cause description for a disease class
        
        Args:
            disease_class (str): Disease class name
        
        Returns:
            str: Cause description in Vietnamese
        
        Raises:
            RecommendationNotFoundError: If disease class not found
        """
        recommendation = self.get_recommendation(disease_class)
        return recommendation['cause']


# Singleton instance
_recommendation_engine: Optional[RecommendationEngine] = None


def get_recommendation_engine(recommendations_file: Optional[Path] = None) -> RecommendationEngine:
    """
    Get singleton instance of RecommendationEngine
    
    Args:
        recommendations_file (Path, optional): Path to recommendations JSON file.
                                               Only used on first call.
    
    Returns:
        RecommendationEngine: Singleton instance
    """
    global _recommendation_engine
    
    if _recommendation_engine is None:
        _recommendation_engine = RecommendationEngine(recommendations_file)
    
    return _recommendation_engine


def get_recommendation(disease_class: str) -> Dict[str, str]:
    """
    Convenience function to get recommendation for a disease class
    
    Args:
        disease_class (str): Disease class name
    
    Returns:
        Dict[str, str]: Recommendation dictionary
    
    Raises:
        RecommendationNotFoundError: If disease class not found
    """
    engine = get_recommendation_engine()
    return engine.get_recommendation(disease_class)


# Example usage
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        # Initialize recommendation engine
        engine = RecommendationEngine()
        
        print("=" * 80)
        print("Recommendation Engine - Example Usage")
        print("=" * 80)
        
        # Get all disease classes
        disease_classes = engine.get_disease_classes()
        print(f"\nTotal disease classes: {len(disease_classes)}")
        print(f"Classes: {', '.join(disease_classes)}")
        
        # Get recommendation for Early Blight
        print("\n" + "=" * 80)
        print("Example: Early Blight Recommendation")
        print("=" * 80)
        
        recommendation = engine.get_recommendation("Early_Blight")
        print(f"\nTên tiếng Việt: {recommendation['nameVi']}")
        print(f"Tên tiếng Anh: {recommendation['nameEn']}")
        print(f"\nTriệu chứng:\n{recommendation['symptoms']}")
        print(f"\nNguyên nhân:\n{recommendation['cause']}")
        print(f"\nBiện pháp xử lý:\n{recommendation['treatment']}")
        print(f"\nPhòng ngừa:\n{recommendation['prevention']}")
        
        # Test individual getter methods
        print("\n" + "=" * 80)
        print("Example: Individual Getter Methods")
        print("=" * 80)
        
        print(f"\nSymptoms for Late_Blight:")
        print(engine.get_symptoms("Late_Blight"))
        
        print(f"\nTreatment for Bacterial_Spot:")
        print(engine.get_treatment("Bacterial_Spot"))
        
        print(f"\nPrevention for Healthy:")
        print(engine.get_prevention("Healthy"))
        
        # Test error handling
        print("\n" + "=" * 80)
        print("Example: Error Handling")
        print("=" * 80)
        
        try:
            engine.get_recommendation("Invalid_Disease")
        except RecommendationNotFoundError as e:
            print(f"\nExpected error: {e}")
        
        print("\n" + "=" * 80)
        print("All tests completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        raise

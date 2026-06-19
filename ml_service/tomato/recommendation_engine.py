"""
Recommendation engine for Tomato Disease Detection.

Loads static Vietnamese treatment and prevention guidance from
`data/recommendations.json`.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config


RECOMMENDATIONS_FILE = config.RECOMMENDATIONS_FILE
DISEASE_CLASSES = config.DISEASE_CLASSES

logger = logging.getLogger(__name__)


class RecommendationEngineError(Exception):
    """Base exception for recommendation engine errors."""


class RecommendationNotFoundError(RecommendationEngineError):
    """Raised when recommendation for a disease class is not found."""


class RecommendationEngine:
    """
    Load and retrieve tomato disease recommendations by class name.
    """

    def __init__(self, recommendations_file: Optional[Path] = None):
        self.recommendations_file = recommendations_file or RECOMMENDATIONS_FILE
        self.recommendations: Dict[str, Dict] = {}
        self._load_recommendations()
        self._validate_recommendations()
        logger.info(
            "Recommendation engine initialized with %s classes",
            len(self.recommendations),
        )

    def _load_recommendations(self):
        try:
            if not self.recommendations_file.exists():
                raise RecommendationEngineError(
                    f"Recommendations file not found: {self.recommendations_file}"
                )

            with open(self.recommendations_file, "r", encoding="utf-8") as handle:
                self.recommendations = json.load(handle)

            logger.info("Loaded recommendations from %s", self.recommendations_file)

        except json.JSONDecodeError as exc:
            raise RecommendationEngineError(
                f"Invalid JSON in recommendations file: {exc}"
            ) from exc
        except RecommendationEngineError:
            raise
        except Exception as exc:
            raise RecommendationEngineError(
                f"Error loading recommendations file: {exc}"
            ) from exc

    def _validate_recommendations(self):
        required_fields = [
            "nameVi",
            "nameEn",
            "symptoms",
            "cause",
            "treatment",
            "prevention",
        ]

        missing_classes = set(DISEASE_CLASSES) - set(self.recommendations.keys())
        if missing_classes:
            raise RecommendationEngineError(
                f"Missing recommendations for disease classes: {missing_classes}"
            )

        for disease_class, recommendation in self.recommendations.items():
            missing_fields = set(required_fields) - set(recommendation.keys())
            if missing_fields:
                raise RecommendationEngineError(
                    f"Missing fields in recommendation for {disease_class}: "
                    f"{missing_fields}"
                )

            for field in required_fields:
                value = recommendation[field]
                if not isinstance(value, str) or not value.strip():
                    raise RecommendationEngineError(
                        f"Empty or invalid field '{field}' in recommendation "
                        f"for {disease_class}"
                    )

        logger.info("All recommendations validated successfully")

    def get_recommendation(self, disease_class: str) -> Dict[str, str]:
        if disease_class not in self.recommendations:
            raise RecommendationNotFoundError(
                f"Không tìm thấy khuyến nghị cho bệnh: {disease_class}"
            )

        return self.recommendations[disease_class].copy()

    def get_all_recommendations(self) -> Dict[str, Dict[str, str]]:
        return self.recommendations.copy()

    def get_disease_classes(self) -> List[str]:
        return list(self.recommendations.keys())

    def has_recommendation(self, disease_class: str) -> bool:
        return disease_class in self.recommendations

    def get_symptoms(self, disease_class: str) -> str:
        return self.get_recommendation(disease_class)["symptoms"]

    def get_treatment(self, disease_class: str) -> str:
        return self.get_recommendation(disease_class)["treatment"]

    def get_prevention(self, disease_class: str) -> str:
        return self.get_recommendation(disease_class)["prevention"]

    def get_cause(self, disease_class: str) -> str:
        return self.get_recommendation(disease_class)["cause"]


_recommendation_engine: Optional[RecommendationEngine] = None


def get_recommendation_engine(
    recommendations_file: Optional[Path] = None,
) -> RecommendationEngine:
    """Get the global recommendation engine instance."""
    global _recommendation_engine

    if _recommendation_engine is None:
        _recommendation_engine = RecommendationEngine(recommendations_file)

    return _recommendation_engine


def get_recommendation(disease_class: str) -> Dict[str, str]:
    """Get recommendation for one disease class."""
    return get_recommendation_engine().get_recommendation(disease_class)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    engine = RecommendationEngine()

    print("=" * 80)
    print("Recommendation Engine - Example Usage")
    print("=" * 80)

    disease_classes = engine.get_disease_classes()
    print(f"\nTotal disease classes: {len(disease_classes)}")
    print(f"Classes: {', '.join(disease_classes)}")

    recommendation = engine.get_recommendation("Early_Blight")
    print("\nExample: Early Blight Recommendation")
    print(f"Tên tiếng Việt: {recommendation['nameVi']}")
    print(f"Tên tiếng Anh: {recommendation['nameEn']}")
    print(f"\nTriệu chứng:\n{recommendation['symptoms']}")
    print(f"\nNguyên nhân:\n{recommendation['cause']}")
    print(f"\nBiện pháp xử lý:\n{recommendation['treatment']}")
    print(f"\nPhòng ngừa:\n{recommendation['prevention']}")

"""YOLOv8 compatibility classifier for the Tomato ML service.

The Flask API historically imported ``classifier.get_classifier()`` and called
``predict_top_k()``.  This module keeps that public interface while delegating
inference to the YOLOv8 detector implementation in ``yolo_detector.py``.
"""

from __future__ import annotations

import os
import sys


if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from yolo_detector import TomatoDiseaseDetector


BEST_MODEL_PATH = config.YOLO_MODEL_PATH
NUM_CLASSES = config.NUM_CLASSES
TOP_K = config.TOP_K
get_device = config.get_device


class TomatoDiseaseClassifier(TomatoDiseaseDetector):
    """Backward-compatible name for the YOLOv8 tomato disease detector."""


_classifier_instance = None


def get_classifier():
    """Get the global YOLOv8 detector using the old classifier singleton name."""
    global _classifier_instance

    if _classifier_instance is None:
        _classifier_instance = TomatoDiseaseClassifier()

    return _classifier_instance


def classify_image(image_path, top_k=True):
    """Classify/detect disease in a single image."""
    classifier = get_classifier()
    return classifier.predict_top_k(image_path) if top_k else classifier.predict(image_path)


if __name__ == "__main__":
    print("=" * 80)
    print("Tomato Disease YOLOv8 Detector - Test")
    print("=" * 80)

    if not BEST_MODEL_PATH.exists():
        print(f"\nYOLOv8 checkpoint not found: {BEST_MODEL_PATH}")
        print("Place best.pt at tomato/models/yolo_best.pt or set YOLO_MODEL_PATH.")
        sys.exit(1)

    classifier = TomatoDiseaseClassifier()
    print(f"Model: {BEST_MODEL_PATH}")
    print(f"Device: {classifier.device}")
    print(f"Number of classes: {NUM_CLASSES}")

    if len(sys.argv) > 1:
        result = classifier.predict_top_k(sys.argv[1])
        print("\nPrediction result:")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"Detections: {len(result.get('detections', []))}")
        for idx, pred in enumerate(result["top_k_predictions"], 1):
            print(f"  {idx}. {pred['class']} - {pred['confidence']:.2f}%")
    else:
        print("\nUsage: python classifier.py <image_path>")

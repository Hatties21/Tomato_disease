"""
YOLOv8 Detection-based Classifier for Tomato Disease Detection.

Wraps a YOLOv8 detection model to provide the same interface as the CNN classifier.
Detection results are aggregated into image-level classification.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from __init__ import DISEASE_CLASSES, DISEASE_NAMES_VI, DISEASE_NAMES_EN


YOLO_MODEL_PATH = config.MODELS_DIR / "yolov8_best.pt"
CONFIDENCE_THRESHOLD = 0.25


class YOLOTomatoClassifier:
    """
    YOLOv8 detection-based classifier for tomato disease.
    
    Aggregates bounding box detections into a single image-level prediction.
    Strategy:
    - If detections found: use the class with highest total confidence area
    - If no detections: report as "Healthy" with low confidence
    """

    def __init__(self, model_path=None, device=None):
        self.model_path = Path(model_path) if model_path else YOLO_MODEL_PATH
        self.device = device if device else self._get_device()
        self.class_names = DISEASE_CLASSES
        self.model = None
        self._load_model()

    def _get_device(self):
        """Get inference device."""
        import torch
        device_cfg = os.getenv("DEVICE", "auto")
        if device_cfg == "auto":
            return 0 if torch.cuda.is_available() else "cpu"
        elif device_cfg == "cuda":
            import torch
            return 0 if torch.cuda.is_available() else "cpu"
        return "cpu"

    def _load_model(self):
        """Load YOLOv8 model."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLOv8 model không tồn tại: {self.model_path}\n"
                "Vui lòng đặt model tại tomato/models/yolov8_best.pt"
            )

        try:
            from ultralytics import YOLO
            print(f"Loading YOLOv8 model from: {self.model_path}")
            self.model = YOLO(str(self.model_path))
            print(f"YOLOv8 model loaded successfully (device: {self.device})")
        except Exception as exc:
            raise RuntimeError(f"Failed to load YOLOv8 model: {exc}") from exc

    def _aggregate_detections(self, results):
        """
        Aggregate YOLOv8 detection results into image-level classification.
        
        Strategy: weighted vote by confidence * area for each class.
        Returns sorted class scores.
        """
        class_scores = {cls: 0.0 for cls in self.class_names}
        class_max_conf = {cls: 0.0 for cls in self.class_names}
        detection_count = 0

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for i in range(len(boxes)):
                cls_idx = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                
                if cls_idx >= len(self.class_names):
                    continue

                cls_name = self.class_names[cls_idx]
                
                # Weight by confidence
                class_scores[cls_name] += conf
                class_max_conf[cls_name] = max(class_max_conf[cls_name], conf)
                detection_count += 1

        return class_scores, class_max_conf, detection_count

    def predict(self, image_path):
        """Predict the most likely disease class for a single image."""
        start_time = time.time()

        results = self.model.predict(
            source=str(image_path),
            conf=CONFIDENCE_THRESHOLD,
            device=self.device,
            verbose=False,
        )

        class_scores, class_max_conf, det_count = self._aggregate_detections(results)

        if det_count == 0:
            # No detections - likely healthy or unclear
            predicted_class = "Healthy"
            confidence = 40.0  # Low confidence since no detection
        else:
            # Use class with highest max confidence
            predicted_class = max(class_max_conf, key=class_max_conf.get)
            confidence = class_max_conf[predicted_class] * 100

        return {
            "predicted_class": predicted_class,
            "predicted_class_vi": DISEASE_NAMES_VI[predicted_class],
            "predicted_class_en": DISEASE_NAMES_EN[predicted_class],
            "confidence": round(confidence, 2),
            "all_probabilities": {k: round(v * 100, 2) for k, v in class_max_conf.items()},
            "inference_time": round(time.time() - start_time, 3),
            "detection_count": det_count,
        }

    def predict_top_k(self, image_path, k=None):
        """
        Predict top-k disease classes with detection aggregation.
        Compatible with CNN classifier interface.
        """
        if k is None:
            k = config.TOP_K

        start_time = time.time()

        results = self.model.predict(
            source=str(image_path),
            conf=CONFIDENCE_THRESHOLD,
            device=self.device,
            verbose=False,
        )

        class_scores, class_max_conf, det_count = self._aggregate_detections(results)

        # Sort by max confidence
        sorted_classes = sorted(
            class_max_conf.items(), key=lambda x: x[1], reverse=True
        )

        # If no detections, default to Healthy
        if det_count == 0:
            sorted_classes = [("Healthy", 0.40)] + [
                (cls, 0.0) for cls in self.class_names if cls != "Healthy"
            ]

        # Build top-k predictions
        top_k_predictions = []
        for i, (cls_name, max_conf) in enumerate(sorted_classes[:k]):
            conf_pct = max_conf * 100 if det_count > 0 else (40.0 if i == 0 else 0.0)
            top_k_predictions.append({
                "class": cls_name,
                "class_vi": DISEASE_NAMES_VI[cls_name],
                "class_en": DISEASE_NAMES_EN[cls_name],
                "confidence": round(conf_pct, 2),
                "raw_confidence": round(conf_pct, 2),
            })

        predicted_class = top_k_predictions[0]["class"]
        raw_confidence = top_k_predictions[0]["raw_confidence"]

        # Simple quality/reliability check
        is_reliable = raw_confidence >= 50.0 and det_count > 0
        warnings = []

        if det_count == 0:
            warnings.append("Không phát hiện đối tượng nào trong ảnh")
            is_reliable = False
        elif raw_confidence < 50.0:
            warnings.append("Độ tin cậy thấp - kết quả có thể không chính xác")

        # OOD detection based on confidence
        if raw_confidence < 30.0:
            ood_action = "REJECT"
            confidence_level = "LOW"
        elif raw_confidence < 50.0:
            ood_action = "WARNING"
            confidence_level = "MEDIUM"
        else:
            ood_action = "ACCEPT"
            confidence_level = "HIGH"

        inference_time = round(time.time() - start_time, 3)

        return {
            "predicted_class": predicted_class,
            "predicted_class_vi": DISEASE_NAMES_VI[predicted_class],
            "predicted_class_en": DISEASE_NAMES_EN[predicted_class],
            "confidence": round(raw_confidence, 2),
            "raw_confidence": round(raw_confidence, 2),
            "top_k_predictions": top_k_predictions,
            "inference_time": inference_time,
            "ood_detection": {
                "is_ood": ood_action != "ACCEPT",
                "confidence_level": confidence_level,
                "ood_score": round(1.0 - (raw_confidence / 100.0), 3),
                "action": ood_action,
                "metrics": {"detection_count": det_count},
            },
            "quality_check": {
                "overall_quality": "GOOD" if det_count > 0 else "POOR",
                "quality_score": 1.0 if det_count > 0 else 0.5,
                "action": "ACCEPT" if det_count > 0 else "WARNING",
                "issues": [] if det_count > 0 else ["no_detections"],
            },
            "warnings": warnings,
            "is_reliable": is_reliable,
            "calibration": {
                "ood_adjustment": 1.0,
                "quality_adjustment": 1.0 if det_count > 0 else 0.5,
                "total_adjustment": 1.0 if det_count > 0 else 0.5,
            },
            "detection_details": {
                "count": det_count,
                "boxes": self._get_box_details(results) if det_count > 0 else [],
            },
        }

    def _get_box_details(self, results):
        """Extract bounding box details for response."""
        boxes_info = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_idx = int(boxes.cls[i].item())
                if cls_idx >= len(self.class_names):
                    continue
                box = boxes.xyxy[i].cpu().numpy().tolist()
                boxes_info.append({
                    "class": self.class_names[cls_idx],
                    "confidence": round(float(boxes.conf[i].item()) * 100, 2),
                    "bbox": [round(c, 1) for c in box],
                })
        return boxes_info

    def generate_detection_overlay(self, image_path, output_dir=None):
        """
        Generate annotated image with bounding boxes (replaces GradCAM).
        Returns paths to heatmap-equivalent visualizations.
        """
        if output_dir is None:
            output_dir = config.HEATMAPS_DIR
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = self.model.predict(
            source=str(image_path),
            conf=CONFIDENCE_THRESHOLD,
            device=self.device,
            verbose=False,
        )

        # Get annotated image from YOLO
        annotated = results[0].plot()

        # Save overlay
        timestamp = int(time.time() * 1000)
        basename = Path(image_path).stem
        overlay_filename = f"{basename}_{timestamp}_overlay.jpg"
        overlay_path = output_dir / overlay_filename

        cv2.imwrite(str(overlay_path), annotated)

        # Generate a simple "heatmap" from detection confidence areas
        img = cv2.imread(str(image_path))
        if img is not None:
            heatmap = np.zeros(img.shape[:2], dtype=np.float32)
            
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                    heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], conf)

            # Normalize and colorize
            if heatmap.max() > 0:
                heatmap_norm = (heatmap / heatmap.max() * 255).astype(np.uint8)
            else:
                heatmap_norm = np.zeros_like(heatmap, dtype=np.uint8)

            heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
            
            heatmap_filename = f"{basename}_{timestamp}_heatmap.jpg"
            heatmap_path = output_dir / heatmap_filename
            cv2.imwrite(str(heatmap_path), heatmap_color)
        else:
            heatmap_path = None

        return {
            "heatmap_path": str(heatmap_path) if heatmap_path else None,
            "overlay_path": str(overlay_path),
            "heatmap": None,
            "leaf_mask": None,
        }


_yolo_classifier_instance = None


def get_yolo_classifier():
    """Get the global YOLO classifier instance."""
    global _yolo_classifier_instance
    if _yolo_classifier_instance is None:
        _yolo_classifier_instance = YOLOTomatoClassifier()
    return _yolo_classifier_instance


if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 Tomato Disease Classifier - Test")
    print("=" * 60)

    if not YOLO_MODEL_PATH.exists():
        print(f"\nModel not found: {YOLO_MODEL_PATH}")
        sys.exit(1)

    classifier = YOLOTomatoClassifier()
    print(f"\nModel: YOLOv8 Detection")
    print(f"Device: {classifier.device}")
    print(f"Classes: {', '.join(DISEASE_CLASSES)}")

    if len(sys.argv) > 1:
        test_image = sys.argv[1]
        print(f"\nTesting: {test_image}")
        result = classifier.predict_top_k(test_image, k=3)

        print(f"\nPredicted: {result['predicted_class_vi']} ({result['predicted_class']})")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"Detections: {result['detection_details']['count']}")
        print(f"Inference: {result['inference_time']:.3f}s")

        print("\nTop-3:")
        for i, pred in enumerate(result["top_k_predictions"], 1):
            print(f"  {i}. {pred['class_vi']} - {pred['confidence']:.2f}%")
    else:
        print("\nUsage: python yolo_classifier.py <image_path>")

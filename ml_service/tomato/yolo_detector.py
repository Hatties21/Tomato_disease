"""
YOLOv8 Detector for Tomato Disease Detection.

This module wraps ultralytics YOLO for object-detection-based inference,
providing the same interface as TomatoDiseaseClassifier so the Flask API
(server.py) requires minimal changes.

Key differences from CNN classification:
- Output includes bounding boxes (position of diseased regions).
- Multiple detections per image are possible.
- The "primary" prediction is the highest-confidence detection.
- If nothing is detected the result defaults to "Healthy".
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from __init__ import DISEASE_CLASSES, DISEASE_NAMES_VI, DISEASE_NAMES_EN


# Default confidence threshold below which detections are discarded.
YOLO_CONF_THRESHOLD = config.YOLO_CONF_THRESHOLD

# IoU threshold for NMS
YOLO_IOU_THRESHOLD = config.YOLO_IOU_THRESHOLD

# Image size for YOLOv8 inference
YOLO_IMGSZ = config.YOLO_IMGSZ
LEAF_CROP_CONF_THRESHOLD = float(os.getenv("LEAF_CROP_CONF_THRESHOLD", "0.45"))
MAX_LEAF_CROPS = int(os.getenv("MAX_LEAF_CROPS", "8"))
TOP_K_EVIDENCE_THRESHOLD = float(os.getenv("TOP_K_EVIDENCE_THRESHOLD", "0.005"))

FULL_LEAF_BBOX_CLASSES = {
    "Healthy",
    "Yellow_Leaf_Curl_Virus",
}

LOCALIZED_DISEASE_CLASSES = {
    "Bacterial_Spot",
    "Early_Blight",
    "Late_Blight",
    "Leaf_Mold",
    "Mosaic_Virus",
    "Septoria_Leaf_Spot",
    "Spider_Mites",
    "Target_Spot",
}


class TomatoDiseaseDetector:
    """
    YOLOv8-based detector for tomato disease detection.

    Provides the same public API as TomatoDiseaseClassifier:
    - predict(image_path) -> dict
    - predict_top_k(image_path, k=3) -> dict
    - predict_batch(image_paths) -> list[dict]

    Plus detection-specific extras:
    - detect(image_path) -> list of raw detections
    - generate_annotated_image(image_path, detections) -> path to annotated image
    """

    def __init__(self, model_path=None, device=None):
        self.model_path = Path(model_path) if model_path else config.YOLO_MODEL_PATH
        self.device = device or self._get_device_str()
        self.class_names = DISEASE_CLASSES
        self.model = None

        self._load_model()

    @staticmethod
    def _get_device_str():
        """Return device string compatible with ultralytics ('cuda:0', 'cpu')."""
        device = config.get_device()
        return str(device)

    def _load_model(self):
        """Load YOLOv8 model from .pt checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLOv8 model không tồn tại: {self.model_path}\n"
                "Vui lòng đặt best.pt tại tomato/models/yolo_best.pt "
                "hoặc set YOLO_MODEL_PATH environment variable."
            )

        try:
            from ultralytics import YOLO

            print(f"Loading YOLOv8 model from: {self.model_path}")
            self.model = YOLO(str(self.model_path))
            print(f"YOLOv8 model loaded successfully on {self.device}")
        except Exception as exc:
            raise RuntimeError(f"Failed to load YOLOv8 model: {exc}") from exc

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def detect(self, image_path, conf=None, iou=None):
        """
        Run YOLOv8 inference on a single image.

        Returns:
            list[dict]: Each detection has keys:
                - class_idx (int)
                - class_name (str)
                - confidence (float, 0-100)
                - bbox (list[float]): [x1, y1, x2, y2] in pixels
                - area_ratio (float): fraction of image area covered by bbox
        """
        if conf is None:
            conf = YOLO_CONF_THRESHOLD
        if iou is None:
            iou = YOLO_IOU_THRESHOLD

        results = self.model.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            imgsz=YOLO_IMGSZ,
            device=self.device,
            verbose=False,
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            img_h, img_w = result.orig_shape
            img_area = img_h * img_w

            for detection_index, box in enumerate(result.boxes):
                cls_idx = int(box.cls.item())
                conf_val = box.conf.item() * 100
                xyxy = box.xyxy[0].cpu().numpy().tolist()

                # Calculate area ratio
                box_w = xyxy[2] - xyxy[0]
                box_h = xyxy[3] - xyxy[1]
                area_ratio = (box_w * box_h) / img_area

                # Map class index to name
                class_name = self.class_names[cls_idx] if cls_idx < len(self.class_names) else f"class_{cls_idx}"

                detections.append({
                    "class_idx": cls_idx,
                    "class_name": class_name,
                    "confidence": round(conf_val, 2),
                    "bbox": [round(v, 1) for v in xyxy],
                    "area_ratio": round(area_ratio, 4),
                    "detection_source": "full_image",
                    "parent_detection_id": f"full_image_{detection_index}",
                })

        image = cv2.imread(str(image_path))
        if image is not None and not detections:
            detections = self._detect_from_leaf_crops(image, iou=iou)

        if image is not None:
            localized = []
            for detection in detections:
                localized.extend(self._localize_detection(image, detection))
            detections = localized

        # Sort by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def _detect_from_leaf_crops(self, image, iou):
        """Retry inference on leaf-rich, fruit-light crops from a scene image."""
        candidates = self._find_leaf_crop_candidates(image)
        if not candidates:
            return []

        results = self.model.predict(
            source=[candidate["image"] for candidate in candidates],
            conf=max(0.20, LEAF_CROP_CONF_THRESHOLD - 0.15),
            iou=iou,
            imgsz=YOLO_IMGSZ,
            device=self.device,
            verbose=False,
        )

        image_h, image_w = image.shape[:2]
        image_area = float(image_h * image_w)
        detections = []

        for crop_index, (candidate, result) in enumerate(zip(candidates, results)):
            offset_x, offset_y = candidate["x"], candidate["y"]
            for detection_index, box in enumerate(result.boxes):
                confidence = float(box.conf.item())
                if confidence < LEAF_CROP_CONF_THRESHOLD:
                    continue

                class_idx = int(box.cls.item())
                class_name = (
                    self.class_names[class_idx]
                    if class_idx < len(self.class_names)
                    else f"class_{class_idx}"
                )
                crop_box = box.xyxy[0].cpu().numpy().tolist()
                x1 = max(0.0, crop_box[0] + offset_x)
                y1 = max(0.0, crop_box[1] + offset_y)
                x2 = min(float(image_w), crop_box[2] + offset_x)
                y2 = min(float(image_h), crop_box[3] + offset_y)
                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "class_idx": class_idx,
                    "class_name": class_name,
                    "confidence": round(confidence * 100, 2),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "area_ratio": round(((x2 - x1) * (y2 - y1)) / image_area, 4),
                    "detection_source": "leaf_crop_fallback",
                    "crop_score": candidate["score"],
                    "parent_detection_id": f"leaf_crop_{crop_index}_{detection_index}",
                })

        return self._deduplicate_detections(detections)

    def _collect_class_evidence(self, image_path, detections):
        """
        Collect low-threshold class evidence for meaningful top-k alternatives.

        These scores are detector confidences, not a softmax probability
        distribution. They are kept separate from the stricter detections used
        for diagnosis acceptance and bounding-box visualization.
        """
        image = cv2.imread(str(image_path))
        if image is None:
            return {}

        uses_crop_fallback = any(
            detection.get("detection_source") == "leaf_crop_fallback"
            for detection in detections
        )

        if uses_crop_fallback:
            candidates = self._find_leaf_crop_candidates(image)
            sources = [candidate["image"] for candidate in candidates]
            evidence_source = "leaf_crop_low_threshold"
        else:
            sources = [str(image_path)]
            evidence_source = "full_image_low_threshold"

        if not sources:
            return {}

        results = self.model.predict(
            source=sources,
            conf=TOP_K_EVIDENCE_THRESHOLD,
            iou=YOLO_IOU_THRESHOLD,
            imgsz=YOLO_IMGSZ,
            device=self.device,
            verbose=False,
            max_det=100,
        )

        evidence = {}
        for result in results:
            for box in result.boxes:
                class_idx = int(box.cls.item())
                if class_idx >= len(self.class_names):
                    continue

                class_name = self.class_names[class_idx]
                confidence = float(box.conf.item()) * 100.0
                current = evidence.get(class_name)
                if current is None or confidence > current["confidence"]:
                    evidence[class_name] = {
                        "confidence": confidence,
                        "source": evidence_source,
                    }

        for detection in detections:
            class_name = detection["class_name"]
            confidence = float(detection["confidence"])
            current = evidence.get(class_name)
            if current is None or confidence > current["confidence"]:
                evidence[class_name] = {
                    "confidence": confidence,
                    "source": detection.get("detection_source", "accepted_detection"),
                }

        return evidence

    @staticmethod
    def _find_leaf_crop_candidates(image):
        """
        Build overlapping scene crops and rank them by leaf-like pixels.

        Red/orange fruit pixels are penalized so the fallback favors foliage
        rather than centered tomatoes.
        """
        image_h, image_w = image.shape[:2]
        candidates = []

        for scale in (0.38, 0.50, 0.62):
            crop_w = max(160, int(round(image_w * scale)))
            crop_h = max(160, int(round(image_h * scale)))
            crop_w = min(crop_w, image_w)
            crop_h = min(crop_h, image_h)

            center_x_values = np.linspace(crop_w / 2, image_w - crop_w / 2, 5)
            center_y_values = np.linspace(crop_h / 2, image_h - crop_h / 2, 4)

            for center_y in center_y_values:
                for center_x in center_x_values:
                    x = int(round(center_x - crop_w / 2))
                    y = int(round(center_y - crop_h / 2))
                    x = max(0, min(x, image_w - crop_w))
                    y = max(0, min(y, image_h - crop_h))
                    crop = image[y:y + crop_h, x:x + crop_w]

                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    hue, saturation, value = cv2.split(hsv)
                    green = (
                        (hue >= 25)
                        & (hue <= 100)
                        & (saturation >= 35)
                        & (value >= 25)
                    )
                    fruit = (
                        (
                            ((hue <= 20) | (hue >= 170))
                            & (saturation >= 90)
                            & (value >= 60)
                        )
                        | (
                            (hue >= 5)
                            & (hue <= 25)
                            & (saturation >= 100)
                            & (value >= 100)
                        )
                    )

                    green_ratio = float(np.mean(green))
                    fruit_ratio = float(np.mean(fruit))
                    texture = float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
                    score = green_ratio - 0.8 * fruit_ratio + 0.1 * min(texture / 64.0, 1.0)

                    if green_ratio < 0.18 or fruit_ratio > 0.38:
                        continue

                    candidates.append({
                        "score": round(score, 4),
                        "x": x,
                        "y": y,
                        "width": crop_w,
                        "height": crop_h,
                        "image": crop,
                    })

        candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
        selected = []
        for candidate in candidates:
            if all(
                TomatoDiseaseDetector._box_iou(
                    (
                        candidate["x"],
                        candidate["y"],
                        candidate["x"] + candidate["width"],
                        candidate["y"] + candidate["height"],
                    ),
                    (
                        existing["x"],
                        existing["y"],
                        existing["x"] + existing["width"],
                        existing["y"] + existing["height"],
                    ),
                ) < 0.55
                for existing in selected
            ):
                selected.append(candidate)
            if len(selected) >= MAX_LEAF_CROPS:
                break

        return selected

    @staticmethod
    def _deduplicate_detections(detections):
        kept = []
        for detection in sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True,
        ):
            duplicate = any(
                detection["class_name"] == existing["class_name"]
                and TomatoDiseaseDetector._box_iou(
                    detection["bbox"],
                    existing["bbox"],
                ) >= 0.45
                for existing in kept
            )
            if not duplicate:
                kept.append(detection)
        return kept

    @staticmethod
    def _box_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        intersection_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        intersection_h = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection = intersection_w * intersection_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _clamp_bbox_for_drawing(bbox, image_w, image_h):
        """Convert model xyxy coordinates to safe OpenCV draw/mask coordinates."""
        x1, y1, x2, y2 = [float(value) for value in bbox]

        mask_x1 = max(0, min(image_w, int(np.floor(x1))))
        mask_y1 = max(0, min(image_h, int(np.floor(y1))))
        mask_x2 = max(0, min(image_w, int(np.ceil(x2))))
        mask_y2 = max(0, min(image_h, int(np.ceil(y2))))

        if mask_x2 <= mask_x1 or mask_y2 <= mask_y1:
            return None

        draw_x1 = min(image_w - 1, mask_x1)
        draw_y1 = min(image_h - 1, mask_y1)
        draw_x2 = min(image_w - 1, max(draw_x1, mask_x2 - 1))
        draw_y2 = min(image_h - 1, max(draw_y1, mask_y2 - 1))

        return (draw_x1, draw_y1, draw_x2, draw_y2), (mask_x1, mask_y1, mask_x2, mask_y2)

    @staticmethod
    def _compute_leaf_and_lesion_masks(roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        leaf_mask = (
            ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 105))
            & (hsv[:, :, 1] >= 25)
            & (hsv[:, :, 2] >= 20)
        )
        if np.mean(leaf_mask) < 0.04:
            return None, None

        component_mask = leaf_mask.astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            component_mask,
            connectivity=8,
        )
        if count <= 1:
            return None, None

        center_label = labels[roi.shape[0] // 2, roi.shape[1] // 2]
        if center_label == 0:
            center_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        leaf_mask = labels == center_label

        leaf_kernel_size = max(3, int(round(min(roi.shape[:2]) * 0.012)))
        if leaf_kernel_size % 2 == 0:
            leaf_kernel_size += 1
        leaf_kernel = np.ones((leaf_kernel_size, leaf_kernel_size), np.uint8)
        leaf_mask = cv2.morphologyEx(
            leaf_mask.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            leaf_kernel,
            iterations=2,
        ) > 0
        leaf_mask = cv2.erode(
            leaf_mask.astype(np.uint8) * 255,
            np.ones((3, 3), np.uint8),
            iterations=1,
        ) > 0

        leaf_pixels = lab[leaf_mask]
        median_color = np.median(leaf_pixels, axis=0)
        color_distance = np.linalg.norm(lab - median_color, axis=2)
        color_threshold = max(16.0, float(np.percentile(color_distance[leaf_mask], 72)))

        local_mean = cv2.GaussianBlur(gray, (0, 0), 5)
        texture = cv2.absdiff(gray, local_mean)
        texture_threshold = max(10.0, float(np.percentile(texture[leaf_mask], 78)))

        lesion_mask = (
            leaf_mask
            & ((color_distance >= color_threshold) | (texture >= texture_threshold))
        ).astype(np.uint8) * 255

        short_side = min(roi.shape[:2])
        kernel_size = max(3, int(round(short_side * 0.008)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel)
        lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        lesion_mask[~leaf_mask] = 0

        return leaf_mask, lesion_mask

    @staticmethod
    def _compute_lesion_mask(roi):
        _, lesion_mask = TomatoDiseaseDetector._compute_leaf_and_lesion_masks(roi)
        return lesion_mask

    @staticmethod
    def _localize_detection(image, detection):
        """
        Refine leaf-level training boxes into visible lesion regions.

        The original YOLO labels cover whole leaves. For spot-like diseases,
        color and local-texture outliers inside that box provide a more useful
        visualization without changing the predicted disease class.
        """
        if detection["class_name"] in FULL_LEAF_BBOX_CLASSES:
            detection["bbox_source"] = "model"
            return [detection]

        if detection["class_name"] not in LOCALIZED_DISEASE_CLASSES:
            detection["bbox_source"] = "model"
            return [detection]

        image_h, image_w = image.shape[:2]
        x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_w, x2), min(image_h, y2)
        roi = image[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 24 or roi.shape[1] < 24:
            detection["bbox_source"] = "model"
            return [detection]

        leaf_mask, lesion_mask = TomatoDiseaseDetector._compute_leaf_and_lesion_masks(roi)
        if leaf_mask is None or lesion_mask is None:
            detection["bbox_source"] = "model"
            return [detection]

        contours, _ = cv2.findContours(
            lesion_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        roi_area = float(roi.shape[0] * roi.shape[1])
        min_area = max(20.0, roi_area * 0.002)  # Lowered from 0.004 to detect smaller lesions
        max_area = roi_area * 0.45  # Increased from 0.38 to allow larger lesions
        leaf_distance = cv2.distanceTransform(
            leaf_mask.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        candidates = []
        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if not min_area <= contour_area <= max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(contour)
            padding = max(1, int(round(max(bw, bh) * 0.03)))
            local_x1 = max(0, bx - padding)
            local_y1 = max(0, by - padding)
            local_x2 = min(roi.shape[1], bx + bw + padding)
            local_y2 = min(roi.shape[0], by + bh + padding)
            box_area = max(1, (local_x2 - local_x1) * (local_y2 - local_y1))

            leaf_coverage = float(np.mean(
                leaf_mask[local_y1:local_y2, local_x1:local_x2]
            ))
            lesion_density = float(np.count_nonzero(
                lesion_mask[local_y1:local_y2, local_x1:local_x2]
            ) / box_area)

            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            center_x = int(round(moments["m10"] / moments["m00"]))
            center_y = int(round(moments["m01"] / moments["m00"]))
            center_x = max(0, min(center_x, roi.shape[1] - 1))
            center_y = max(0, min(center_y, roi.shape[0] - 1))
            center_depth = float(leaf_distance[center_y, center_x])
            normalized_x = abs(center_x - roi.shape[1] / 2) / max(1.0, roi.shape[1] / 2)
            normalized_y = abs(center_y - roi.shape[0] / 2) / max(1.0, roi.shape[0] / 2)
            edge_proximity = max(normalized_x, normalized_y)

            min_depth = max(1.5, min(roi.shape[:2]) * 0.006)
            if (
                leaf_coverage < 0.70  # Lowered from 0.82 to accept more candidates
                or lesion_density < 0.12  # Lowered from 0.16 for smaller lesions
                or center_depth < min_depth
                or edge_proximity > 0.85  # Increased from 0.78 to include edge lesions
            ):
                continue

            score = (
                contour_area
                * leaf_coverage
                * lesion_density
                * min(1.0, center_depth / (min_depth * 3.0))
                * (1.0 - 0.45 * edge_proximity)
            )
            candidates.append({
                "contour": contour,
                "bbox": (local_x1, local_y1, local_x2, local_y2),
                "contour_area": contour_area,
                "leaf_coverage": leaf_coverage,
                "lesion_density": lesion_density,
                "center_depth": center_depth,
                "edge_proximity": edge_proximity,
                "score": score,
            })

        candidates.sort(key=lambda item: item["score"], reverse=True)
        refined = []
        for lesion_index, candidate in enumerate(candidates[:20]):  # Increased from 8 to 20 lesions
            local_x1, local_y1, local_x2, local_y2 = candidate["bbox"]
            rx1 = max(x1, x1 + local_x1)
            ry1 = max(y1, y1 + local_y1)
            rx2 = min(x2, x1 + local_x2)
            ry2 = min(y2, y1 + local_y2)
            contour_area_ratio = candidate["contour_area"] / float(image_h * image_w)
            refined.append({
                **detection,
                "model_bbox": detection["bbox"],
                "bbox": [float(rx1), float(ry1), float(rx2), float(ry2)],
                "area_ratio": round(contour_area_ratio, 4),
                "bbox_source": "lesion_postprocess",
                "lesion_index": lesion_index,
                "leaf_coverage": round(candidate["leaf_coverage"], 3),
                "lesion_density": round(candidate["lesion_density"], 3),
                "edge_proximity": round(candidate["edge_proximity"], 3),
                "localization_score": round(candidate["score"], 2),
            })

        if refined:
            return refined

        detection["bbox_source"] = "model"
        return [detection]

    # ------------------------------------------------------------------
    # Predict (same interface as TomatoDiseaseClassifier)
    # ------------------------------------------------------------------

    def predict(self, image_path):
        """
        Predict the most likely disease class for a single image.
        Compatible with TomatoDiseaseClassifier.predict() output format.
        """
        start_time = time.time()

        detections = self.detect(image_path)

        if not detections:
            predicted_class = "Healthy"
            confidence = 0.0
        else:
            predicted_class = detections[0]["class_name"]
            confidence = detections[0]["confidence"]

        # Build pseudo-probability map from detections
        all_probs = {cls: 0.0 for cls in self.class_names}
        for det in detections:
            name = det["class_name"]
            if name in all_probs:
                all_probs[name] = max(all_probs[name], det["confidence"])

        if not detections:
            all_probs["Healthy"] = confidence

        return {
            "predicted_class": predicted_class,
            "predicted_class_vi": DISEASE_NAMES_VI.get(predicted_class, predicted_class),
            "predicted_class_en": DISEASE_NAMES_EN.get(predicted_class, predicted_class),
            "confidence": round(confidence, 2),
            "all_probabilities": {k: round(v, 2) for k, v in all_probs.items()},
            "inference_time": round(time.time() - start_time, 3),
            "detections": detections,
        }

    def predict_top_k(self, image_path, k=None):
        """
        Predict top-k disease classes.
        Compatible with TomatoDiseaseClassifier.predict_top_k() output format.
        """
        if k is None:
            k = config.TOP_K

        start_time = time.time()
        detections = self.detect(image_path)

        class_evidence = self._collect_class_evidence(image_path, detections)
        if detections:
            predicted_class = detections[0]["class_name"]
            primary_confidence = float(detections[0]["confidence"])
        else:
            predicted_class = "Healthy"
            primary_confidence = 0.0

        primary_evidence = class_evidence.setdefault(predicted_class, {
            "confidence": primary_confidence,
            "source": "accepted_detection" if detections else "no_detection",
        })
        primary_evidence["confidence"] = primary_confidence

        alternatives = sorted(
            (
                (class_name, evidence)
                for class_name, evidence in class_evidence.items()
                if class_name != predicted_class
            ),
            key=lambda item: item[1]["confidence"],
            reverse=True,
        )
        sorted_classes = [(predicted_class, primary_evidence)] + alternatives

        top_k_predictions = []
        for class_name, evidence in sorted_classes[:k]:
            confidence_value = round(float(evidence["confidence"]), 2)
            top_k_predictions.append({
                "class": class_name,
                "class_vi": DISEASE_NAMES_VI.get(class_name, class_name),
                "class_en": DISEASE_NAMES_EN.get(class_name, class_name),
                "confidence": confidence_value,
                "raw_confidence": confidence_value,
                "evidence_source": evidence["source"],
            })

        # Keep the legacy fixed-length API only when the detector exposed fewer
        # than k classes, which should be rare at the evidence threshold.
        while len(top_k_predictions) < k:
            for cls in self.class_names:
                if cls not in class_evidence and len(top_k_predictions) < k:
                    top_k_predictions.append({
                        "class": cls,
                        "class_vi": DISEASE_NAMES_VI.get(cls, cls),
                        "class_en": DISEASE_NAMES_EN.get(cls, cls),
                        "confidence": 0.0,
                        "raw_confidence": 0.0,
                        "evidence_source": "unavailable",
                    })
            break

        confidence = top_k_predictions[0]["confidence"]

        # Determine reliability
        is_reliable = bool(detections and confidence >= 40.0)
        warnings = []

        if not detections:
            warnings.append("Không phát hiện được lá cà chua hoặc vùng bệnh đủ tin cậy")
        elif confidence < 50.0:
            warnings.append(f"Độ tin cậy thấp ({confidence}%)")

        # Estimate severity from detections
        disease_detections = [
            detection
            for detection in detections
            if detection["class_name"] != "Healthy"
        ]
        total_area = sum(d["area_ratio"] for d in disease_detections)
        num_detections = len(detections)

        return {
            "predicted_class": predicted_class,
            "predicted_class_vi": DISEASE_NAMES_VI.get(predicted_class, predicted_class),
            "predicted_class_en": DISEASE_NAMES_EN.get(predicted_class, predicted_class),
            "confidence": round(confidence, 2),
            "raw_confidence": round(confidence, 2),
            "top_k_predictions": top_k_predictions,
            "inference_time": round(time.time() - start_time, 3),
            "ood_detection": {
                "is_ood": not detections,
                "confidence_level": (
                    "HIGH" if detections and confidence >= 60
                    else "MEDIUM" if detections and confidence >= 40
                    else "VERY_LOW"
                ),
                "ood_score": round(1.0 - confidence / 100.0, 3),
                "action": (
                    "REJECT" if not detections
                    else "ACCEPT" if confidence >= 40
                    else "WARNING"
                ),
                "metrics": {
                    "num_detections": num_detections,
                    "total_area_ratio": round(total_area, 4),
                },
            },
            "quality_check": {
                "overall_quality": "GOOD",
                "quality_score": 1.0,
                "action": "ACCEPT",
                "issues": [],
            },
            "warnings": warnings,
            "is_reliable": is_reliable,
            "calibration": {
                "ood_adjustment": 1.0,
                "quality_adjustment": 1.0,
                "total_adjustment": 1.0,
            },
            "detections": detections,
            "detection_summary": {
                "num_detections": num_detections,
                "total_diseased_area": round(total_area * 100, 2),
                "unique_diseases": list(set(
                    detection["class_name"]
                    for detection in disease_detections
                )),
            },
        }

    def predict_batch(self, image_paths):
        """Predict disease classes for multiple images."""
        results = []
        for image_path in image_paths:
            try:
                results.append(self.predict_top_k(image_path))
            except Exception as exc:
                results.append({
                    "error": str(exc),
                    "image_path": str(image_path),
                })
        return results

    # ------------------------------------------------------------------
    # Visualization (replaces GradCAM)
    # ------------------------------------------------------------------

    def generate_annotated_image(self, image_path, detections=None, output_dir=None):
        """
        Draw bounding boxes on the image and save annotated version.
        Replaces GradCAM heatmap for the detection paradigm.

        Returns:
            dict with keys: overlay_path, detections_count, severity_estimate
        """
        if output_dir is None:
            output_dir = config.HEATMAPS_DIR
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if detections is None:
            detections = self.detect(image_path)

        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            return {"overlay_path": None, "detections_count": 0}

        img_h, img_w = img.shape[:2]
        img_area = img_h * img_w

        # Color map for classes
        colors = self._get_class_colors()

        total_disease_area = 0
        disease_detection_count = 0
        affected_mask = np.zeros((img_h, img_w), dtype=np.uint8)

        disease_detections = [
            detection
            for detection in detections
            if detection["class_name"] != "Healthy"
        ]
        visual_detections = list(disease_detections or detections)
        primary_visual_class = (
            visual_detections[0]["class_name"] if visual_detections else None
        )
        visual_detections.sort(
            key=lambda detection: (
                detection.get("localization_score", 0.0),
                detection["confidence"],
                detection["area_ratio"],
            ),
            reverse=True,
        )

        if primary_visual_class in FULL_LEAF_BBOX_CLASSES:
            visual_detections = [
                detection
                for detection in visual_detections
                if detection["class_name"] == primary_visual_class
            ][:8]
        elif any(
            detection.get("bbox_source") == "lesion_postprocess"
            for detection in visual_detections
        ):
            visual_detections = [
                detection
                for detection in visual_detections
                if detection.get("bbox_source") == "lesion_postprocess"
            ][:8]

        rendered_count = 0
        for det in visual_detections[:8]:
            cls_name = det["class_name"]
            conf = det["confidence"]
            bbox_coords = self._clamp_bbox_for_drawing(det["bbox"], img_w, img_h)
            if bbox_coords is None:
                continue
            (x1, y1, x2, y2), (mx1, my1, mx2, my2) = bbox_coords

            color = colors.get(cls_name, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if cls_name != "Healthy":
                affected_mask[my1:my2, mx1:mx2] = 1

            display_label = f"{cls_name} {conf:.1f}%"
            font_scale = 0.5
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(
                display_label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness,
            )
            label_w = min(tw + 4, img_w)
            label_h = th + baseline + 4
            label_x1 = max(0, min(x1, img_w - label_w))
            if y1 - label_h >= 0:
                label_y1 = y1 - label_h
                label_y2 = y1
                text_y = label_y2 - baseline - 2
            else:
                label_y1 = y1
                label_y2 = min(img_h - 1, y1 + label_h)
                text_y = min(img_h - baseline - 1, label_y1 + th + 2)

            cv2.rectangle(
                img,
                (label_x1, label_y1),
                (min(img_w - 1, label_x1 + label_w), label_y2),
                color,
                -1,
            )
            cv2.putText(
                img,
                display_label,
                (label_x1 + 2, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness,
                lineType=cv2.LINE_AA,
            )

            if cls_name != "Healthy":
                disease_detection_count += 1
            rendered_count += 1

        total_disease_area = int(np.count_nonzero(affected_mask))

        # Estimate severity
        affected_pct = (total_disease_area / img_area) * 100 if img_area > 0 else 0
        severity = self._estimate_severity(affected_pct, disease_detection_count)

        # Save annotated image
        stem = Path(image_path).stem
        overlay_filename = f"{stem}_yolo_overlay.jpg"
        overlay_path = output_dir / overlay_filename
        cv2.imwrite(str(overlay_path), img)

        return {
            "overlay_path": str(overlay_path),
            "detections_count": rendered_count,
            "severity_estimate": severity,
            "affected_percentage": round(affected_pct, 2),
        }

    @staticmethod
    def _get_class_colors():
        """Return a color (BGR) for each disease class."""
        return {
            "Bacterial_Spot": (0, 0, 255),        # Red
            "Early_Blight": (0, 128, 255),        # Orange
            "Healthy": (0, 255, 0),               # Green
            "Late_Blight": (128, 0, 128),         # Purple
            "Leaf_Mold": (0, 255, 255),           # Yellow
            "Mosaic_Virus": (255, 0, 128),        # Pink
            "Septoria_Leaf_Spot": (255, 128, 0),  # Cyan-blue
            "Spider_Mites": (0, 0, 128),          # Dark red
            "Target_Spot": (128, 128, 0),         # Teal
            "Yellow_Leaf_Curl_Virus": (0, 200, 200),  # Gold
        }

    @staticmethod
    def _estimate_severity(affected_pct, num_detections):
        """Estimate disease severity from detection area and count."""
        if affected_pct < 1.0 and num_detections == 0:
            return {
                "severity": "healthy",
                "severity_vi": "Khỏe mạnh",
                "severity_en": "Healthy",
                "severity_level": 0,
                "affected_percentage": 0.0,
            }
        elif affected_pct < 5.0:
            return {
                "severity": "mild",
                "severity_vi": "Nhẹ",
                "severity_en": "Mild",
                "severity_level": 1,
                "affected_percentage": round(affected_pct, 2),
            }
        elif affected_pct < 20.0:
            return {
                "severity": "moderate",
                "severity_vi": "Trung bình",
                "severity_en": "Moderate",
                "severity_level": 2,
                "affected_percentage": round(affected_pct, 2),
            }
        elif affected_pct < 50.0:
            return {
                "severity": "severe",
                "severity_vi": "Nặng",
                "severity_en": "Severe",
                "severity_level": 3,
                "affected_percentage": round(affected_pct, 2),
            }
        else:
            return {
                "severity": "critical",
                "severity_vi": "Rất nặng",
                "severity_en": "Critical",
                "severity_level": 4,
                "affected_percentage": round(affected_pct, 2),
            }


# ===========================================================================
# Module-level singleton (mirrors classifier.py pattern)
# ===========================================================================

_detector_instance = None


def get_detector():
    """Get the global YOLOv8 detector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = TomatoDiseaseDetector()
    return _detector_instance


def detect_image(image_path, top_k=True):
    """Detect diseases in a single image (drop-in for classify_image)."""
    detector = get_detector()
    return detector.predict_top_k(image_path) if top_k else detector.predict(image_path)

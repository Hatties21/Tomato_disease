"""Regression tests for the tomato-leaf gate and lesion localization."""

import cv2
import numpy as np

from tomato_leaf_validator import assess_tomato_leaf_image
from yolo_detector import TomatoDiseaseDetector


def test_leaf_gate_rejects_flat_non_leaf_image(tmp_path):
    image_path = tmp_path / "non_leaf.jpg"
    image = np.full((320, 320, 3), (40, 40, 200), dtype=np.uint8)
    cv2.imwrite(str(image_path), image)

    result = assess_tomato_leaf_image(image_path)

    assert result["accepted"] is False
    assert result["reason"]


def test_leaf_gate_accepts_textured_green_leaf_like_image(tmp_path):
    image_path = tmp_path / "leaf.jpg"
    image = np.full((320, 320, 3), (25, 35, 25), dtype=np.uint8)
    cv2.ellipse(image, (160, 160), (105, 135), 0, 0, 360, (35, 150, 45), -1)
    for x in range(80, 250, 20):
        cv2.line(image, (160, 160), (x, 60 + x // 3), (25, 95, 30), 2)
    cv2.circle(image, (125, 145), 18, (25, 70, 135), -1)
    cv2.circle(image, (205, 205), 13, (20, 55, 115), -1)
    cv2.imwrite(str(image_path), image)

    result = assess_tomato_leaf_image(image_path)

    assert result["accepted"] is True


def test_spot_disease_box_is_refined_into_smaller_regions():
    image = np.full((320, 320, 3), (30, 145, 40), dtype=np.uint8)
    cv2.circle(image, (105, 130), 24, (25, 55, 135), -1)
    cv2.circle(image, (220, 210), 18, (20, 45, 115), -1)
    detection = {
        "class_idx": 8,
        "class_name": "Target_Spot",
        "confidence": 90.0,
        "bbox": [20.0, 20.0, 300.0, 300.0],
        "area_ratio": 0.7656,
    }

    refined = TomatoDiseaseDetector._localize_detection(image, detection)

    assert 1 <= len(refined) <= 8
    assert all(item["bbox_source"] == "lesion_postprocess" for item in refined)
    assert sum(item["area_ratio"] for item in refined) < detection["area_ratio"]
    assert all(item["leaf_coverage"] >= 0.82 for item in refined)
    assert all(item["lesion_density"] >= 0.16 for item in refined)
    assert all(item["edge_proximity"] <= 0.78 for item in refined)


def test_localized_boxes_do_not_cover_background_holes():
    image = np.full((360, 360, 3), (20, 20, 20), dtype=np.uint8)
    cv2.ellipse(image, (180, 180), (125, 155), 0, 0, 360, (35, 145, 45), -1)
    cv2.circle(image, (180, 180), 42, (20, 20, 20), -1)
    cv2.circle(image, (115, 125), 22, (25, 60, 135), -1)
    detection = {
        "class_idx": 8,
        "class_name": "Target_Spot",
        "confidence": 85.0,
        "bbox": [30.0, 15.0, 330.0, 345.0],
        "area_ratio": 0.7639,
    }

    refined = TomatoDiseaseDetector._localize_detection(image, detection)

    assert refined
    for item in refined:
        x1, y1, x2, y2 = [int(value) for value in item["bbox"]]
        assert not (x1 < 180 < x2 and y1 < 180 < y2)


def test_systemic_disease_keeps_model_box():
    image = np.full((320, 320, 3), (30, 145, 40), dtype=np.uint8)
    detection = {
        "class_idx": 9,
        "class_name": "Yellow_Leaf_Curl_Virus",
        "confidence": 90.0,
        "bbox": [20.0, 20.0, 300.0, 300.0],
        "area_ratio": 0.7656,
    }

    refined = TomatoDiseaseDetector._localize_detection(image, detection)

    assert len(refined) == 1
    assert refined[0]["bbox"] == detection["bbox"]
    assert refined[0]["bbox_source"] == "model"


def test_healthy_keeps_model_box():
    image = np.full((320, 320, 3), (30, 145, 40), dtype=np.uint8)
    detection = {
        "class_idx": 2,
        "class_name": "Healthy",
        "confidence": 88.0,
        "bbox": [12.0, 18.0, 280.0, 290.0],
        "area_ratio": 0.7119,
    }

    refined = TomatoDiseaseDetector._localize_detection(image, detection)

    assert len(refined) == 1
    assert refined[0]["bbox"] == detection["bbox"]
    assert refined[0]["bbox_source"] == "model"


def test_mosaic_virus_is_refined_into_disease_regions():
    image = np.full((320, 320, 3), (30, 145, 40), dtype=np.uint8)
    cv2.circle(image, (105, 130), 24, (25, 55, 135), -1)
    cv2.circle(image, (220, 210), 18, (20, 45, 115), -1)
    detection = {
        "class_idx": 4,
        "class_name": "Mosaic_Virus",
        "confidence": 80.0,
        "bbox": [20.0, 20.0, 300.0, 300.0],
        "area_ratio": 0.7656,
    }

    refined = TomatoDiseaseDetector._localize_detection(image, detection)

    assert 1 <= len(refined) <= 8
    assert all(item["bbox_source"] == "lesion_postprocess" for item in refined)
    assert sum(item["area_ratio"] for item in refined) < detection["area_ratio"]


def test_leaf_crop_candidates_penalize_centered_fruit():
    image = np.full((480, 720, 3), (25, 120, 35), dtype=np.uint8)
    cv2.circle(image, (360, 240), 130, (0, 70, 230), -1)
    cv2.rectangle(image, (0, 0), (260, 300), (35, 155, 45), -1)

    candidates = TomatoDiseaseDetector._find_leaf_crop_candidates(image)

    assert candidates
    best = candidates[0]
    best_center_x = best["x"] + best["width"] / 2
    assert best_center_x < image.shape[1] / 2


def test_detection_deduplication_keeps_highest_confidence():
    detections = [
        {
            "class_name": "Healthy",
            "confidence": 48.0,
            "bbox": [10.0, 10.0, 110.0, 110.0],
        },
        {
            "class_name": "Healthy",
            "confidence": 70.0,
            "bbox": [15.0, 15.0, 115.0, 115.0],
        },
    ]

    kept = TomatoDiseaseDetector._deduplicate_detections(detections)

    assert len(kept) == 1
    assert kept[0]["confidence"] == 70.0


def test_bbox_drawing_coordinates_use_exclusive_model_edges():
    coords = TomatoDiseaseDetector._clamp_bbox_for_drawing(
        [-0.4, 2.2, 100.0, 80.7],
        image_w=100,
        image_h=90,
    )

    assert coords == ((0, 2, 99, 80), (0, 2, 100, 81))


def test_visualization_prefers_primary_yellow_full_leaf_box(tmp_path):
    image_path = tmp_path / "yellow_leaf.jpg"
    output_dir = tmp_path / "outputs"
    image = np.full((120, 120, 3), (30, 145, 40), dtype=np.uint8)
    cv2.imwrite(str(image_path), image)
    detections = [
        {
            "class_name": "Yellow_Leaf_Curl_Virus",
            "confidence": 90.0,
            "bbox": [10.0, 10.0, 110.0, 110.0],
            "area_ratio": 0.6944,
            "bbox_source": "model",
        },
        {
            "class_name": "Target_Spot",
            "confidence": 80.0,
            "bbox": [45.0, 45.0, 65.0, 65.0],
            "area_ratio": 0.0278,
            "bbox_source": "lesion_postprocess",
            "localization_score": 999.0,
        },
    ]
    detector = TomatoDiseaseDetector.__new__(TomatoDiseaseDetector)

    result = detector.generate_annotated_image(
        str(image_path),
        detections=detections,
        output_dir=output_dir,
    )

    assert result["detections_count"] == 1
    assert result["affected_percentage"] > 60.0

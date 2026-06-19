"""Conservative visual gate for rejecting clearly non-leaf images."""

from __future__ import annotations

import cv2
import numpy as np


def assess_tomato_leaf_image(image_path):
    """
    Estimate whether an image contains leaf-like plant material.

    This is intentionally conservative. It rejects obvious non-leaf inputs,
    while species-level tomato verification still requires a dedicated model
    trained with negative examples.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "accepted": False,
            "score": 0.0,
            "reason": "Không thể đọc ảnh.",
            "metrics": {},
        }

    max_side = max(image.shape[:2])
    if max_side > 768:
        scale = 768.0 / max_side
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hue, saturation, value = cv2.split(hsv)

    green = (
        (hue >= 25)
        & (hue <= 100)
        & (saturation >= 35)
        & (value >= 25)
    )
    yellow_brown = (
        (hue >= 5)
        & (hue <= 35)
        & (saturation >= 40)
        & (value >= 25)
    )
    vegetation = green | yellow_brown

    mask = (vegetation.astype(np.uint8) * 255)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(image.shape[0] * image.shape[1])
    largest_component_ratio = (
        max(cv2.contourArea(contour) for contour in contours) / image_area
        if contours
        else 0.0
    )

    green_ratio = float(np.mean(green))
    vegetation_ratio = float(np.mean(vegetation))
    saturated_ratio = float(np.mean(saturation >= 45))
    texture_std = float(np.std(gray))
    edges = cv2.Canny(gray, 60, 160)
    edge_ratio = float(np.mean(edges > 0))

    score = 0.0
    score += min(green_ratio / 0.12, 1.0) * 0.35
    score += min(vegetation_ratio / 0.22, 1.0) * 0.20
    score += min(largest_component_ratio / 0.12, 1.0) * 0.20
    score += min(saturated_ratio / 0.30, 1.0) * 0.10
    score += min(texture_std / 35.0, 1.0) * 0.10
    score += min(edge_ratio / 0.08, 1.0) * 0.05

    has_plant_color = green_ratio >= 0.035 or vegetation_ratio >= 0.10
    has_leaf_region = largest_component_ratio >= 0.035
    has_natural_detail = texture_std >= 8.0 and edge_ratio >= 0.004
    accepted = bool(score >= 0.48 and has_plant_color and has_leaf_region and has_natural_detail)

    return {
        "accepted": accepted,
        "score": round(score, 4),
        "reason": (
            "Ảnh không có đủ đặc trưng màu sắc và hình thái của lá cây."
            if not accepted
            else None
        ),
        "metrics": {
            "green_ratio": round(green_ratio, 4),
            "vegetation_ratio": round(vegetation_ratio, 4),
            "largest_component_ratio": round(largest_component_ratio, 4),
            "saturated_ratio": round(saturated_ratio, 4),
            "texture_std": round(texture_std, 2),
            "edge_ratio": round(edge_ratio, 4),
        },
    }
